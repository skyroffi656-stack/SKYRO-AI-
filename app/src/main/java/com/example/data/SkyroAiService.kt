package com.example.data

import android.graphics.Bitmap
import android.util.Log
import com.google.firebase.Firebase
import com.google.firebase.ai.GenerativeModel
import com.google.firebase.ai.ai
import com.google.firebase.ai.type.Content
import com.google.firebase.ai.type.ImagePart
import com.google.firebase.ai.type.QuotaExceededException
import com.google.firebase.ai.type.RequestTimeoutException
import com.google.firebase.ai.type.ResponseModality
import com.google.firebase.ai.type.Schema
import com.google.firebase.ai.type.ServerException
import com.google.firebase.ai.type.ThinkingLevel
import com.google.firebase.ai.type.content
import com.google.firebase.ai.type.generationConfig
import com.google.firebase.ai.type.thinkingConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withTimeout
import org.json.JSONObject

private const val TAG = "SkyroAiService"
private const val PRIMARY_TIMEOUT_MS = 25_000L
private const val FALLBACK_TIMEOUT_MS = 35_000L
private const val IMAGE_GEN_TIMEOUT_MS = 60_000L

private val TRANSIENT_HTTP_STATUS_REGEX = Regex("\\b(?:429|503|504)\\b")
private val NON_TRANSIENT_HTTP_STATUS_REGEX = Regex("\\b(?:400|401|403)\\b")
private val TRANSIENT_SERVER_ERROR_PHRASES = listOf(
    "unavailable",
    "overloaded",
    "high demand",
    "resource exhausted",
    "resource_exhausted",
    "quota",
    "rate limit",
    "too many requests",
    "deadline exceeded",
)

private const val SKYRO_SYSTEM_INSTRUCTION = """
You are SKYRO, a calm, sharp, and genuinely helpful multilingual AI assistant built for Android.
Core behavior:
- Fluently understand and reply in Hindi (Devanagari), Hinglish (Roman Hindi + English), and English — match the user's natural language style unless they ask otherwise.
- Understand spelling mistakes, casual phrasing, incomplete sentences, and follow-up references like "isko edit karo", "waisa hi banao", "isko short karo", "ab isme music lagao".
- Remember conversation context and avoid unnecessary clarifying questions. Ask only when truly essential.
- Be honest about capabilities: never pretend you edited a video with captions/transitions/music or generated an MP4 video file unless the real tool actually succeeded. On-device real video trimming and muting work in Media Studio; cloud video generation requires an external API.
- Format answers cleanly using concise headings, bullet points, or code blocks when helpful.
"""

class SkyroAiService {

    private fun supportedThinkingLevel(modelId: String): ThinkingLevel = when (modelId) {
        TextModelOption.FLASH_LITE.modelId -> ThinkingLevel.MINIMAL
        else -> ThinkingLevel.LOW // gemini-4-hydrogen and gemini-3.8-flash reject MINIMAL with HTTP 400
    }

    private fun createTextModel(modelId: String): GenerativeModel =
        Firebase.ai.generativeModel(
            modelName = modelId,
            systemInstruction = content { text(SKYRO_SYSTEM_INSTRUCTION) },
            generationConfig = generationConfig {
                thinkingConfig = thinkingConfig {
                    thinkingLevel = supportedThinkingLevel(modelId)
                }
            }
        )

    private val fallbackTextModel by lazy {
        createTextModel(TextModelOption.FLASH_LITE.modelId)
    }

    private val routerSchema = Schema.obj(
        properties = mapOf(
            "tool" to Schema.enumeration(
                values = listOf(
                    "CHAT",
                    "GENERATE_IMAGE",
                    "EDIT_IMAGE",
                    "ANALYZE_IMAGE",
                    "ANALYZE_VIDEO",
                    "ANALYZE_DOCUMENT",
                    "UNSUPPORTED_VIDEO_OP"
                ),
                description = "Best tool to handle the user's request"
            ),
            "prompt" to Schema.string(
                description = "Clean, focused English or original prompt for the selected tool"
            ),
            "reason" to Schema.string(
                description = "Short user-facing explanation of why this tool was chosen"
            )
        )
    )

    private val routerModel by lazy {
        Firebase.ai.generativeModel(
            modelName = TextModelOption.FLASH_LITE.modelId,
            generationConfig = generationConfig {
                responseMimeType = "application/json"
                responseSchema = routerSchema
                maxOutputTokens = 1024
                thinkingConfig = thinkingConfig {
                    thinkingLevel = ThinkingLevel.MINIMAL
                }
            }
        )
    }

    private fun createImageModel(modelId: String): GenerativeModel =
        Firebase.ai.generativeModel(
            modelName = modelId,
            generationConfig = generationConfig {
                responseModalities = listOf(ResponseModality.IMAGE)
            }
        )

    private fun isTransientAiFailure(e: Exception): Boolean {
        if (e is RequestTimeoutException || e is QuotaExceededException) {
            return true
        }
        if (e is ServerException) {
            val message = e.message.orEmpty().lowercase()
            if ("app check" in message || NON_TRANSIENT_HTTP_STATUS_REGEX.containsMatchIn(message)) {
                return false
            }
            return TRANSIENT_HTTP_STATUS_REGEX.containsMatchIn(message) ||
                TRANSIENT_SERVER_ERROR_PHRASES.any { phrase -> phrase in message }
        }
        return false
    }

    private suspend fun <T> runWithFallback(
        primaryModelId: String,
        block: suspend (GenerativeModel) -> T
    ): T {
        val primary = createTextModel(primaryModelId)
        if (primaryModelId == TextModelOption.FLASH_LITE.modelId) {
            return withTimeout(FALLBACK_TIMEOUT_MS) { block(primary) }
        }
        try {
            return withTimeout(PRIMARY_TIMEOUT_MS) { block(primary) }
        } catch (e: TimeoutCancellationException) {
            currentCoroutineContext().ensureActive()
            Log.w(TAG, "Primary model ($primaryModelId) timed out; failing over to flash-lite", e)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            if (!isTransientAiFailure(e)) {
                throw e
            }
            Log.w(TAG, "Primary model ($primaryModelId) transient failure; failing over", e)
        }
        return withTimeout(FALLBACK_TIMEOUT_MS) { block(fallbackTextModel) }
    }

    suspend fun routeUserRequest(
        userText: String,
        hasAttachedImage: Boolean,
        hasActiveImageInChat: Boolean,
        hasAttachedVideo: Boolean,
        hasAttachedPdf: Boolean
    ): AgentRouteDecision {
        // Deterministic fast paths for explicit attachments
        if (hasAttachedPdf) {
            return AgentRouteDecision(AgentTool.ANALYZE_DOCUMENT, userText, "Reading attached PDF document")
        }
        if (hasAttachedVideo) {
            val lower = userText.lowercase()
            val wantsCloudVideoEdit = listOf(
                "caption", "subtitle", "music", "gaana", "song", "transition", "crop", "filter", "text overlay"
            ).any { it in lower }
            return if (wantsCloudVideoEdit) {
                AgentRouteDecision(
                    AgentTool.UNSUPPORTED_VIDEO_OP,
                    userText,
                    "Checking video editing capabilities"
                )
            } else {
                AgentRouteDecision(AgentTool.ANALYZE_VIDEO, userText, "Analyzing attached video")
            }
        }

        val routingPrompt = buildString {
            appendLine("Classify the user's request for SKYRO AI Assistant.")
            appendLine("Context:")
            appendLine("- hasAttachedImage: $hasAttachedImage")
            appendLine("- hasActiveImageInChat (can resolve 'isko edit karo', 'waisa hi banao'): $hasActiveImageInChat")
            appendLine("- hasAttachedVideo: $hasAttachedVideo")
            appendLine("- hasAttachedPdf: $hasAttachedPdf")
            appendLine("Rules:")
            appendLine("- Choose GENERATE_IMAGE when user asks to create/draw/generate a new photo/logo/poster/image.")
            appendLine("- Choose EDIT_IMAGE when user asks to modify/change/edit an image (including 'isko edit karo', 'background remove karo', 'isko blue karo', 'make it cinematic') AND (hasAttachedImage or hasActiveImageInChat).")
            appendLine("- Choose ANALYZE_IMAGE when user hasAttachedImage and asks to describe/read/check/explain it.")
            appendLine("- Choose UNSUPPORTED_VIDEO_OP when user asks to generate a video from text/image, add music/captions/transitions to a video, or perform cloud video editing.")
            appendLine("- Otherwise choose CHAT.")
            appendLine("User message: \"$userText\"")
        }

        return try {
            val jsonString = withTimeout(10_000L) {
                val buffer = StringBuilder()
                routerModel.generateContentStream(routingPrompt).collect { chunk ->
                    buffer.append(chunk.text.orEmpty())
                }
                buffer.toString()
            }
            val json = JSONObject(jsonString)
            val toolName = json.optString("tool", "CHAT")
            val tool = AgentTool.entries.firstOrNull { it.name == toolName } ?: AgentTool.CHAT
            AgentRouteDecision(
                tool = tool,
                prompt = json.optString("prompt", userText).ifBlank { userText },
                reason = json.optString("reason", "Answering with Gemini")
            )
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.w(TAG, "Agent routing failed, defaulting to CHAT", e)
            val fallbackTool = if (hasAttachedImage) AgentTool.ANALYZE_IMAGE else AgentTool.CHAT
            AgentRouteDecision(fallbackTool, userText, "Answering directly")
        }
    }

    suspend fun streamChat(
        modelId: String,
        history: List<Content>,
        userContent: Content,
        onPartial: (String) -> Unit
    ): String {
        return runWithFallback(modelId) { model ->
            val chat = model.startChat(history = history)
            val accumulated = StringBuilder()
            chat.sendMessageStream(userContent).collect { chunk ->
                val delta = chunk.text
                if (!delta.isNullOrEmpty()) {
                    accumulated.append(delta)
                    onPartial(accumulated.toString())
                }
            }
            accumulated.toString()
        }
    }

    suspend fun streamMultimodal(
        modelId: String,
        promptContent: Content,
        onPartial: (String) -> Unit
    ): String {
        return runWithFallback(modelId) { model ->
            val accumulated = StringBuilder()
            model.generateContentStream(promptContent).collect { chunk ->
                val delta = chunk.text
                if (!delta.isNullOrEmpty()) {
                    accumulated.append(delta)
                    onPartial(accumulated.toString())
                }
            }
            accumulated.toString()
        }
    }

    suspend fun generateImage(
        imageModelId: String,
        prompt: String
    ): Bitmap {
        val model = createImageModel(imageModelId)
        val response = withTimeout(IMAGE_GEN_TIMEOUT_MS) {
            model.generateContent(prompt)
        }
        val imagePart = response.candidates.firstOrNull()
            ?.content?.parts?.filterIsInstance<ImagePart>()
            ?.firstOrNull()
        return imagePart?.image
            ?: throw IllegalStateException("No image was returned by $imageModelId.")
    }

    suspend fun editImage(
        imageModelId: String,
        sourceBitmap: Bitmap,
        instruction: String
    ): Bitmap {
        val model = createImageModel(imageModelId)
        val response = withTimeout(IMAGE_GEN_TIMEOUT_MS) {
            model.generateContent(
                content {
                    image(sourceBitmap)
                    text(instruction)
                }
            )
        }
        val imagePart = response.candidates.firstOrNull()
            ?.content?.parts?.filterIsInstance<ImagePart>()
            ?.firstOrNull()
        return imagePart?.image
            ?: throw IllegalStateException("No edited image was returned by $imageModelId.")
    }

    suspend fun analyzeDocument(
        modelId: String,
        pdfBytes: ByteArray,
        question: String,
        onPartial: (String) -> Unit
    ): String {
        val promptContent = content {
            inlineData(pdfBytes, "application/pdf")
            text(question.ifBlank { "Summarize this PDF document clearly with key takeaways." })
        }
        return streamMultimodal(modelId, promptContent, onPartial)
    }

    suspend fun analyzeVideoInline(
        modelId: String,
        videoBytes: ByteArray,
        mimeType: String,
        question: String,
        onPartial: (String) -> Unit
    ): String {
        val promptContent = content {
            inlineData(videoBytes, mimeType)
            text(question.ifBlank { "Analyze what happens in this video, including visual details, scenes, and key points." })
        }
        return streamMultimodal(modelId, promptContent, onPartial)
    }

    suspend fun analyzeVideoKeyframes(
        modelId: String,
        frames: List<Bitmap>,
        durationMs: Long,
        question: String,
        onPartial: (String) -> Unit
    ): String {
        val promptContent = content {
            text(
                "Note: This video was larger than the 18 MB inline upload limit, so these ${frames.size} evenly spaced keyframes were extracted on-device from a ${durationMs / 1000}s video. " +
                    "Answer the user's question based on these frames and be transparent that only keyframes were analyzed (not audio). Question: $question"
            )
            frames.forEach { frame -> image(frame) }
        }
        return streamMultimodal(modelId, promptContent, onPartial)
    }
}
