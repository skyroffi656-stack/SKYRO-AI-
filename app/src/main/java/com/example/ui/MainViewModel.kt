package com.example.ui

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.util.Log
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import com.example.data.AgentTool
import com.example.data.AttachmentType
import com.example.data.BackupRecord
import com.example.data.BackupType
import com.example.data.ChatMessage
import com.example.data.ChatSession
import com.example.data.ExportSummary
import com.example.data.MessageRole
import com.example.data.MessageStatus
import com.example.data.PendingAttachment
import com.example.data.ProjectCategory
import com.example.data.SavedProject
import com.example.data.SkyroAiService
import com.example.data.SkyroRepository
import com.example.data.UserProfile
import com.example.data.VideoMetadataInfo
import com.example.media.MediaUtils
import com.example.media.VideoProcessor
import com.example.media.VoiceController
import com.google.firebase.Firebase
import com.google.firebase.ai.type.content
import com.google.firebase.auth.auth
import com.google.firebase.firestore.FirebaseFirestoreException
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import java.io.File

private const val TAG = "SkyroViewModel"
private const val MAX_INLINE_BYTES = 18L * 1024L * 1024L // 18 MB safe limit

enum class SkyroDestination {
    CHAT,
    MEDIA_STUDIO,
    PROJECTS,
    DATA_CONTROL
}

sealed interface StreamState<out T> {
    data object Loading : StreamState<Nothing>
    data class Success<T>(val data: T) : StreamState<T>
    data class Error(val message: String) : StreamState<Nothing>
}

data class StudioUiState(
    val imagePrompt: String = "",
    val sourceImagePath: String? = null,
    val generatedImagePath: String? = null,
    val isImageLoading: Boolean = false,
    val imageError: String? = null,

    val videoPath: String? = null,
    val videoName: String? = null,
    val videoMetadata: VideoMetadataInfo? = null,
    val trimStartFraction: Float = 0f,
    val trimEndFraction: Float = 1f,
    val includeAudio: Boolean = true,
    val trimmedVideoPath: String? = null,
    val isVideoProcessing: Boolean = false,
    val videoQuestion: String = "",
    val videoAnalysis: String? = null,
    val videoError: String? = null,

    val pdfPath: String? = null,
    val pdfName: String? = null,
    val pdfPageCount: Int? = null,
    val pdfSizeBytes: Long = 0L,
    val pdfQuestion: String = "",
    val pdfAnswer: String? = null,
    val isPdfLoading: Boolean = false,
    val pdfError: String? = null
)

class MainViewModel(
    private val appContext: Context,
    private val repository: SkyroRepository,
    private val aiService: SkyroAiService,
    val voiceController: VoiceController,
    val currentUserId: String
) : ViewModel() {

    private val _destination = MutableStateFlow(SkyroDestination.CHAT)
    val destination: StateFlow<SkyroDestination> = _destination.asStateFlow()

    private val _activeChatId = MutableStateFlow<String?>(null)
    val activeChatId: StateFlow<String?> = _activeChatId.asStateFlow()

    private val _composerText = MutableStateFlow("")
    val composerText: StateFlow<String> = _composerText.asStateFlow()

    private val _pendingAttachment = MutableStateFlow<PendingAttachment?>(null)
    val pendingAttachment: StateFlow<PendingAttachment?> = _pendingAttachment.asStateFlow()

    private val _isGenerating = MutableStateFlow(false)
    val isGenerating: StateFlow<Boolean> = _isGenerating.asStateFlow()

    private val _agentStep = MutableStateFlow<String?>(null)
    val agentStep: StateFlow<String?> = _agentStep.asStateFlow()

    private val _streamingText = MutableStateFlow("")
    val streamingText: StateFlow<String> = _streamingText.asStateFlow()

    private val _snackbarMessage = MutableStateFlow<String?>(null)
    val snackbarMessage: StateFlow<String?> = _snackbarMessage.asStateFlow()

    private val _isBusyBackup = MutableStateFlow(false)
    val isBusyBackup: StateFlow<Boolean> = _isBusyBackup.asStateFlow()

    private val _studioState = MutableStateFlow(StudioUiState())
    val studioState: StateFlow<StudioUiState> = _studioState.asStateFlow()

    private var activeGenerationJob: Job? = null
    private var lastExportSummary: ExportSummary? = null

    val databaseId: String = repository.databaseId

    val profileState: StateFlow<StreamState<UserProfile?>> = repository.observeProfile()
        .map<UserProfile?, StreamState<UserProfile?>> { StreamState.Success(it) }
        .catch { error ->
            val fe = generateSequence(error) { it.cause }
                .filterIsInstance<FirebaseFirestoreException>()
                .firstOrNull()
            if (fe == null && error is CancellationException) throw error
            emit(StreamState.Error((fe ?: error).message ?: "Failed to load profile"))
        }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000L), StreamState.Loading)

    val chatsState: StateFlow<StreamState<List<ChatSession>>> = repository.observeChats()
        .map<List<ChatSession>, StreamState<List<ChatSession>>> { StreamState.Success(it) }
        .catch { error ->
            val fe = generateSequence(error) { it.cause }
                .filterIsInstance<FirebaseFirestoreException>()
                .firstOrNull()
            if (fe == null && error is CancellationException) throw error
            emit(StreamState.Error((fe ?: error).message ?: "Failed to load chats"))
        }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000L), StreamState.Loading)

    @OptIn(ExperimentalCoroutinesApi::class)
    val messagesState: StateFlow<StreamState<List<ChatMessage>>> = _activeChatId
        .flatMapLatest { chatId ->
            if (chatId.isNullOrBlank()) {
                flowOf<StreamState<List<ChatMessage>>>(StreamState.Success(emptyList()))
            } else {
                repository.observeMessages(chatId)
                    .map<List<ChatMessage>, StreamState<List<ChatMessage>>> { StreamState.Success(it) }
                    .catch { error ->
                        val fe = generateSequence(error) { it.cause }
                            .filterIsInstance<FirebaseFirestoreException>()
                            .firstOrNull()
                        if (fe == null && error is CancellationException) throw error
                        emit(StreamState.Error((fe ?: error).message ?: "Failed to load messages"))
                    }
            }
        }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000L), StreamState.Success(emptyList()))

    val projectsState: StateFlow<StreamState<List<SavedProject>>> = repository.observeProjects()
        .map<List<SavedProject>, StreamState<List<SavedProject>>> { StreamState.Success(it) }
        .catch { error ->
            val fe = generateSequence(error) { it.cause }
                .filterIsInstance<FirebaseFirestoreException>()
                .firstOrNull()
            if (fe == null && error is CancellationException) throw error
            emit(StreamState.Error((fe ?: error).message ?: "Failed to load projects"))
        }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000L), StreamState.Loading)

    val backupsState: StateFlow<StreamState<List<BackupRecord>>> = repository.observeBackups()
        .map<List<BackupRecord>, StreamState<List<BackupRecord>>> { StreamState.Success(it) }
        .catch { error ->
            val fe = generateSequence(error) { it.cause }
                .filterIsInstance<FirebaseFirestoreException>()
                .firstOrNull()
            if (fe == null && error is CancellationException) throw error
            emit(StreamState.Error((fe ?: error).message ?: "Failed to load backup log"))
        }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000L), StreamState.Loading)

    init {
        viewModelScope.launch {
            val user = Firebase.auth.currentUser
            repository.ensureUserProfile(
                displayName = user?.displayName ?: "SKYRO User",
                email = user?.email
            ).onFailure { err ->
                Log.w(TAG, "Profile init warning: ${err.message}")
            }
        }
    }

    private fun currentProfile(): UserProfile =
        (profileState.value as? StreamState.Success)?.data ?: UserProfile(userId = currentUserId)

    fun navigateTo(dest: SkyroDestination) {
        _destination.value = dest
    }

    fun startNewChat() {
        stopGeneration()
        _activeChatId.value = null
        _composerText.value = ""
        _pendingAttachment.value = null
        _streamingText.value = ""
        _agentStep.value = null
        _destination.value = SkyroDestination.CHAT
    }

    fun openChat(chatId: String) {
        stopGeneration()
        _activeChatId.value = chatId
        _streamingText.value = ""
        _agentStep.value = null
        _destination.value = SkyroDestination.CHAT
    }

    fun updateComposerText(text: String) {
        _composerText.value = text
    }

    fun clearSnackbar() {
        _snackbarMessage.value = null
    }

    fun showMessage(msg: String) {
        _snackbarMessage.value = msg
    }

    fun attachMediaFromUri(uri: Uri, type: AttachmentType) {
        viewModelScope.launch {
            val ext = when (type) {
                AttachmentType.PDF -> "pdf"
                AttachmentType.VIDEO -> "mp4"
                else -> "jpg"
            }
            runCatching {
                MediaUtils.copyUriToPrivateMedia(appContext, uri, type, ext)
            }.onSuccess { attachment ->
                _pendingAttachment.value = attachment
                showMessage("Attached ${attachment.displayName}")
            }.onFailure { err ->
                Log.e(TAG, "Attachment copy failed", err)
                showMessage("Could not attach file: ${err.localizedMessage ?: "Unknown error"}")
            }
        }
    }

    fun clearAttachment() {
        _pendingAttachment.value = null
    }

    fun setEditImageAsAttachment(localPath: String, label: String = "Current image") {
        val file = File(localPath)
        if (!file.exists()) {
            showMessage("Image file is no longer available on this device.")
            return
        }
        _pendingAttachment.value = PendingAttachment(
            type = AttachmentType.IMAGE,
            displayName = label,
            localPath = localPath,
            mimeType = "image/png",
            sizeBytes = file.length()
        )
        _composerText.value = "Isko edit karo: "
        _destination.value = SkyroDestination.CHAT
    }

    fun stopGeneration() {
        activeGenerationJob?.cancel()
        activeGenerationJob = null
        _isGenerating.value = false
        _agentStep.value = null
    }

    fun sendPrompt(overridePrompt: String? = null) {
        val rawPrompt = (overridePrompt ?: _composerText.value).trim()
        val attachment = _pendingAttachment.value
        if (rawPrompt.isBlank() && attachment == null) return
        if (_isGenerating.value) return

        val effectivePrompt = rawPrompt.ifBlank {
            when (attachment?.type) {
                AttachmentType.IMAGE -> "Is image ko analyze karke explain karo."
                AttachmentType.VIDEO -> "Is video ko analyze karo."
                AttachmentType.PDF -> "Is PDF document ko summarize karo."
                else -> "Hello"
            }
        }

        _composerText.value = ""
        _pendingAttachment.value = null
        _isGenerating.value = true
        _streamingText.value = ""
        _agentStep.value = "Preparing request…"

        val existingMessages = (messagesState.value as? StreamState.Success)?.data.orEmpty()
        val lastImagePath = existingMessages
            .lastOrNull {
                (it.mediaType == AttachmentType.IMAGE || it.mediaType == AttachmentType.EDITED_IMAGE) &&
                    !it.localMediaPath.isNullOrBlank() &&
                    File(it.localMediaPath).exists()
            }?.localMediaPath

        val profile = currentProfile()

        activeGenerationJob = viewModelScope.launch {
            var chatId = _activeChatId.value
            try {
                if (chatId.isNullOrBlank()) {
                    val newTitle = effectivePrompt.replace("\n", " ").take(42).ifBlank { "New chat" }
                    chatId = repository.createChat(title = newTitle).getOrThrow()
                    _activeChatId.value = chatId
                }

                val isFirstTurn = existingMessages.isEmpty()
                val titleUpdate = if (isFirstTurn) {
                    effectivePrompt.replace("\n", " ").take(42).ifBlank { "New chat" }
                } else null

                repository.addMessage(
                    chatId = chatId,
                    role = MessageRole.USER,
                    text = effectivePrompt,
                    attachmentType = attachment?.type ?: AttachmentType.NONE,
                    attachmentName = attachment?.displayName,
                    localMediaPath = attachment?.localPath,
                    newChatTitle = titleUpdate
                ).getOrThrow()

                val route = if (profile.agentMode) {
                    _agentStep.value = "Selecting best AI tool…"
                    aiService.routeUserRequest(
                        userText = effectivePrompt,
                        hasAttachedImage = attachment?.type == AttachmentType.IMAGE,
                        hasActiveImageInChat = lastImagePath != null,
                        hasAttachedVideo = attachment?.type == AttachmentType.VIDEO,
                        hasAttachedPdf = attachment?.type == AttachmentType.PDF
                    )
                } else {
                    when (attachment?.type) {
                        AttachmentType.IMAGE -> com.example.data.AgentRouteDecision(
                            AgentTool.ANALYZE_IMAGE, effectivePrompt, "Analyzing image"
                        )
                        AttachmentType.VIDEO -> com.example.data.AgentRouteDecision(
                            AgentTool.ANALYZE_VIDEO, effectivePrompt, "Analyzing video"
                        )
                        AttachmentType.PDF -> com.example.data.AgentRouteDecision(
                            AgentTool.ANALYZE_DOCUMENT, effectivePrompt, "Reading PDF"
                        )
                        else -> com.example.data.AgentRouteDecision(
                            AgentTool.CHAT, effectivePrompt, "Answering with Gemini"
                        )
                    }
                }

                when (route.tool) {
                    AgentTool.GENERATE_IMAGE -> {
                        _agentStep.value = "Generating image with ${profile.imageModel} (may take 30–60s)…"
                        val bitmap = aiService.generateImage(profile.imageModel, route.prompt)
                        val saved = MediaUtils.saveBitmapToPrivateMedia(appContext, bitmap, "skyro_gen")
                        val reply = "Generated your image using ${profile.imageModel}. Tap Save to add it to your gallery or Edit to refine it."
                        repository.addMessage(
                            chatId = chatId,
                            role = MessageRole.ASSISTANT,
                            text = reply,
                            toolUsed = "GENERATE_IMAGE",
                            attachmentType = AttachmentType.EDITED_IMAGE,
                            attachmentName = saved.name,
                            localMediaPath = saved.absolutePath
                        ).getOrThrow()
                        maybeAutoSpeak(profile, reply)
                    }

                    AgentTool.EDIT_IMAGE -> {
                        val targetPath = if (attachment?.type == AttachmentType.IMAGE) {
                            attachment.localPath
                        } else lastImagePath
                        if (targetPath == null) {
                            val reply = "Please attach an image first (or generate one) so I know which image to edit."
                            repository.addMessage(chatId, MessageRole.ASSISTANT, reply, toolUsed = "EDIT_IMAGE")
                        } else {
                            val srcBitmap = MediaUtils.loadScaledBitmap(targetPath)
                                ?: throw IllegalStateException("Could not decode the image to edit.")
                            _agentStep.value = "Editing image with ${profile.imageModel} (may take 30–60s)…"
                            val edited = aiService.editImage(profile.imageModel, srcBitmap, effectivePrompt)
                            val saved = MediaUtils.saveBitmapToPrivateMedia(appContext, edited, "skyro_edit")
                            val reply = "Done — here is your edited image from ${profile.imageModel}. You can ask follow-up edits like \"isko aur bright karo\"."
                            repository.addMessage(
                                chatId = chatId,
                                role = MessageRole.ASSISTANT,
                                text = reply,
                                toolUsed = "EDIT_IMAGE",
                                attachmentType = AttachmentType.EDITED_IMAGE,
                                attachmentName = saved.name,
                                localMediaPath = saved.absolutePath
                            ).getOrThrow()
                            maybeAutoSpeak(profile, reply)
                        }
                    }

                    AgentTool.ANALYZE_IMAGE -> {
                        val targetPath = attachment?.localPath ?: lastImagePath
                        if (targetPath == null) {
                            val reply = "Attach an image and I'll analyze it right away."
                            repository.addMessage(chatId, MessageRole.ASSISTANT, reply, toolUsed = "ANALYZE_IMAGE")
                        } else {
                            val bitmap = MediaUtils.loadScaledBitmap(targetPath)
                                ?: throw IllegalStateException("Could not open attached image.")
                            _agentStep.value = "Analyzing image with ${profile.textModel}…"
                            val reply = aiService.streamMultimodal(
                                modelId = profile.textModel,
                                promptContent = content {
                                    image(bitmap)
                                    text(effectivePrompt)
                                },
                                onPartial = { _streamingText.value = it }
                            )
                            repository.addMessage(
                                chatId = chatId,
                                role = MessageRole.ASSISTANT,
                                text = reply.ifBlank { "No response returned." },
                                toolUsed = "ANALYZE_IMAGE"
                            ).getOrThrow()
                            maybeAutoSpeak(profile, reply)
                        }
                    }

                    AgentTool.ANALYZE_DOCUMENT -> {
                        val pdfPath = attachment?.localPath
                        if (pdfPath == null) {
                            repository.addMessage(
                                chatId, MessageRole.ASSISTANT,
                                "Please attach a PDF file to summarize or ask questions about it.",
                                toolUsed = "ANALYZE_DOCUMENT"
                            )
                        } else {
                            val file = File(pdfPath)
                            if (file.length() > MAX_INLINE_BYTES) {
                                repository.addMessage(
                                    chatId, MessageRole.ASSISTANT,
                                    "This PDF is ${MediaUtils.formatBytes(file.length())}, which exceeds the 18 MB inline upload limit. Please use a smaller or split PDF.",
                                    toolUsed = "ANALYZE_DOCUMENT",
                                    status = MessageStatus.ERROR
                                )
                            } else {
                                _agentStep.value = "Reading PDF (${MediaUtils.formatBytes(file.length())})…"
                                val bytes = file.readBytes()
                                val reply = aiService.analyzeDocument(
                                    modelId = profile.textModel,
                                    pdfBytes = bytes,
                                    question = effectivePrompt,
                                    onPartial = { _streamingText.value = it }
                                )
                                repository.addMessage(
                                    chatId = chatId,
                                    role = MessageRole.ASSISTANT,
                                    text = reply.ifBlank { "No response returned." },
                                    toolUsed = "ANALYZE_DOCUMENT"
                                ).getOrThrow()
                                maybeAutoSpeak(profile, reply)
                            }
                        }
                    }

                    AgentTool.ANALYZE_VIDEO -> {
                        val videoPath = attachment?.localPath
                        if (videoPath == null) {
                            repository.addMessage(
                                chatId, MessageRole.ASSISTANT,
                                "Please attach a video file to analyze.",
                                toolUsed = "ANALYZE_VIDEO"
                            )
                        } else {
                            val file = File(videoPath)
                            val meta = runCatching { VideoProcessor.readMetadata(file) }.getOrNull()
                            val reply = if (file.length() <= MAX_INLINE_BYTES) {
                                _agentStep.value = "Analyzing video inline with ${profile.textModel}…"
                                val bytes = file.readBytes()
                                aiService.analyzeVideoInline(
                                    modelId = profile.textModel,
                                    videoBytes = bytes,
                                    mimeType = attachment.mimeType,
                                    question = effectivePrompt,
                                    onPartial = { _streamingText.value = it }
                                )
                            } else {
                                _agentStep.value = "Extracting keyframes for large video analysis…"
                                val frames = VideoProcessor.extractKeyframes(file, frameCount = 4)
                                if (frames.isEmpty()) {
                                    throw IllegalStateException("Could not extract keyframes from this video.")
                                }
                                aiService.analyzeVideoKeyframes(
                                    modelId = profile.textModel,
                                    frames = frames,
                                    durationMs = meta?.durationMs ?: 0L,
                                    question = effectivePrompt,
                                    onPartial = { _streamingText.value = it }
                                )
                            }
                            repository.addMessage(
                                chatId = chatId,
                                role = MessageRole.ASSISTANT,
                                text = reply.ifBlank { "No response returned." },
                                toolUsed = "ANALYZE_VIDEO"
                            ).getOrThrow()
                            maybeAutoSpeak(profile, reply)
                        }
                    }

                    AgentTool.UNSUPPORTED_VIDEO_OP -> {
                        val honestMessage = """
                            **Honest capability status**
                            
                            I cannot run cloud video generation (text/image-to-video) or add burned-in captions, transitions, cropping, and music mixing directly from the Android app without a connected media-processing backend.
                            
                            **What works right now for real:**
                            - **Video Understanding:** Attach any video in chat or Media Studio and I'll analyze its content with Gemini.
                            - **Real MP4 Trim & Audio Mute:** Open **Media Studio → Video** to losslessly trim clips and mute/keep audio using Android's native `MediaExtractor`/`MediaMuxer`.
                            
                            **What requires external services / billing:**
                            - Cloud video generation (e.g., Vertex AI Veo or Runway API)
                            - FFmpeg server backend for captions, transitions, crops, and music overlays
                        """.trimIndent()
                        repository.addMessage(
                            chatId = chatId,
                            role = MessageRole.ASSISTANT,
                            text = honestMessage,
                            toolUsed = "VIDEO_STATUS",
                            status = MessageStatus.NEEDS_EXTERNAL_SERVICE
                        ).getOrThrow()
                        maybeAutoSpeak(profile, honestMessage)
                    }

                    AgentTool.CHAT -> {
                        _agentStep.value = "Thinking with ${profile.textModel}…"
                        val history = existingMessages.takeLast(14).map { msg ->
                            val roleName = if (msg.messageRole == MessageRole.USER) "user" else "model"
                            content(roleName) { text(msg.text) }
                        }
                        val reply = aiService.streamChat(
                            modelId = profile.textModel,
                            history = history,
                            userContent = content("user") { text(effectivePrompt) },
                            onPartial = { _streamingText.value = it }
                        )
                        repository.addMessage(
                            chatId = chatId,
                            role = MessageRole.ASSISTANT,
                            text = reply.ifBlank { "Model returned an empty response." },
                            toolUsed = "CHAT"
                        ).getOrThrow()
                        maybeAutoSpeak(profile, reply)
                    }
                }

                // Trigger local automatic backup if enabled
                if (profile.autoBackup) {
                    viewModelScope.launch {
                        repository.createBackupSnapshot(
                            label = "Auto Backup",
                            backupType = BackupType.AUTO,
                            notes = "Automatic snapshot after chat turn"
                        )
                    }
                }
            } catch (e: TimeoutCancellationException) {
                Log.e(TAG, "AI request timed out", e)
                val targetChat = chatId
                if (!targetChat.isNullOrBlank()) {
                    repository.addMessage(
                        targetChat,
                        MessageRole.ASSISTANT,
                        "Request timed out before completing. Please check your connection and retry.",
                        status = MessageStatus.ERROR
                    )
                }
                showMessage("Request timed out.")
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "AI execution error", e)
                val errMsg = e.localizedMessage ?: "AI request failed."
                val targetChat = chatId
                if (!targetChat.isNullOrBlank()) {
                    repository.addMessage(
                        targetChat,
                        MessageRole.ASSISTANT,
                        "Error: $errMsg",
                        status = MessageStatus.ERROR
                    )
                }
                showMessage(errMsg)
            } finally {
                _streamingText.value = ""
                _agentStep.value = null
                _isGenerating.value = false
                activeGenerationJob = null
            }
        }
    }

    private fun maybeAutoSpeak(profile: UserProfile, text: String) {
        if (profile.autoSpeak && text.isNotBlank()) {
            voiceController.speak(text, profile.preferredLanguage)
        }
    }

    fun togglePinChat(chat: ChatSession) {
        viewModelScope.launch {
            repository.togglePinChat(chat.id, !chat.pinned)
                .onFailure { showMessage("Failed to update chat pin.") }
        }
    }

    fun deleteChat(chatId: String) {
        viewModelScope.launch {
            repository.deleteChat(chatId)
                .onSuccess {
                    if (_activeChatId.value == chatId) startNewChat()
                    showMessage("Chat deleted.")
                }
                .onFailure { showMessage("Failed to delete chat.") }
        }
    }

    fun saveMessageAsProject(message: ChatMessage) {
        viewModelScope.launch {
            val category = when (message.mediaType) {
                AttachmentType.IMAGE, AttachmentType.EDITED_IMAGE -> ProjectCategory.IMAGE
                AttachmentType.VIDEO, AttachmentType.TRIMMED_VIDEO -> ProjectCategory.VIDEO
                AttachmentType.PDF -> ProjectCategory.DOCUMENT
                else -> ProjectCategory.CHAT
            }
            val title = message.text.lineSequence().firstOrNull { it.isNotBlank() }
                ?.take(60) ?: "Saved SKYRO Output"
            repository.saveProject(
                title = title,
                category = category,
                summary = message.text.take(4000),
                sourceChatId = _activeChatId.value,
                localFilePath = message.localMediaPath
            ).onSuccess {
                showMessage("Saved to Projects.")
            }.onFailure {
                showMessage("Failed to save project.")
            }
        }
    }

    fun deleteProject(projectId: String) {
        viewModelScope.launch {
            repository.deleteProject(projectId)
                .onSuccess { showMessage("Project deleted.") }
                .onFailure { showMessage("Failed to delete project.") }
        }
    }

    // ---- Media Studio ----

    fun updateStudioImagePrompt(prompt: String) {
        _studioState.value = _studioState.value.copy(imagePrompt = prompt)
    }

    fun pickStudioSourceImage(uri: Uri) {
        viewModelScope.launch {
            runCatching {
                MediaUtils.copyUriToPrivateMedia(appContext, uri, AttachmentType.IMAGE, "jpg")
            }.onSuccess { att ->
                _studioState.value = _studioState.value.copy(
                    sourceImagePath = att.localPath,
                    imageError = null
                )
            }.onFailure {
                _studioState.value = _studioState.value.copy(imageError = it.localizedMessage)
            }
        }
    }

    fun clearStudioSourceImage() {
        _studioState.value = _studioState.value.copy(sourceImagePath = null)
    }

    fun runStudioImageGenOrEdit() {
        val st = _studioState.value
        val prompt = st.imagePrompt.trim()
        if (prompt.isBlank() || st.isImageLoading) return
        val imageModelId = currentProfile().imageModel

        viewModelScope.launch {
            _studioState.value = st.copy(isImageLoading = true, imageError = null)
            try {
                val bitmap: Bitmap = if (st.sourceImagePath != null) {
                    val src = MediaUtils.loadScaledBitmap(st.sourceImagePath)
                        ?: throw IllegalStateException("Could not decode selected image.")
                    aiService.editImage(imageModelId, src, prompt)
                } else {
                    aiService.generateImage(imageModelId, prompt)
                }
                val file = MediaUtils.saveBitmapToPrivateMedia(appContext, bitmap, "skyro_studio")
                _studioState.value = _studioState.value.copy(
                    isImageLoading = false,
                    generatedImagePath = file.absolutePath,
                    imageError = null
                )
                repository.saveProject(
                    title = prompt.take(60),
                    category = ProjectCategory.IMAGE,
                    summary = "Model: $imageModelId\nPrompt: $prompt",
                    localFilePath = file.absolutePath
                )
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Studio image error", e)
                _studioState.value = _studioState.value.copy(
                    isImageLoading = false,
                    imageError = e.localizedMessage ?: "Image generation/editing failed."
                )
            }
        }
    }

    fun loadStudioVideo(uri: Uri) {
        viewModelScope.launch {
            _studioState.value = _studioState.value.copy(videoError = null, videoAnalysis = null)
            runCatching {
                val att = MediaUtils.copyUriToPrivateMedia(appContext, uri, AttachmentType.VIDEO, "mp4")
                val meta = VideoProcessor.readMetadata(File(att.localPath))
                att to meta
            }.onSuccess { (att, meta) ->
                _studioState.value = _studioState.value.copy(
                    videoPath = att.localPath,
                    videoName = att.displayName,
                    videoMetadata = meta,
                    trimStartFraction = 0f,
                    trimEndFraction = 1f,
                    trimmedVideoPath = null,
                    videoError = null
                )
            }.onFailure {
                _studioState.value = _studioState.value.copy(
                    videoError = it.localizedMessage ?: "Could not load video."
                )
            }
        }
    }

    fun updateVideoTrimRange(start: Float, end: Float) {
        _studioState.value = _studioState.value.copy(
            trimStartFraction = start.coerceIn(0f, 0.98f),
            trimEndFraction = end.coerceIn((start + 0.02f).coerceAtMost(1f), 1f)
        )
    }

    fun setVideoIncludeAudio(include: Boolean) {
        _studioState.value = _studioState.value.copy(includeAudio = include)
    }

    fun updateVideoQuestion(question: String) {
        _studioState.value = _studioState.value.copy(videoQuestion = question)
    }

    fun executeVideoTrim() {
        val st = _studioState.value
        val path = st.videoPath ?: return
        val meta = st.videoMetadata ?: return
        if (meta.durationMs <= 0L) {
            _studioState.value = st.copy(videoError = "Invalid video duration.")
            return
        }
        val startMs = (meta.durationMs * st.trimStartFraction).toLong()
        val endMs = (meta.durationMs * st.trimEndFraction).toLong().coerceAtLeast(startMs + 500L)
            .coerceAtMost(meta.durationMs)

        viewModelScope.launch {
            _studioState.value = st.copy(isVideoProcessing = true, videoError = null)
            VideoProcessor.trimAndProcessVideo(
                context = appContext,
                inputFile = File(path),
                startMs = startMs,
                endMs = endMs,
                includeAudio = st.includeAudio
            ).onSuccess { outFile ->
                _studioState.value = _studioState.value.copy(
                    isVideoProcessing = false,
                    trimmedVideoPath = outFile.absolutePath
                )
                repository.saveProject(
                    title = "Trimmed: ${st.videoName ?: "Video"}",
                    category = ProjectCategory.VIDEO,
                    summary = "Range: ${MediaUtils.formatDuration(startMs)}–${MediaUtils.formatDuration(endMs)} · Audio: ${if (st.includeAudio) "Kept" else "Muted"}",
                    localFilePath = outFile.absolutePath
                )
                showMessage("Video processed: ${outFile.name}")
            }.onFailure { err ->
                _studioState.value = _studioState.value.copy(
                    isVideoProcessing = false,
                    videoError = err.localizedMessage ?: "Failed to trim video."
                )
            }
        }
    }

    fun analyzeStudioVideo() {
        val st = _studioState.value
        val path = st.videoPath ?: return
        val question = st.videoQuestion.ifBlank { "Summarize what happens in this video." }
        val modelId = currentProfile().textModel

        viewModelScope.launch {
            _studioState.value = st.copy(isVideoProcessing = true, videoError = null, videoAnalysis = "")
            try {
                val file = File(path)
                val meta = st.videoMetadata
                val reply = if (file.length() <= MAX_INLINE_BYTES) {
                    aiService.analyzeVideoInline(
                        modelId = modelId,
                        videoBytes = file.readBytes(),
                        mimeType = meta?.mimeType ?: "video/mp4",
                        question = question,
                        onPartial = { text ->
                            _studioState.value = _studioState.value.copy(videoAnalysis = text)
                        }
                    )
                } else {
                    val frames = VideoProcessor.extractKeyframes(file, frameCount = 4)
                    aiService.analyzeVideoKeyframes(
                        modelId = modelId,
                        frames = frames,
                        durationMs = meta?.durationMs ?: 0L,
                        question = question,
                        onPartial = { text ->
                            _studioState.value = _studioState.value.copy(videoAnalysis = text)
                        }
                    )
                }
                _studioState.value = _studioState.value.copy(
                    isVideoProcessing = false,
                    videoAnalysis = reply
                )
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                _studioState.value = _studioState.value.copy(
                    isVideoProcessing = false,
                    videoError = e.localizedMessage ?: "Video analysis failed."
                )
            }
        }
    }

    fun loadStudioPdf(uri: Uri) {
        viewModelScope.launch {
            _studioState.value = _studioState.value.copy(pdfError = null, pdfAnswer = null)
            runCatching {
                MediaUtils.copyUriToPrivateMedia(appContext, uri, AttachmentType.PDF, "pdf")
            }.onSuccess { att ->
                _studioState.value = _studioState.value.copy(
                    pdfPath = att.localPath,
                    pdfName = att.displayName,
                    pdfPageCount = att.pageCount,
                    pdfSizeBytes = att.sizeBytes,
                    pdfError = null
                )
            }.onFailure {
                _studioState.value = _studioState.value.copy(
                    pdfError = it.localizedMessage ?: "Could not load PDF."
                )
            }
        }
    }

    fun updatePdfQuestion(q: String) {
        _studioState.value = _studioState.value.copy(pdfQuestion = q)
    }

    fun askStudioPdf() {
        val st = _studioState.value
        val path = st.pdfPath ?: return
        val file = File(path)
        if (file.length() > MAX_INLINE_BYTES) {
            _studioState.value = st.copy(
                pdfError = "PDF is ${MediaUtils.formatBytes(file.length())}, above the 18 MB inline limit."
            )
            return
        }
        val question = st.pdfQuestion.ifBlank { "Summarize this PDF document clearly with bullet points." }
        val modelId = currentProfile().textModel

        viewModelScope.launch {
            _studioState.value = st.copy(isPdfLoading = true, pdfError = null, pdfAnswer = "")
            try {
                val reply = aiService.analyzeDocument(
                    modelId = modelId,
                    pdfBytes = file.readBytes(),
                    question = question,
                    onPartial = { text ->
                        _studioState.value = _studioState.value.copy(pdfAnswer = text)
                    }
                )
                _studioState.value = _studioState.value.copy(isPdfLoading = false, pdfAnswer = reply)
                repository.saveProject(
                    title = "PDF: ${st.pdfName ?: "Document"}",
                    category = ProjectCategory.DOCUMENT,
                    summary = reply.take(4000),
                    localFilePath = path
                )
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                _studioState.value = _studioState.value.copy(
                    isPdfLoading = false,
                    pdfError = e.localizedMessage ?: "PDF analysis failed."
                )
            }
        }
    }

    // ---- Settings & Data Ownership ----

    fun updatePreferences(
        preferredLanguage: String? = null,
        textModel: String? = null,
        imageModel: String? = null,
        autoSpeak: Boolean? = null,
        agentMode: Boolean? = null,
        autoBackup: Boolean? = null,
        trainingConsent: Boolean? = null
    ) {
        viewModelScope.launch {
            repository.updatePreferences(
                preferredLanguage = preferredLanguage,
                textModel = textModel,
                imageModel = imageModel,
                autoSpeak = autoSpeak,
                agentMode = agentMode,
                autoBackup = autoBackup,
                trainingConsent = trainingConsent
            ).onFailure {
                showMessage("Failed to save setting: ${it.localizedMessage}")
            }
        }
    }

    fun createManualBackup() {
        viewModelScope.launch {
            _isBusyBackup.value = true
            repository.createBackupSnapshot(
                label = "Manual Backup",
                backupType = BackupType.MANUAL,
                notes = "Created from Data & Control"
            ).onSuccess {
                showMessage("Backup saved (${it.chatCount} chats, ${it.projectCount} projects).")
            }.onFailure {
                showMessage("Backup failed: ${it.localizedMessage}")
            }
            _isBusyBackup.value = false
        }
    }

    fun prepareJsonExport(onReady: (String) -> Unit) {
        viewModelScope.launch {
            _isBusyBackup.value = true
            repository.buildFullExport()
                .onSuccess { summary ->
                    lastExportSummary = summary
                    onReady(summary.json)
                }
                .onFailure {
                    showMessage("Export failed: ${it.localizedMessage}")
                }
            _isBusyBackup.value = false
        }
    }

    fun writeExportToUri(uri: Uri) {
        val summary = lastExportSummary ?: return
        viewModelScope.launch {
            runCatching {
                appContext.contentResolver.openOutputStream(uri)?.use { out ->
                    out.write(summary.json.toByteArray(Charsets.UTF_8))
                } ?: throw IllegalStateException("Could not open destination file.")
            }.onSuccess {
                repository.recordExportEvent(summary, "Portable JSON Export", BackupType.EXPORT_JSON)
                showMessage("Exported ${MediaUtils.formatBytes(summary.sizeBytes)} JSON backup.")
            }.onFailure {
                showMessage("Could not save export file: ${it.localizedMessage}")
            }
        }
    }

    fun restoreBackupFromUri(uri: Uri) {
        viewModelScope.launch {
            _isBusyBackup.value = true
            runCatching {
                val json = appContext.contentResolver.openInputStream(uri)?.bufferedReader()?.use { it.readText() }
                    ?: throw IllegalStateException("Could not read selected backup file.")
                repository.restoreFromJson(json).getOrThrow()
            }.onSuccess { summary ->
                showMessage("Restored ${summary.chatCount} chats, ${summary.messageCount} messages, ${summary.projectCount} projects.")
            }.onFailure {
                showMessage("Restore failed: ${it.localizedMessage}")
            }
            _isBusyBackup.value = false
        }
    }

    fun getLocalAutoBackupFile(): File? = repository.getLocalAutoBackupFile()

    fun deleteAllUserData(onComplete: () -> Unit) {
        viewModelScope.launch {
            _isBusyBackup.value = true
            repository.deleteAllUserData()
                .onSuccess {
                    startNewChat()
                    showMessage("All your SKYRO data has been deleted.")
                    onComplete()
                }
                .onFailure {
                    showMessage("Deletion failed: ${it.localizedMessage}")
                }
            _isBusyBackup.value = false
        }
    }

    fun saveImageFileToGallery(path: String) {
        viewModelScope.launch {
            val file = File(path)
            MediaUtils.saveImageToGallery(appContext, file, file.name)
                .onSuccess { showMessage(it) }
                .onFailure { showMessage("Save failed: ${it.localizedMessage}") }
        }
    }

    fun saveVideoFileToGallery(path: String) {
        viewModelScope.launch {
            val file = File(path)
            MediaUtils.saveVideoToGallery(appContext, file, file.name)
                .onSuccess { showMessage(it) }
                .onFailure { showMessage("Save failed: ${it.localizedMessage}") }
        }
    }

    override fun onCleared() {
        super.onCleared()
        voiceController.release()
    }

    companion object {
        fun provideFactory(
            context: Context,
            userId: String
        ): ViewModelProvider.Factory = viewModelFactory {
            initializer {
                val appCtx = context.applicationContext
                MainViewModel(
                    appContext = appCtx,
                    repository = SkyroRepository(appCtx),
                    aiService = SkyroAiService(),
                    voiceController = VoiceController(appCtx),
                    currentUserId = userId
                )
            }
        }
    }
}
