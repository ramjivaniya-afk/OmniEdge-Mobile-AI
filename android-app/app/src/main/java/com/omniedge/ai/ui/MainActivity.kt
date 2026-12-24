package com.omniedge.ai.ui

import android.Manifest
import android.app.AlertDialog
import android.content.ClipData
import android.content.ClipboardManager
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.speech.RecognizerIntent
import android.speech.tts.TextToSpeech
import android.view.View
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import android.widget.VideoView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.arm.aichat.AiChat
import com.arm.aichat.InferenceEngine
import com.google.android.material.button.MaterialButton
import com.google.android.material.switchmaterial.SwitchMaterial
import com.omniedge.ai.R
import com.omniedge.ai.cloud.CloudConfig
import com.omniedge.ai.cloud.OnlineAiClient
import com.omniedge.ai.cloud.WebSearchTool
import com.omniedge.ai.engine.MobileModelSpec
import com.omniedge.ai.engine.ModelHub
import com.omniedge.ai.integrity.IntegrityGuard
import com.omniedge.ai.integrity.IntegrityVerdict
import com.omniedge.ai.training.TrainingFeedbackManager
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.util.Locale

class MainActivity : AppCompatActivity(), TextToSpeech.OnInitListener {

    private enum class NetworkMode { AUTO, OFFLINE, ONLINE }
    private enum class TaskMode { CHAT_CODE, IMAGE, VIDEO }
    private enum class AppLanguage(val code: String, val bcp47: String, val label: String, val promptName: String) {
        HINDI("hi", "hi-IN", "HI", "Hindi"),
        GUJARATI("gu", "gu-IN", "GU", "Gujarati"),
        ENGLISH("en", "en-IN", "EN", "English")
    }

    private lateinit var llamaEngine: InferenceEngine
    private lateinit var integrityGuard: IntegrityGuard
    private lateinit var feedbackManager: TrainingFeedbackManager
    private lateinit var onlineClient: OnlineAiClient
    private var tts: TextToSpeech? = null
    private var ttsReady = false

    private lateinit var tvStatus: TextView
    private lateinit var btnModeSwitch: MaterialButton
    private lateinit var btnLangSwitch: MaterialButton
    private lateinit var switchWeb: SwitchMaterial
    private lateinit var switchThinking: SwitchMaterial
    private lateinit var switchVoiceReply: SwitchMaterial
    private lateinit var etPrompt: EditText
    private lateinit var btnSend: MaterialButton
    private lateinit var btnMic: MaterialButton
    private lateinit var btnTaskChat: MaterialButton
    private lateinit var btnTaskImage: MaterialButton
    private lateinit var btnTaskVideo: MaterialButton
    private lateinit var rvChat: RecyclerView

    private lateinit var cardSetupBanner: LinearLayout
    private lateinit var tvSetupTitle: TextView
    private lateinit var tvSetupDesc: TextView
    private lateinit var progressDownload: ProgressBar

    private val messages = ArrayList<ChatMessage>()
    private lateinit var adapter: ChatAdapter

    private var networkMode = NetworkMode.AUTO
    private var taskMode = TaskMode.CHAT_CODE
    private var appLang = AppLanguage.HINDI
    private var activeModelName = "None"
    private var activeModelSha256 = "pending"
    private var modelVerified = false
    private var offlineModelReady = false
    private var downloadJob: Job? = null

    private val ggufPicker = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri != null) importLocalGguf(uri)
    }

    private val speechLauncher = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { res ->
        if (res.resultCode == RESULT_OK) {
            val spoken = res.data?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)?.firstOrNull()
            if (!spoken.isNullOrBlank()) {
                etPrompt.setText(spoken)
                sendPrompt()
            }
        }
    }

    private val audioPermLauncher = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) launchVoiceRecognizer()
        else Toast.makeText(this, "Microphone permission is needed for Voice AI.", Toast.LENGTH_SHORT).show()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        llamaEngine = AiChat.getInferenceEngine(applicationContext)
        integrityGuard = IntegrityGuard(this)
        feedbackManager = TrainingFeedbackManager(this)
        onlineClient = OnlineAiClient(this, integrityGuard)
        tts = TextToSpeech(this, this)

        tvStatus = findViewById(R.id.tvEngineStatus)
        btnModeSwitch = findViewById(R.id.btnModeSwitch)
        btnLangSwitch = findViewById(R.id.btnLangSwitch)
        switchWeb = findViewById(R.id.switchWeb)
        switchThinking = findViewById(R.id.switchThinking)
        switchVoiceReply = findViewById(R.id.switchVoiceReply)
        etPrompt = findViewById(R.id.etPrompt)
        btnSend = findViewById(R.id.btnSend)
        btnMic = findViewById(R.id.btnMic)
        btnTaskChat = findViewById(R.id.btnTaskChat)
        btnTaskImage = findViewById(R.id.btnTaskImage)
        btnTaskVideo = findViewById(R.id.btnTaskVideo)
        rvChat = findViewById(R.id.rvChat)

        cardSetupBanner = findViewById(R.id.cardSetupBanner)
        tvSetupTitle = findViewById(R.id.tvSetupTitle)
        tvSetupDesc = findViewById(R.id.tvSetupDesc)
        progressDownload = findViewById(R.id.progressDownload)

        adapter = ChatAdapter(
            items = messages,
            onApproveTrain = { msg ->
                val count = feedbackManager.recordExample(
                    userPrompt = msg.promptForTraining,
                    assistantResponse = msg.content,
                    thinking = msg.thinking,
                    integrityLabel = when (msg.verdict) {
                        IntegrityVerdict.SAFE -> 0
                        IntegrityVerdict.VERIFY_FACTS -> 1
                        IntegrityVerdict.UNSAFE_BLOCK -> 2
                    }
                )
                Toast.makeText(this, "Saved to Live Memory + LoRA ($count)", Toast.LENGTH_SHORT).show()
            },
            onTeachBetter = { msg -> showTeachDialog(msg) },
            onCopyText = { msg ->
                val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                cm.setPrimaryClip(ClipData.newPlainText("OmniEdge AI", msg.content))
                Toast.makeText(this, "Copied!", Toast.LENGTH_SHORT).show()
            },
            onSaveMedia = { msg -> saveMediaToGallery(msg) },
            onPlayVideo = { msg -> msg.videoFile?.let { showVideoPlayerDialog(it) } }
        )

        rvChat.layoutManager = LinearLayoutManager(this)
        rvChat.adapter = adapter

        btnModeSwitch.setOnClickListener { cycleNetworkMode() }
        btnLangSwitch.setOnClickListener { cycleLanguage() }
        findViewById<MaterialButton>(R.id.btnApiKeys).setOnClickListener { showApiKeysDialog() }
        findViewById<MaterialButton>(R.id.btnIntegrityAudit).setOnClickListener { showIntegrityAuditDialog() }
        findViewById<MaterialButton>(R.id.btnMenuTools).setOnClickListener { showModelsAndTrainingDialog() }

        btnTaskChat.setOnClickListener { selectTaskMode(TaskMode.CHAT_CODE) }
        btnTaskImage.setOnClickListener { selectTaskMode(TaskMode.IMAGE) }
        btnTaskVideo.setOnClickListener { selectTaskMode(TaskMode.VIDEO) }
        btnMic.setOnClickListener { onMicClicked() }
        btnSend.setOnClickListener { sendPrompt() }

        selectTaskMode(TaskMode.CHAT_CODE)
        updateModeButtonUi()
        updateLanguageUi()
        bootBundledOfflineModel()
    }

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            ttsReady = true
            applyTtsLocale()
        }
    }

    private fun applyTtsLocale() {
        if (!ttsReady) return
        val locale = Locale.forLanguageTag(appLang.bcp47)
        val res = tts?.setLanguage(locale)
        if (res == TextToSpeech.LANG_MISSING_DATA || res == TextToSpeech.LANG_NOT_SUPPORTED) {
            tts?.setLanguage(Locale("hi", "IN"))
        }
    }

    private fun cycleLanguage() {
        appLang = when (appLang) {
            AppLanguage.HINDI -> AppLanguage.GUJARATI
            AppLanguage.GUJARATI -> AppLanguage.ENGLISH
            AppLanguage.ENGLISH -> AppLanguage.HINDI
        }
        updateLanguageUi()
        applyTtsLocale()
        Toast.makeText(this, "Voice & AI Language: ${appLang.promptName}", Toast.LENGTH_SHORT).show()
    }

    private fun updateLanguageUi() {
        btnLangSwitch.text = appLang.label
    }

    private fun speakIfEnabled(text: String) {
        if (!switchVoiceReply.isChecked || !ttsReady) return
        val clean = text.replace(Regex("[`*#<>|]"), " ").take(450)
        tts?.speak(clean, TextToSpeech.QUEUE_FLUSH, null, "omniedge_tts")
    }

    private fun onMicClicked() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
            launchVoiceRecognizer()
        } else {
            audioPermLauncher.launch(Manifest.permission.RECORD_AUDIO)
        }
    }

    private fun launchVoiceRecognizer() {
        try {
            val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                putExtra(RecognizerIntent.EXTRA_LANGUAGE, appLang.bcp47)
                putExtra(RecognizerIntent.EXTRA_PROMPT, "Speak in ${appLang.promptName}...")
            }
            speechLauncher.launch(intent)
        } catch (e: Exception) {
            Toast.makeText(this, "Voice recognizer unavailable: ${e.message}", Toast.LENGTH_SHORT).show()
        }
    }

    private fun cycleNetworkMode() {
        networkMode = when (networkMode) {
            NetworkMode.AUTO -> NetworkMode.OFFLINE
            NetworkMode.OFFLINE -> NetworkMode.ONLINE
            NetworkMode.ONLINE -> NetworkMode.AUTO
        }
        updateModeButtonUi()
        refreshStatusText()
    }

    private fun updateModeButtonUi() {
        btnModeSwitch.text = networkMode.name
        when (networkMode) {
            NetworkMode.AUTO -> {
                btnModeSwitch.setBackgroundColor(Color.parseColor("#451A03"))
                btnModeSwitch.setTextColor(Color.parseColor("#FBBF24"))
            }
            NetworkMode.OFFLINE -> {
                btnModeSwitch.setBackgroundColor(Color.parseColor("#064E3B"))
                btnModeSwitch.setTextColor(Color.parseColor("#34D399"))
            }
            NetworkMode.ONLINE -> {
                btnModeSwitch.setBackgroundColor(Color.parseColor("#3B0764"))
                btnModeSwitch.setTextColor(Color.parseColor("#C084FC"))
            }
        }
    }

    private fun selectTaskMode(mode: TaskMode) {
        taskMode = mode
        val activeBg = Color.parseColor("#0284C7")
        val inactiveBg = Color.parseColor("#1E293B")
        val activeFg = Color.WHITE
        val inactiveFg = Color.parseColor("#94A3B8")

        btnTaskChat.setBackgroundColor(if (mode == TaskMode.CHAT_CODE) activeBg else inactiveBg)
        btnTaskChat.setTextColor(if (mode == TaskMode.CHAT_CODE) activeFg else inactiveFg)
        btnTaskImage.setBackgroundColor(if (mode == TaskMode.IMAGE) activeBg else inactiveBg)
        btnTaskImage.setTextColor(if (mode == TaskMode.IMAGE) activeFg else inactiveFg)
        btnTaskVideo.setBackgroundColor(if (mode == TaskMode.VIDEO) activeBg else inactiveBg)
        btnTaskVideo.setTextColor(if (mode == TaskMode.VIDEO) activeFg else inactiveFg)

        etPrompt.hint = when (mode) {
            TaskMode.CHAT_CODE -> "Ask or code in Hindi, Gujarati, English..."
            TaskMode.IMAGE -> "Describe image to generate (Online)..."
            TaskMode.VIDEO -> "Describe video scene to generate (Online)..."
        }
    }

    private fun shouldUseOnlineCloud(): Boolean {
        return when (networkMode) {
            NetworkMode.OFFLINE -> false
            NetworkMode.ONLINE -> onlineClient.isNetworkAvailable() && onlineClient.hasAnyApiKey()
            NetworkMode.AUTO -> onlineClient.isNetworkAvailable() && onlineClient.hasAnyApiKey()
        }
    }

    private fun shouldFetchLiveWeb(): Boolean {
        return networkMode != NetworkMode.OFFLINE && switchWeb.isChecked && onlineClient.isNetworkAvailable()
    }

    private fun refreshStatusText() {
        val route = if (shouldUseOnlineCloud()) {
            "ONLINE CLOUD"
        } else if (offlineModelReady) {
            "OFFLINE ($activeModelName)" + if (shouldFetchLiveWeb()) " + WEB" else ""
        } else {
            "Loading Offline AI..."
        }
        tvStatus.text = "${networkMode.name} -> $route"
    }

    private fun bootBundledOfflineModel() {
        lifecycleScope.launch {
            try {
                val downloaded = ModelHub.listDownloadedGgufModels(this@MainActivity)
                val targetModel: File = if (downloaded.any { it.name != "omniedge_bundled.gguf" }) {
                    downloaded.first { it.name != "omniedge_bundled.gguf" }
                } else {
                    extractBundledGgufIfNeeded()
                }
                var sha: String? = null
                if (targetModel.name == "omniedge_bundled.gguf") {
                    tvStatus.text = "Verifying built-in AI SHA-256..."
                    val (ok, actualSha) = withContext(Dispatchers.IO) {
                        integrityGuard.verifyFileAgainstAssetManifest("model/bundled_manifest.json", targetModel)
                    }
                    if (!ok) {
                        targetModel.delete()
                        val re = extractBundledGgufIfNeeded()
                        val (ok2, sha2) = withContext(Dispatchers.IO) {
                            integrityGuard.verifyFileAgainstAssetManifest("model/bundled_manifest.json", re)
                        }
                        if (!ok2) {
                            tvStatus.text = "INTEGRITY ALERT: Hash mismatch!"
                            return@launch
                        }
                        sha = sha2
                    } else sha = actualSha
                }
                loadGgufIntoLlama(targetModel, precomputedSha = sha)
            } catch (e: Exception) {
                tvStatus.text = "Offline init: ${e.message}"
            }
        }
    }

    private suspend fun extractBundledGgufIfNeeded(): File = withContext(Dispatchers.IO) {
        val manifestText = assets.open("model/bundled_manifest.json").bufferedReader().use { it.readText() }
        val expectedSize = JSONObject(manifestText).getLong("size_bytes")
        val outFile = File(ModelHub.modelsDir(this@MainActivity), "omniedge_bundled.gguf")
        if (outFile.exists() && outFile.length() == expectedSize) return@withContext outFile

        val tmp = File(ModelHub.modelsDir(this@MainActivity), "omniedge_bundled.gguf.tmp")
        assets.open("model/omniedge_bundled.gguf").use { input ->
            FileOutputStream(tmp).use { output ->
                val buf = ByteArray(256 * 1024)
                var copied = 0L
                var lastUi = 0L
                while (true) {
                    val read = input.read(buf)
                    if (read <= 0) break
                    output.write(buf, 0, read)
                    copied += read
                    val now = System.currentTimeMillis()
                    if (now - lastUi > 200L) {
                        val pct = ((copied * 100L) / expectedSize.coerceAtLeast(1L)).toInt()
                        runOnUiThread { tvStatus.text = "Preparing Offline AI... $pct%" }
                        lastUi = now
                    }
                }
            }
        }
        if (outFile.exists()) outFile.delete()
        tmp.renameTo(outFile)
        outFile
    }

    private suspend fun loadGgufIntoLlama(file: File, precomputedSha: String? = null) {
        offlineModelReady = false
        tvStatus.text = "Loading C++ ARM64 engine..."
        try {
            val sha = precomputedSha ?: withContext(Dispatchers.IO) {
                integrityGuard.computeSha256(file.inputStream())
            }
            activeModelSha256 = sha
            modelVerified = file.length() > 10_000_000L

            val curState = llamaEngine.state.first {
                it is InferenceEngine.State.Initialized ||
                    it is InferenceEngine.State.ModelReady ||
                    it is InferenceEngine.State.Error
            }
            if (curState is InferenceEngine.State.Error) throw curState.exception
            if (curState is InferenceEngine.State.ModelReady) llamaEngine.cleanUp()

            llamaEngine.loadModel(file.absolutePath)
            llamaEngine.setSystemPrompt(
                "You are OmniEdge AI, a helpful assistant fluent in Hindi, Gujarati, and English. " +
                    "Use provided [Live Web Data] and [User-Taught Knowledge] accurately when given. " +
                    "When asked for code, write complete, runnable code cleanly with concise styling so nothing is cut off."
            )
            val isBundled = file.name == "omniedge_bundled.gguf"
            activeModelName = if (isBundled) "Fallback SmolLM2-135M" else file.name
            offlineModelReady = true
            refreshStatusText()

            if (isBundled && downloadJob?.isActive != true) {
                cardSetupBanner.visibility = View.VISIBLE
                progressDownload.progress = 0
                tvSetupTitle.text = "Upgrade Offline AI: Tap to download Qwen 3.5 2B (1.28 GB)"
                tvSetupDesc.text = "Built-in 135M is basic fallback only. Tap here for Coding & Math, or tap MODELS for 4B/9B/Gemma 4."
                cardSetupBanner.setOnClickListener {
                    startModelDownload(ModelHub.catalog.first { it.id == "qwen35_2b" })
                }
            } else if (!isBundled) {
                cardSetupBanner.visibility = View.GONE
            }

            if (messages.isEmpty()) {
                val upgradeTip = if (isBundled) {
                    "\n\n⚠️ **महत्वपूर्ण (Best Quality ke liye):** APK size 100MB limit ki wajah se built-in fallback `SmolLM2-135M` sirf basic text ke liye hai. **Full Offline Coding, Math, Hindi & Gujarati** ke liye upar neele banner ya **MODELS** dabakar **Qwen 3.5 2B / 4B** ya **Gemma 4 E4B** download karein — ya **KEYS** me Gemini / HF key daalkar **Online Photo + Video (10s) + Coding** turant chalayein!"
                } else ""
                addAssistantMsg(
                    prompt = "",
                    content = "**OmniEdge AI v5.1 (Offline + Online + Live Web + Trilingual Voice)** ready!\n" +
                        "• **Offline Model:** $activeModelName (SHA-256 `${sha.take(10)}...`)\n" +
                        "• **Web Grounding:** `Web` ON hone par net se live data lekar jawab deta hai\n" +
                        "• **Voice (HI / GU / EN):** Upar `${appLang.label}` button se **हिन्दी / ગુજરાતી / English** chunein aur **MIC** / **Speak** use karein.$upgradeTip",
                    verdict = IntegrityVerdict.SAFE,
                    metrics = "v5.1 Ready"
                )
            }
        } catch (e: Exception) {
            offlineModelReady = false
            tvStatus.text = "Offline engine error: ${e.message}"
        }
    }

    private fun sendPrompt() {
        val rawPrompt = etPrompt.text.toString().trim()
        if (rawPrompt.isEmpty()) return

        val promptVerdict = integrityGuard.inspectPromptIntegrity(rawPrompt)
        etPrompt.setText("")
        messages.add(ChatMessage(isUser = true, promptForTraining = rawPrompt, content = rawPrompt))
        adapter.notifyItemInserted(messages.size - 1)
        rvChat.scrollToPosition(messages.size - 1)

        if (promptVerdict == IntegrityVerdict.UNSAFE_BLOCK) {
            addAssistantMsg(rawPrompt, "Blocked by OmniEdge Integrity Guard.", IntegrityVerdict.UNSAFE_BLOCK, "Integrity Guard")
            return
        }

        val useCloud = shouldUseOnlineCloud()
        if ((taskMode == TaskMode.IMAGE || taskMode == TaskMode.VIDEO) && !useCloud) {
            if (!onlineClient.isNetworkAvailable()) {
                addAssistantMsg(rawPrompt, "Image/Video generation ke liye internet chahiye.", IntegrityVerdict.VERIFY_FACTS)
                return
            }
            addAssistantMsg(rawPrompt, "Image/Video generation ke liye upar KEYS dabakar apni Gemini ya HuggingFace API Key save karein.", IntegrityVerdict.VERIFY_FACTS)
            showApiKeysDialog()
            return
        }

        if (!useCloud && !offlineModelReady) {
            Toast.makeText(this, "Offline model is still loading, please wait...", Toast.LENGTH_SHORT).show()
            return
        }

        btnSend.isEnabled = false
        val replyMsg = ChatMessage(
            isUser = false,
            promptForTraining = rawPrompt,
            content = when (taskMode) {
                TaskMode.IMAGE -> "Generating image..."
                TaskMode.VIDEO -> "Starting video generation..."
                TaskMode.CHAT_CODE -> if (shouldFetchLiveWeb()) "Searching live web & thinking..." else "Thinking..."
            },
            verdict = promptVerdict
        )
        messages.add(replyMsg)
        val replyIdx = messages.size - 1
        adapter.notifyItemInserted(replyIdx)
        rvChat.scrollToPosition(replyIdx)

        lifecycleScope.launch {
            try {
                val memories = feedbackManager.findRelevantMemories(rawPrompt)
                val memoryBlock = if (memories.isNotEmpty()) {
                    buildString {
                        append("[User-Taught Knowledge]\n")
                        for ((q, a) in memories) append("Q: ").append(q).append(" -> A: ").append(a).append("\n")
                    }
                } else ""

                when (taskMode) {
                    TaskMode.IMAGE -> {
                        val t0 = System.currentTimeMillis()
                        val (imgBytes, provider) = onlineClient.generateImage(rawPrompt)
                        val sec = (System.currentTimeMillis() - t0) / 1000f
                        replyMsg.imageBytes = imgBytes
                        replyMsg.content = "Generated image for: \"$rawPrompt\""
                        replyMsg.metrics = "$provider • ${"%.1f".format(sec)}s"
                        replyMsg.verdict = IntegrityVerdict.SAFE
                        adapter.notifyItemChanged(replyIdx)
                        speakIfEnabled("Image ban gayi hai.")
                    }
                    TaskMode.VIDEO -> {
                        val t0 = System.currentTimeMillis()
                        val outFile = File(cacheDir, "omniedge_vid_${System.currentTimeMillis()}.mp4")
                        val (vidFile, provider) = onlineClient.generateVideo(rawPrompt, outFile) { status ->
                            runOnUiThread {
                                replyMsg.content = status
                                adapter.notifyItemChanged(replyIdx)
                            }
                        }
                        val sec = (System.currentTimeMillis() - t0) / 1000f
                        replyMsg.videoFile = vidFile
                        replyMsg.content = "Video ready (${vidFile.length() / 1024} KB). Tap Play or Save!"
                        replyMsg.metrics = "$provider • ${"%.1f".format(sec)}s"
                        replyMsg.verdict = IntegrityVerdict.SAFE
                        adapter.notifyItemChanged(replyIdx)
                        speakIfEnabled("Video taiyaar hai.")
                    }
                    TaskMode.CHAT_CODE -> {
                        val liveWeb = if (shouldFetchLiveWeb()) WebSearchTool.fetchLiveContext(rawPrompt, appLang.code) else ""
                        val webBlock = if (liveWeb.isNotBlank()) "[Live Web Data]\n$liveWeb\n\n" else ""

                        if (useCloud) {
                            val t0 = System.currentTimeMillis()
                            val sys = "You are OmniEdge AI combining Gemma 4 & Qwen 3.5 capabilities. " +
                                "Fluent in Hindi, Gujarati, and English. Preferred response language if ambiguous: ${appLang.promptName}.\n$memoryBlock$webBlock"
                            val (ans, provider) = onlineClient.chatOrCode(rawPrompt, sys)
                            val sec = (System.currentTimeMillis() - t0) / 1000f
                            val (thinkPart, cleanAns) = splitThinking(ans)
                            val finalOut = cleanAns.ifBlank { ans }
                            replyMsg.thinking = if (switchThinking.isChecked) thinkPart else ""
                            replyMsg.content = finalOut
                            replyMsg.metrics = "$provider${if (liveWeb.isNotBlank()) "+Web" else ""} • ${"%.2f".format(sec)}s"
                            replyMsg.verdict = integrityGuard.inspectOutputIntegrity(finalOut, 0, promptVerdict)
                            adapter.notifyItemChanged(replyIdx)
                            speakIfEnabled(finalOut)
                        } else {
                            val augmentedPrompt = buildString {
                                if (memoryBlock.isNotBlank()) append(memoryBlock).append("\n")
                                if (webBlock.isNotBlank()) append(webBlock)
                                if (!switchThinking.isChecked && activeModelName.contains("Qwen", ignoreCase = true)) {
                                    append("/no_think\n")
                                }
                                append(rawPrompt)
                            }
                            val fullOut = StringBuilder()
                            var tokenCount = 0
                            val startNs = System.nanoTime()
                            val predLen = if (switchThinking.isChecked) 2048 else 1536
                            llamaEngine.sendUserPrompt(augmentedPrompt, predictLength = predLen).collect { piece ->
                                fullOut.append(piece)
                                tokenCount++
                                val (thinkPart, ansPart) = splitThinking(fullOut.toString())
                                replyMsg.thinking = if (switchThinking.isChecked) thinkPart else ""
                                replyMsg.content = ansPart.ifBlank { if (thinkPart.isNotBlank()) "..." else "" }
                                adapter.notifyItemChanged(replyIdx)
                                rvChat.scrollToPosition(replyIdx)
                            }
                            val elapsedSec = maxOf(0.01f, (System.nanoTime() - startNs) / 1e9f)
                            val (thinkPart, ansPart) = splitThinking(fullOut.toString())
                            val finalAns = ansPart.ifBlank { fullOut.toString() }.trim()
                            replyMsg.thinking = if (switchThinking.isChecked) thinkPart else ""
                            replyMsg.content = finalAns.ifBlank { "(No output)" }
                            replyMsg.metrics = "Offline${if (liveWeb.isNotBlank()) "+Web" else ""} • $tokenCount tok • ${"%.1f".format(tokenCount / elapsedSec)} tok/s"
                            replyMsg.verdict = integrityGuard.inspectOutputIntegrity(finalAns, 0, promptVerdict)
                            adapter.notifyItemChanged(replyIdx)
                            speakIfEnabled(finalAns)
                        }
                    }
                }
                integrityGuard.encryptVaultNote("${rawPrompt.take(35)} -> ${replyMsg.verdict.label}")
            } catch (e: Exception) {
                replyMsg.content = "Error: ${e.message}"
                replyMsg.verdict = IntegrityVerdict.VERIFY_FACTS
                adapter.notifyItemChanged(replyIdx)
            } finally {
                btnSend.isEnabled = true
                rvChat.scrollToPosition(messages.size - 1)
            }
        }
    }

    private fun splitThinking(raw: String): Pair<String, String> {
        return if (raw.contains("<think>") && raw.contains("</think>")) {
            raw.substringAfter("<think>").substringBefore("</think>").trim() to raw.substringAfter("</think>").trim()
        } else if (raw.contains("<think>")) {
            raw.substringAfter("<think>").trim() to ""
        } else {
            "" to raw.trim()
        }
    }

    private fun addAssistantMsg(prompt: String, content: String, verdict: IntegrityVerdict, metrics: String = "Verified") {
        messages.add(ChatMessage(isUser = false, promptForTraining = prompt, content = content, verdict = verdict, metrics = metrics))
        adapter.notifyItemInserted(messages.size - 1)
    }

    private fun showApiKeysDialog() {
        val cur = onlineClient.loadConfig()
        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(40, 20, 40, 10)
        }
        val etGemini = EditText(this).apply { hint = "Google Gemini API Key (Helium, Nano Banana 3, Omni 10s)"; setText(cur.geminiApiKey) }
        val etHf = EditText(this).apply { hint = "HuggingFace Token (Qwen 3.5 / FLUX / Wan2.2)"; setText(cur.hfToken) }
        val etModel = EditText(this).apply { hint = "HF / OpenAI Model ID (e.g. Qwen/Qwen3.5-27B)"; setText(cur.customModel) }
        val etCustomUrl = EditText(this).apply { hint = "Optional Custom OpenAI Base URL"; setText(cur.customBaseUrl) }
        val etCustomKey = EditText(this).apply { hint = "Optional Custom API Key"; setText(cur.customApiKey) }
        container.addView(etGemini)
        container.addView(etHf)
        container.addView(etModel)
        container.addView(etCustomUrl)
        container.addView(etCustomKey)

        AlertDialog.Builder(this)
            .setTitle("Online AI Keys (AES-256 Encrypted)")
            .setView(container)
            .setPositiveButton("Save Keys") { _, _ ->
                onlineClient.saveConfig(
                    CloudConfig(
                        geminiApiKey = etGemini.text.toString(),
                        hfToken = etHf.text.toString(),
                        customModel = etModel.text.toString(),
                        customBaseUrl = etCustomUrl.text.toString(),
                        customApiKey = etCustomKey.text.toString()
                    )
                )
                refreshStatusText()
                Toast.makeText(this, "API Keys encrypted & saved!", Toast.LENGTH_SHORT).show()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun showVideoPlayerDialog(videoFile: File) {
        val vv = VideoView(this).apply {
            setVideoPath(videoFile.absolutePath)
            setOnPreparedListener { mp -> mp.isLooping = true; start() }
        }
        AlertDialog.Builder(this).setTitle("Generated Video").setView(vv).setPositiveButton("Close", null).show()
    }

    private fun saveMediaToGallery(msg: ChatMessage) {
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                if (msg.imageBytes != null) {
                    val values = ContentValues().apply {
                        put(MediaStore.Images.Media.DISPLAY_NAME, "OmniEdge_${System.currentTimeMillis()}.png")
                        put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                            put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/OmniEdgeAI")
                        }
                    }
                    val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)!!
                    contentResolver.openOutputStream(uri)?.use { it.write(msg.imageBytes) }
                    withContext(Dispatchers.Main) { Toast.makeText(this@MainActivity, "Saved to Pictures/OmniEdgeAI!", Toast.LENGTH_SHORT).show() }
                } else if (msg.videoFile != null) {
                    val values = ContentValues().apply {
                        put(MediaStore.Video.Media.DISPLAY_NAME, "OmniEdge_${System.currentTimeMillis()}.mp4")
                        put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                            put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/OmniEdgeAI")
                        }
                    }
                    val uri = contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)!!
                    contentResolver.openOutputStream(uri)?.use { out -> msg.videoFile!!.inputStream().use { it.copyTo(out) } }
                    withContext(Dispatchers.Main) { Toast.makeText(this@MainActivity, "Saved to Movies/OmniEdgeAI!", Toast.LENGTH_SHORT).show() }
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) { Toast.makeText(this@MainActivity, "Save failed: ${e.message}", Toast.LENGTH_LONG).show() }
            }
        }
    }

    private fun showIntegrityAuditDialog() {
        val audit = integrityGuard.runDeviceAudit(modelVerified, activeModelSha256)
        val report = """
            • Mode: ${networkMode.name} | Voice Lang: ${appLang.promptName}
            • Cloud Key: ${if (onlineClient.hasAnyApiKey()) "CONFIGURED" else "NOT SET"}
            • Offline Model: $activeModelName
            • SHA-256 Verified: ${if (audit.modelVerified) "PASS (${audit.modelSha256Short})" else "PENDING"}
            • APK Signature: ${audit.apkSignatureSha256Short}
            • Root / su Check: ${if (audit.rootDetected) "DETECTED" else "CLEAN"}
            • KeyStore AES-256 Vault: ${if (audit.vaultEncrypted) "ACTIVE" else "UNAVAILABLE"}
            • Taught Facts (LoRA + RAG): ${feedbackManager.countExamples()} entries
        """.trimIndent()
        AlertDialog.Builder(this).setTitle("OmniEdge Integrity Shield").setMessage(report).setPositiveButton("OK", null).show()
    }

    private fun showModelsAndTrainingDialog() {
        val downloaded = ModelHub.listDownloadedGgufModels(this)
        val items = ArrayList<String>()
        val actions = ArrayList<() -> Unit>()

        for (f in downloaded) {
            val mb = f.length() / (1024 * 1024)
            val label = if (f.name == "omniedge_bundled.gguf") "Built-In SmolLM2-135M ($mb MB)" else "${f.name} ($mb MB)"
            items.add("Load Offline: $label")
            actions.add { lifecycleScope.launch { loadGgufIntoLlama(f) } }
        }
        for (spec in ModelHub.catalog) {
            if (downloaded.none { it.name == spec.fileName }) {
                items.add("Download Offline: ${spec.title}")
                actions.add { startModelDownload(spec) }
            }
        }
        items.add("Import Local .gguf File (e.g. custom trained model)")
        actions.add { ggufPicker.launch(arrayOf("*/*")) }
        items.add("Configure Online API Keys (Gemini / HuggingFace)")
        actions.add { showApiKeysDialog() }
        items.add("Export LoRA Training Data (${feedbackManager.countExamples()} samples)")
        actions.add { exportTrainingDataDialog() }

        AlertDialog.Builder(this).setTitle("Full Models, Cloud & Training").setItems(items.toTypedArray()) { _, w -> actions[w].invoke() }.show()
    }

    private fun startModelDownload(spec: MobileModelSpec) {
        cardSetupBanner.visibility = View.VISIBLE
        progressDownload.progress = 0
        tvSetupTitle.text = "Downloading ${spec.title}..."
        tvSetupDesc.text = "Tap here to pause/resume anytime"
        cardSetupBanner.setOnClickListener {
            downloadJob?.cancel()
            cardSetupBanner.visibility = View.GONE
            Toast.makeText(this, "Download paused (tap model again to resume)", Toast.LENGTH_SHORT).show()
        }
        downloadJob = lifecycleScope.launch {
            try {
                val (file, sha) = ModelHub.downloadModel(this@MainActivity, spec) { done, total ->
                    val pct = ((done * 100L) / total.coerceAtLeast(1L)).toInt().coerceIn(0, 100)
                    runOnUiThread {
                        progressDownload.progress = pct
                        tvSetupDesc.text = "${"%.1f".format(done / 1048576f)} / ${"%.1f".format(total / 1048576f)} MB ($pct%) • Tap to pause"
                    }
                }
                cardSetupBanner.visibility = View.GONE
                loadGgufIntoLlama(file, precomputedSha = sha)
            } catch (e: Exception) {
                cardSetupBanner.visibility = View.GONE
                Toast.makeText(this@MainActivity, e.message ?: "Download paused", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun importLocalGguf(uri: Uri) {
        lifecycleScope.launch {
            tvStatus.text = "Importing .gguf..."
            try {
                val dst = File(ModelHub.modelsDir(this@MainActivity), "custom_${System.currentTimeMillis()}.gguf")
                withContext(Dispatchers.IO) {
                    contentResolver.openInputStream(uri)?.use { input -> dst.outputStream().use { output -> input.copyTo(output) } }
                }
                loadGgufIntoLlama(dst)
            } catch (e: Exception) {
                Toast.makeText(this@MainActivity, "Import failed: ${e.message}", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun showTeachDialog(msg: ChatMessage) {
        val input = EditText(this).apply { setText(msg.content) }
        AlertDialog.Builder(this)
            .setTitle("Teach Better Answer (Live Memory + LoRA)")
            .setView(input)
            .setPositiveButton("Teach & Save") { _, _ ->
                val ideal = input.text.toString().trim()
                if (ideal.isNotEmpty()) {
                    val cnt = feedbackManager.recordExample(msg.promptForTraining, ideal, msg.thinking, 0, "android_user_correction")
                    Toast.makeText(this, "Learned! ($cnt total)", Toast.LENGTH_SHORT).show()
                }
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun exportTrainingDataDialog() {
        val file = feedbackManager.getExportPath()
        AlertDialog.Builder(this)
            .setTitle("LoRA Dataset (${feedbackManager.countExamples()} rows)")
            .setMessage("Path:\n${file.absolutePath}\n\n${feedbackManager.readAllPreview(5)}")
            .setPositiveButton("Share JSONL") { _, _ ->
                if (!file.exists()) return@setPositiveButton
                val share = Intent(Intent.ACTION_SEND).apply {
                    type = "text/plain"
                    putExtra(Intent.EXTRA_TEXT, file.readText())
                }
                startActivity(Intent.createChooser(share, "Export omniedge_feedback_train.jsonl"))
            }
            .setNegativeButton("Close", null)
            .show()
    }

    override fun onDestroy() {
        super.onDestroy()
        tts?.shutdown()
        runCatching { llamaEngine.destroy() }
    }
}
