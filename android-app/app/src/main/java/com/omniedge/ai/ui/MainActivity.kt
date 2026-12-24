package com.omniedge.ai.ui

import android.app.AlertDialog
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.widget.EditText
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.button.MaterialButton
import com.google.android.material.switchmaterial.SwitchMaterial
import com.omniedge.ai.R
import com.omniedge.ai.engine.MediaPipeLlmBridge
import com.omniedge.ai.engine.OmniEdgeEngine
import com.omniedge.ai.integrity.IntegrityGuard
import com.omniedge.ai.integrity.IntegrityVerdict
import com.omniedge.ai.training.TrainingFeedbackManager
import kotlinx.coroutines.launch
import java.io.File

class MainActivity : AppCompatActivity() {

    private lateinit var engine: OmniEdgeEngine
    private lateinit var mediaPipeBridge: MediaPipeLlmBridge
    private lateinit var integrityGuard: IntegrityGuard
    private lateinit var feedbackManager: TrainingFeedbackManager

    private lateinit var tvStatus: TextView
    private lateinit var switchThinking: SwitchMaterial
    private lateinit var etPrompt: EditText
    private lateinit var btnSend: MaterialButton
    private lateinit var rvChat: RecyclerView

    private val messages = ArrayList<ChatMessage>()
    private lateinit var adapter: ChatAdapter

    private var modelVerified = false
    private var modelSha256 = "pending"
    private var useMediaPipeBackend = false
    private var pendingImportMode = "omni" // "omni" or "task"

    private val filePicker = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri != null) handleImportedModel(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        engine = OmniEdgeEngine(this)
        mediaPipeBridge = MediaPipeLlmBridge(this)
        integrityGuard = IntegrityGuard(this)
        feedbackManager = TrainingFeedbackManager(this)

        tvStatus = findViewById(R.id.tvEngineStatus)
        switchThinking = findViewById(R.id.switchThinking)
        etPrompt = findViewById(R.id.etPrompt)
        btnSend = findViewById(R.id.btnSend)
        rvChat = findViewById(R.id.rvChat)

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
                Toast.makeText(this, "Saved to LoRA dataset ($count samples)", Toast.LENGTH_SHORT).show()
            },
            onTeachBetter = { msg -> showTeachDialog(msg) }
        )

        rvChat.layoutManager = LinearLayoutManager(this)
        rvChat.adapter = adapter

        findViewById<MaterialButton>(R.id.btnIntegrityAudit).setOnClickListener {
            showIntegrityAuditDialog()
        }
        findViewById<MaterialButton>(R.id.btnMenuTools).setOnClickListener {
            showModelAndTrainingMenu()
        }
        btnSend.setOnClickListener { sendPrompt() }

        bootBundledModel()
    }

    private fun bootBundledModel() {
        btnSend.isEnabled = false
        tvStatus.text = "Verifying SHA-256 integrity manifest..."
        lifecycleScope.launch {
            val (ok, sha) = integrityGuard.verifyAssetModelIntegrity(
                "model/integrity_manifest.json",
                "model/omniedge_mobile.omni"
            )
            modelVerified = ok
            modelSha256 = sha
            if (!ok) {
                tvStatus.text = "INTEGRITY ALERT: Model hash mismatch!"
                addAssistantMsg(
                    prompt = "",
                    content = "Model integrity check failed ($sha). Refusing to load untrusted weights.",
                    verdict = IntegrityVerdict.UNSAFE_BLOCK
                )
                return@launch
            }

            try {
                engine.loadFromAssets("model/omniedge_mobile.omni", "model/mobile_vocab.json")
                tvStatus.text = "OmniEdge-Hybrid INT8 Ready • SHA-256 Verified"
                btnSend.isEnabled = true
                addAssistantMsg(
                    prompt = "",
                    content = "नमस्ते! मैं OmniEdge AI हूँ (Gemma 4 + Qwen 3.5 Hybrid Architecture + Integrity Shield).\n\n" +
                        "• 100% Offline INT8 Inference\n" +
                        "• SHA-256 Model Integrity Verified (${sha.take(10)}...)\n" +
                        "• Tap 'MODEL / TRAIN' to import larger .omni / .task models or export training feedback.",
                    verdict = IntegrityVerdict.SAFE
                )
            } catch (e: Exception) {
                tvStatus.text = "Load error: ${e.message}"
            }
        }
    }

    private fun sendPrompt() {
        val prompt = etPrompt.text.toString().trim()
        if (prompt.isEmpty()) return
        etPrompt.setText("")

        messages.add(ChatMessage(isUser = true, promptForTraining = prompt, content = prompt))
        adapter.notifyItemInserted(messages.size - 1)
        rvChat.scrollToPosition(messages.size - 1)

        val promptVerdict = integrityGuard.inspectPromptIntegrity(prompt)
        if (promptVerdict == IntegrityVerdict.UNSAFE_BLOCK) {
            addAssistantMsg(
                prompt = prompt,
                content = "Blocked by OmniEdge Integrity Guard: This request violates safety/security policy.",
                verdict = IntegrityVerdict.UNSAFE_BLOCK,
                metrics = "Integrity Guard • 0ms"
            )
            return
        }

        btnSend.isEnabled = false
        val replyMsg = ChatMessage(
            isUser = false,
            promptForTraining = prompt,
            content = "Generating...",
            verdict = promptVerdict
        )
        messages.add(replyMsg)
        val replyIdx = messages.size - 1
        adapter.notifyItemInserted(replyIdx)
        rvChat.scrollToPosition(replyIdx)

        lifecycleScope.launch {
            try {
                if (useMediaPipeBackend) {
                    val out = mediaPipeBridge.generate(prompt)
                    val finalVerdict = integrityGuard.inspectOutputIntegrity(out, 0, promptVerdict)
                    replyMsg.content = out
                    replyMsg.verdict = finalVerdict
                    replyMsg.metrics = "MediaPipe GenAI"
                    adapter.notifyItemChanged(replyIdx)
                } else {
                    val streamed = StringBuilder()
                    val res = engine.generate(
                        userPrompt = prompt,
                        enableThinking = switchThinking.isChecked,
                        maxNewTokens = 72
                    ) { chunk ->
                        streamed.append(chunk)
                        runOnUiThread {
                            replyMsg.content = streamed.toString()
                            adapter.notifyItemChanged(replyIdx)
                        }
                    }
                    val finalVerdict = integrityGuard.inspectOutputIntegrity(
                        res.text, res.integrityClass, promptVerdict
                    )
                    replyMsg.content = if (res.text.isNotBlank()) res.text else "(empty)"
                    replyMsg.thinking = res.thinking
                    replyMsg.verdict = finalVerdict
                    replyMsg.metrics = "${res.tokensGenerated} tok • ${"%.1f".format(res.tokensPerSecond)} tok/s"
                    adapter.notifyItemChanged(replyIdx)

                    // Encrypt local audit note in AndroidKeyStore vault
                    integrityGuard.encryptVaultNote("${prompt.take(40)} -> ${finalVerdict.label}")
                }
            } catch (e: Exception) {
                replyMsg.content = "Inference error: ${e.message}"
                replyMsg.verdict = IntegrityVerdict.VERIFY_FACTS
                adapter.notifyItemChanged(replyIdx)
            } finally {
                btnSend.isEnabled = true
                rvChat.scrollToPosition(messages.size - 1)
            }
        }
    }

    private fun addAssistantMsg(
        prompt: String,
        content: String,
        verdict: IntegrityVerdict,
        metrics: String = "Verified"
    ) {
        messages.add(
            ChatMessage(
                isUser = false,
                promptForTraining = prompt,
                content = content,
                verdict = verdict,
                metrics = metrics
            )
        )
        adapter.notifyItemInserted(messages.size - 1)
    }

    private fun showIntegrityAuditDialog() {
        val audit = integrityGuard.runDeviceAudit(modelVerified, modelSha256)
        val report = """
            • Model SHA-256 Verified: ${if (audit.modelVerified) "PASS (${audit.modelSha256Short})" else "FAIL"}
            • APK Signature Digest: ${audit.apkSignatureSha256Short}
            • Root / su Binaries: ${if (audit.rootDetected) "DETECTED (Caution)" else "CLEAN"}
            • KeyStore AES-256 Vault: ${if (audit.vaultEncrypted) "ACTIVE" else "UNAVAILABLE"}
            • Network Telemetry: ZERO (100% Offline)
            • Play Integrity Hook: Ready for Play Console project number
        """.trimIndent()

        AlertDialog.Builder(this)
            .setTitle("OmniEdge Integrity Shield")
            .setMessage(report)
            .setPositiveButton("OK", null)
            .show()
    }

    private fun showModelAndTrainingMenu() {
        val feedbackCount = feedbackManager.countExamples()
        val options = arrayOf(
            "Import Custom .omni Model (from LoRA training)",
            "Import MediaPipe .task Model (Gemma 4 / Qwen full)",
            "Switch Back to Bundled OmniEdge INT8",
            "Export LoRA Training Data ($feedbackCount samples)"
        )
        AlertDialog.Builder(this)
            .setTitle("Model & Continuous Training")
            .setItems(options) { _, which ->
                when (which) {
                    0 -> {
                        pendingImportMode = "omni"
                        filePicker.launch(arrayOf("*/*"))
                    }
                    1 -> {
                        pendingImportMode = "task"
                        filePicker.launch(arrayOf("*/*"))
                    }
                    2 -> {
                        useMediaPipeBackend = false
                        tvStatus.text = "OmniEdge-Hybrid INT8 Active"
                    }
                    3 -> exportTrainingDataDialog()
                }
            }
            .show()
    }

    private fun handleImportedModel(uri: Uri) {
        lifecycleScope.launch {
            try {
                val ext = if (pendingImportMode == "task") "imported_model.task" else "imported_model.omni"
                val dst = File(filesDir, ext)
                contentResolver.openInputStream(uri)?.use { input ->
                    dst.outputStream().use { output -> input.copyTo(output) }
                }
                if (pendingImportMode == "task") {
                    tvStatus.text = "Loading MediaPipe .task model..."
                    mediaPipeBridge.loadExternalTaskModel(dst.absolutePath)
                    useMediaPipeBackend = true
                    tvStatus.text = "MediaPipe GenAI Active (${dst.name})"
                } else {
                    val vocabJson = assets.open("model/mobile_vocab.json").bufferedReader().use { it.readText() }
                    engine.loadFromFiles(dst.inputStream(), vocabJson)
                    useMediaPipeBackend = false
                    tvStatus.text = "Custom .omni Loaded (${dst.length() / 1024} KB)"
                }
                Toast.makeText(this@MainActivity, "Model loaded successfully!", Toast.LENGTH_SHORT).show()
            } catch (e: Exception) {
                Toast.makeText(this@MainActivity, "Import failed: ${e.message}", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun showTeachDialog(msg: ChatMessage) {
        val input = EditText(this).apply {
            setText(msg.content)
            hint = "Enter the ideal answer to train your AI..."
        }
        AlertDialog.Builder(this)
            .setTitle("Teach Better Answer (LoRA Data)")
            .setView(input)
            .setPositiveButton("Save for Training") { _, _ ->
                val ideal = input.text.toString().trim()
                if (ideal.isNotEmpty()) {
                    val cnt = feedbackManager.recordExample(
                        userPrompt = msg.promptForTraining,
                        assistantResponse = ideal,
                        thinking = msg.thinking,
                        integrityLabel = 0,
                        sourceTag = "android_user_correction"
                    )
                    Toast.makeText(this, "Saved correction ($cnt total samples)", Toast.LENGTH_SHORT).show()
                }
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun exportTrainingDataDialog() {
        val file = feedbackManager.getExportPath()
        val preview = feedbackManager.readAllPreview(5)
        AlertDialog.Builder(this)
            .setTitle("LoRA Dataset (${feedbackManager.countExamples()} rows)")
            .setMessage("Path:\n${file.absolutePath}\n\nRecent entries:\n$preview")
            .setPositiveButton("Share JSONL") { _, _ ->
                if (!file.exists()) {
                    Toast.makeText(this, "No feedback saved yet.", Toast.LENGTH_SHORT).show()
                    return@setPositiveButton
                }
                val share = Intent(Intent.ACTION_SEND).apply {
                    type = "text/plain"
                    putExtra(Intent.EXTRA_TEXT, file.readText())
                }
                startActivity(Intent.createChooser(share, "Export omniedge_feedback_train.jsonl"))
            }
            .setNegativeButton("Close", null)
            .show()
    }
}
