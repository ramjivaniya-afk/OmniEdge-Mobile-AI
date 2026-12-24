package com.omniedge.ai.training

import android.content.Context
import org.json.JSONObject
import java.io.File

/**
 * Collects user-approved and user-corrected responses directly on-device
 * in the exact JSONL schema used by `training/train_omniedge.py` (LoRA/SFT).
 */
class TrainingFeedbackManager(private val context: Context) {

    private val feedbackFile: File
        get() = File(context.filesDir, "omniedge_feedback_train.jsonl")

    fun recordExample(
        userPrompt: String,
        assistantResponse: String,
        thinking: String = "",
        integrityLabel: Int = 0,
        sourceTag: String = "android_user_feedback"
    ): Int {
        val row = JSONObject().apply {
            put("source_teacher", sourceTag)
            put("integrity_label", integrityLabel)
            put("system", "You are OmniEdge AI, a helpful private on-device assistant.")
            put("user", userPrompt)
            put("thinking", thinking)
            put("assistant", assistantResponse)
        }
        feedbackFile.appendText(row.toString() + "\n", Charsets.UTF_8)
        return countExamples()
    }

    fun countExamples(): Int {
        if (!feedbackFile.exists()) return 0
        return feedbackFile.readLines(Charsets.UTF_8).count { it.isNotBlank() }
    }

    fun getExportPath(): File = feedbackFile

    fun readAllPreview(limit: Int = 10): String {
        if (!feedbackFile.exists()) return "No feedback examples recorded yet."
        val lines = feedbackFile.readLines(Charsets.UTF_8).filter { it.isNotBlank() }
        return lines.takeLast(limit).joinToString("\n")
    }
}
