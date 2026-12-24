package com.omniedge.ai.training

import android.content.Context
import org.json.JSONObject
import java.io.File

/**
 * Dual-purpose On-Device Continuous Learning Manager:
 * 1. Saves user-approved & corrected pairs into `omniedge_feedback_train.jsonl` for LoRA fine-tuning.
 * 2. Acts as an immediate On-Device Memory / RAG Store so when the user clicks "Teach AI",
 *    the active GGUF model immediately recalls and uses that knowledge on future prompts!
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

    /**
     * Retrieves top matching user-taught facts/corrections using lightweight token overlap
     * so the model immediately improves on-device without waiting for GPU retraining.
     */
    fun findRelevantMemories(query: String, maxItems: Int = 3): List<Pair<String, String>> {
        if (!feedbackFile.exists()) return emptyList()
        val queryTokens = tokenizeWords(query)
        if (queryTokens.isEmpty()) return emptyList()

        val scored = ArrayList<Triple<Double, String, String>>()
        for (line in feedbackFile.readLines(Charsets.UTF_8)) {
            if (line.isBlank()) continue
            try {
                val obj = JSONObject(line)
                val u = obj.optString("user", "")
                val a = obj.optString("assistant", "")
                if (u.isBlank() || a.isBlank()) continue
                val uTokens = tokenizeWords(u)
                val overlap = queryTokens.intersect(uTokens).size.toDouble()
                if (overlap > 0.0) {
                    val score = overlap / (queryTokens.size + 1.0)
                    scored.add(Triple(score, u, a))
                }
            } catch (_: Exception) {
            }
        }
        return scored.sortedByDescending { it.first }
            .distinctBy { it.second }
            .take(maxItems)
            .map { it.second to it.third }
    }

    private fun tokenizeWords(text: String): Set<String> {
        return text.lowercase()
            .split(Regex("""[\s,?.!।]+"""))
            .filter { it.length >= 2 }
            .toSet()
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
