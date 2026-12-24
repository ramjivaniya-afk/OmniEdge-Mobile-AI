package com.omniedge.ai.engine

import android.content.Context
import com.google.mediapipe.tasks.genai.llminference.LlmInference
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

/**
 * Optional MediaPipe GenAI Bridge allowing users to also load full-scale
 * Gemma 4 E2B/E4B or Qwen .task / .bin models on phone GPU/CPU.
 */
class MediaPipeLlmBridge(private val context: Context) {

    private var llm: LlmInference? = null
    var loadedModelPath: String? = null
        private set

    suspend fun loadExternalTaskModel(filePath: String) = withContext(Dispatchers.IO) {
        require(File(filePath).exists()) { "Model file not found: $filePath" }
        llm?.close()
        val options = LlmInference.LlmInferenceOptions.builder()
            .setModelPath(filePath)
            .setMaxTokens(1024)
            .build()
        llm = LlmInference.createFromOptions(context, options)
        loadedModelPath = filePath
    }

    suspend fun generate(prompt: String): String = withContext(Dispatchers.Default) {
        val instance = llm ?: error("External MediaPipe model not loaded")
        instance.generateResponse(prompt)
    }

    fun close() {
        llm?.close()
        llm = null
        loadedModelPath = null
    }
}
