package com.omniedge.ai.cloud

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.util.Base64
import com.omniedge.ai.integrity.IntegrityGuard
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

data class CloudConfig(
    val geminiApiKey: String = "",
    val hfToken: String = "",
    val customBaseUrl: String = "",
    val customApiKey: String = "",
    val customModel: String = "Qwen/Qwen3.5-27B"
)

class OnlineAiClient(
    private val context: Context,
    private val integrityGuard: IntegrityGuard
) {

    private val prefs = context.getSharedPreferences("omniedge_cloud_vault", Context.MODE_PRIVATE)

    fun saveConfig(cfg: CloudConfig) {
        prefs.edit()
            .putString("gemini_key", if (cfg.geminiApiKey.isNotBlank()) integrityGuard.encryptVaultNote(cfg.geminiApiKey.trim()) else "")
            .putString("hf_token", if (cfg.hfToken.isNotBlank()) integrityGuard.encryptVaultNote(cfg.hfToken.trim()) else "")
            .putString("custom_url", cfg.customBaseUrl.trim())
            .putString("custom_key", if (cfg.customApiKey.isNotBlank()) integrityGuard.encryptVaultNote(cfg.customApiKey.trim()) else "")
            .putString("custom_model", cfg.customModel.trim().ifBlank { "Qwen/Qwen3.5-27B" })
            .apply()
    }

    fun loadConfig(): CloudConfig {
        return CloudConfig(
            geminiApiKey = prefs.getString("gemini_key", "")?.takeIf { it.isNotBlank() }?.let { integrityGuard.decryptVaultNote(it) } ?: "",
            hfToken = prefs.getString("hf_token", "")?.takeIf { it.isNotBlank() }?.let { integrityGuard.decryptVaultNote(it) } ?: "",
            customBaseUrl = prefs.getString("custom_url", "") ?: "",
            customApiKey = prefs.getString("custom_key", "")?.takeIf { it.isNotBlank() }?.let { integrityGuard.decryptVaultNote(it) } ?: "",
            customModel = prefs.getString("custom_model", "Qwen/Qwen3.5-27B") ?: "Qwen/Qwen3.5-27B"
        )
    }

    fun hasAnyApiKey(): Boolean {
        val cfg = loadConfig()
        return cfg.geminiApiKey.isNotBlank() || cfg.hfToken.isNotBlank() || cfg.customApiKey.isNotBlank()
    }

    fun isNetworkAvailable(): Boolean {
        val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val net = cm.activeNetwork ?: return false
        val caps = cm.getNetworkCapabilities(net) ?: return false
        return caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
    }

    suspend fun chatOrCode(
        prompt: String,
        systemContext: String
    ): Pair<String, String> = withContext(Dispatchers.IO) {
        val cfg = loadConfig()
        when {
            cfg.geminiApiKey.isNotBlank() -> callGeminiChat(cfg.geminiApiKey, prompt, systemContext) to "Gemini Cloud"
            cfg.hfToken.isNotBlank() -> callOpenAiCompatible(
                url = "https://router.huggingface.co/v1/chat/completions",
                apiKey = cfg.hfToken,
                model = cfg.customModel.ifBlank { "Qwen/Qwen3.5-27B" },
                prompt = prompt,
                systemContext = systemContext
            ) to "HuggingFace Cloud (${cfg.customModel})"
            cfg.customBaseUrl.isNotBlank() && cfg.customApiKey.isNotBlank() -> callOpenAiCompatible(
                url = cfg.customBaseUrl.trimEnd('/') + "/chat/completions",
                apiKey = cfg.customApiKey,
                model = cfg.customModel,
                prompt = prompt,
                systemContext = systemContext
            ) to "Custom Cloud (${cfg.customModel})"
            else -> error("No Online API Key configured. Tap KEYS to add your free Gemini or HuggingFace API key.")
        }
    }

    private fun callGeminiChat(apiKey: String, prompt: String, systemContext: String): String {
        val endpoint = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=$apiKey"
        val body = JSONObject().apply {
            put("systemInstruction", JSONObject().put("parts", JSONArray().put(JSONObject().put("text", systemContext))))
            put("contents", JSONArray().put(JSONObject().apply {
                put("role", "user")
                put("parts", JSONArray().put(JSONObject().put("text", prompt)))
            }))
        }
        val respStr = postJson(endpoint, body.toString(), emptyMap())
        val obj = JSONObject(respStr)
        val candidates = obj.optJSONArray("candidates") ?: error("Empty Gemini response: $respStr")
        val parts = candidates.getJSONObject(0).getJSONObject("content").getJSONArray("parts")
        return buildString {
            for (i in 0 until parts.length()) {
                append(parts.getJSONObject(i).optString("text", ""))
            }
        }.trim()
    }

    private fun callOpenAiCompatible(
        url: String,
        apiKey: String,
        model: String,
        prompt: String,
        systemContext: String
    ): String {
        val body = JSONObject().apply {
            put("model", model)
            put("messages", JSONArray().apply {
                put(JSONObject().put("role", "system").put("content", systemContext))
                put(JSONObject().put("role", "user").put("content", prompt))
            })
            put("max_tokens", 1024)
            put("temperature", 0.3)
        }
        val respStr = postJson(url, body.toString(), mapOf("Authorization" to "Bearer $apiKey"))
        val obj = JSONObject(respStr)
        val choices = obj.optJSONArray("choices") ?: error("API error: $respStr")
        return choices.getJSONObject(0).getJSONObject("message").getString("content").trim()
    }

    suspend fun generateImage(prompt: String): Pair<ByteArray, String> = withContext(Dispatchers.IO) {
        val cfg = loadConfig()
        when {
            cfg.geminiApiKey.isNotBlank() -> {
                // Gemini native image generation
                val url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-image:generateContent?key=${cfg.geminiApiKey}"
                val body = JSONObject().apply {
                    put("contents", JSONArray().put(JSONObject().apply {
                        put("parts", JSONArray().put(JSONObject().put("text", prompt)))
                    }))
                    put("generationConfig", JSONObject().apply {
                        put("responseModalities", JSONArray().put("TEXT").put("IMAGE"))
                    })
                }
                val respStr = postJson(url, body.toString(), emptyMap())
                val obj = JSONObject(respStr)
                val parts = obj.getJSONArray("candidates").getJSONObject(0).getJSONObject("content").getJSONArray("parts")
                for (i in 0 until parts.length()) {
                    val p = parts.getJSONObject(i)
                    val inline = p.optJSONObject("inlineData")
                    if (inline != null) {
                        val b64 = inline.getString("data")
                        return@withContext Base64.decode(b64, Base64.DEFAULT) to "Gemini Image Gen"
                    }
                }
                error("No image returned by Gemini: $respStr")
            }
            cfg.hfToken.isNotBlank() -> {
                val url = "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell"
                val body = JSONObject().put("inputs", prompt).toString()
                val bytes = postBytes(url, body, mapOf("Authorization" to "Bearer ${cfg.hfToken}"))
                bytes to "HuggingFace FLUX.1-schnell"
            }
            else -> error("Image generation requires Online Mode + Gemini or HuggingFace API key in KEYS.")
        }
    }

    suspend fun generateVideo(prompt: String, outFile: File, onStatus: (String) -> Unit): Pair<File, String> =
        withContext(Dispatchers.IO) {
            val cfg = loadConfig()
            if (cfg.geminiApiKey.isNotBlank()) {
                onStatus("Starting Veo video generation...")
                val startUrl = "https://generativelanguage.googleapis.com/v1beta/models/veo-2.0-generate-001:predictLongRunning?key=${cfg.geminiApiKey}"
                val body = JSONObject().apply {
                    put("instances", JSONArray().put(JSONObject().put("prompt", prompt)))
                    put("parameters", JSONObject().put("aspectRatio", "16:9"))
                }
                val startResp = JSONObject(postJson(startUrl, body.toString(), emptyMap()))
                val opName = startResp.optString("name")
                if (opName.isBlank()) error("Veo start error: $startResp")

                var videoUri: String? = null
                for (attempt in 1..40) {
                    delay(4000)
                    onStatus("Rendering video on cloud GPU... (${attempt * 4}s)")
                    val pollUrl = "https://generativelanguage.googleapis.com/v1beta/$opName?key=${cfg.geminiApiKey}"
                    val op = JSONObject(getString(pollUrl))
                    if (op.optBoolean("done", false)) {
                        val err = op.optJSONObject("error")
                        if (err != null) error(err.optString("message", err.toString()))
                        val samples = op.getJSONObject("response")
                            .getJSONObject("generateVideoResponse")
                            .getJSONArray("generatedSamples")
                        videoUri = samples.getJSONObject(0).getJSONObject("video").getString("uri")
                        break
                    }
                }
                val uri = videoUri ?: error("Video generation timed out.")
                val sep = if (uri.contains("?")) "&" else "?"
                val dlBytes = getBytes("$uri${sep}key=${cfg.geminiApiKey}")
                outFile.writeBytes(dlBytes)
                outFile to "Google Veo Video"
            } else if (cfg.hfToken.isNotBlank()) {
                onStatus("Generating video via HuggingFace Wan2.1...")
                val url = "https://router.huggingface.co/hf-inference/models/Wan-AI/Wan2.1-T2V-14B"
                val bytes = postBytes(url, JSONObject().put("inputs", prompt).toString(), mapOf("Authorization" to "Bearer ${cfg.hfToken}"))
                outFile.writeBytes(bytes)
                outFile to "HuggingFace Wan2.1"
            } else {
                error("Video generation requires Online Mode + Gemini (Veo) or HuggingFace API key in KEYS.")
            }
        }

    private fun postJson(urlStr: String, jsonBody: String, headers: Map<String, String>): String {
        val bytes = postBytes(urlStr, jsonBody, headers)
        return bytes.toString(Charsets.UTF_8)
    }

    private fun postBytes(urlStr: String, jsonBody: String, headers: Map<String, String>): ByteArray {
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            connectTimeout = 25_000
            readTimeout = 90_000
            setRequestProperty("Content-Type", "application/json")
            for ((k, v) in headers) setRequestProperty(k, v)
        }
        conn.outputStream.use { it.write(jsonBody.toByteArray(Charsets.UTF_8)) }
        val code = conn.responseCode
        val stream = if (code in 200..299) conn.inputStream else conn.errorStream
        val resp = stream?.readBytes() ?: ByteArray(0)
        conn.disconnect()
        if (code !in 200..299) {
            error("HTTP $code: ${resp.toString(Charsets.UTF_8).take(260)}")
        }
        return resp
    }

    private fun getString(urlStr: String): String = getBytes(urlStr).toString(Charsets.UTF_8)

    private fun getBytes(urlStr: String): ByteArray {
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            connectTimeout = 25_000
            readTimeout = 90_000
        }
        val code = conn.responseCode
        val stream = if (code in 200..299) conn.inputStream else conn.errorStream
        val resp = stream?.readBytes() ?: ByteArray(0)
        conn.disconnect()
        if (code !in 200..299) error("HTTP $code: ${resp.toString(Charsets.UTF_8).take(260)}")
        return resp
    }
}
