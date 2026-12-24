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
        val modelsToTry = listOf("gemini-helium", "gemini-2.5-flash")
        var lastError: Exception? = null
        for (modelId in modelsToTry) {
            try {
                val endpoint = "https://generativelanguage.googleapis.com/v1beta/models/$modelId:generateContent?key=$apiKey"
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
            } catch (e: Exception) {
                lastError = e
            }
        }
        throw lastError ?: IllegalStateException("Gemini chat failed")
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
            put("max_tokens", 1536)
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
                // Gemini Interactions API (Nano Banana 3) with fallback to gemini-3.1-flash-lite-image generateContent
                try {
                    val url = "https://generativelanguage.googleapis.com/v1beta/interactions"
                    val body = JSONObject().apply {
                        put("model", "gemini-nano-banana-3")
                        put("input", JSONArray().put(JSONObject().apply {
                            put("type", "text")
                            put("text", prompt)
                        }))
                        put("response_format", JSONObject().apply {
                            put("type", "image")
                            put("aspect_ratio", "1:1")
                        })
                    }
                    val respStr = postJson(
                        url,
                        body.toString(),
                        mapOf(
                            "x-goog-api-key" to cfg.geminiApiKey,
                            "Api-Revision" to "2026-05-20"
                        )
                    )
                    val imgBytes = extractMediaFromInteraction(JSONObject(respStr), "image", cfg.geminiApiKey)
                    if (imgBytes != null) return@withContext imgBytes to "Gemini Nano Banana 3"
                } catch (_: Exception) {
                }

                val fallbackUrl = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-lite-image:generateContent?key=${cfg.geminiApiKey}"
                val fallbackBody = JSONObject().apply {
                    put("contents", JSONArray().put(JSONObject().apply {
                        put("parts", JSONArray().put(JSONObject().put("text", prompt)))
                    }))
                    put("generationConfig", JSONObject().apply {
                        put("responseModalities", JSONArray().put("TEXT").put("IMAGE"))
                    })
                }
                val respStr = postJson(fallbackUrl, fallbackBody.toString(), emptyMap())
                val obj = JSONObject(respStr)
                val parts = obj.getJSONArray("candidates").getJSONObject(0).getJSONObject("content").getJSONArray("parts")
                for (i in 0 until parts.length()) {
                    val p = parts.getJSONObject(i)
                    val inline = p.optJSONObject("inlineData")
                    if (inline != null) {
                        val b64 = inline.getString("data")
                        return@withContext Base64.decode(b64, Base64.DEFAULT) to "Gemini 3.1 Flash Lite Image"
                    }
                }
                error("No image returned by Gemini: ${respStr.take(300)}")
            }
            cfg.hfToken.isNotBlank() -> {
                val url = "https://router.huggingface.co/fal-ai/fal-ai/flux/schnell"
                val body = JSONObject().apply {
                    put("prompt", prompt)
                    put("num_inference_steps", 4)
                }.toString()
                val raw = postBytes(url, body, mapOf("Authorization" to "Bearer ${cfg.hfToken}"))
                val bytes = resolveFalOrRawMediaBytes(raw, isVideo = false)
                bytes to "HuggingFace FLUX.1-schnell (fal-ai)"
            }
            else -> error("Image generation requires Online Mode + Gemini or HuggingFace API key in KEYS.")
        }
    }

    suspend fun generateVideo(prompt: String, outFile: File, onStatus: (String) -> Unit): Pair<File, String> =
        withContext(Dispatchers.IO) {
            val cfg = loadConfig()
            if (cfg.geminiApiKey.isNotBlank()) {
                onStatus("Generating 10s video via Gemini Omni 1.2 Flash...")
                val url = "https://generativelanguage.googleapis.com/v1beta/interactions"
                val body = JSONObject().apply {
                    put("model", "gemini-omni-1.2-flash")
                    put("input", JSONArray().put(JSONObject().apply {
                        put("type", "text")
                        put("text", prompt)
                    }))
                    put("response_format", JSONObject().apply {
                        put("type", "video")
                        put("duration", "10s")
                        put("resolution", "720p")
                        put("aspect_ratio", "16:9")
                    })
                }
                val headers = mapOf(
                    "x-goog-api-key" to cfg.geminiApiKey,
                    "Api-Revision" to "2026-05-20"
                )
                var interaction = JSONObject(postJson(url, body.toString(), headers))
                var videoBytes = extractMediaFromInteraction(interaction, "video", cfg.geminiApiKey)

                val interactionId = interaction.optString("id", "")
                var attempt = 0
                while (videoBytes == null && interactionId.isNotBlank() && attempt < 45) {
                    val status = interaction.optString("status", "")
                    if (status == "failed" || status == "cancelled") {
                        error("Gemini Omni video failed: ${interaction.optJSONObject("error")?.toString() ?: status}")
                    }
                    if (status == "completed") break
                    attempt++
                    delay(4000)
                    onStatus("Rendering 10s video on Google TPU... (${attempt * 4}s)")
                    val pollUrl = "https://generativelanguage.googleapis.com/v1beta/interactions/$interactionId"
                    interaction = JSONObject(getString(pollUrl, headers))
                    videoBytes = extractMediaFromInteraction(interaction, "video", cfg.geminiApiKey)
                }

                val finalBytes = videoBytes ?: error("No video returned by Gemini Omni: ${interaction.toString().take(300)}")
                outFile.writeBytes(finalBytes)
                outFile to "Gemini Omni 1.2 Flash (10s)"
            } else if (cfg.hfToken.isNotBlank()) {
                onStatus("Generating video via HuggingFace Wan2.2-5B (fal-ai)...")
                val url = "https://router.huggingface.co/fal-ai/fal-ai/wan/v2.2-5b/text-to-video"
                val body = JSONObject().apply {
                    put("prompt", prompt)
                    put("resolution", "720p")
                    put("aspect_ratio", "16:9")
                }.toString()
                val raw = postBytes(url, body, mapOf("Authorization" to "Bearer ${cfg.hfToken}"))
                val videoBytes = resolveFalOrRawMediaBytes(raw, isVideo = true)
                outFile.writeBytes(videoBytes)
                outFile to "HuggingFace Wan2.2-5B (fal-ai)"
            } else {
                error("Video generation requires Online Mode + Gemini or HuggingFace API key in KEYS.")
            }
        }

    private fun extractMediaFromInteraction(interaction: JSONObject, mediaType: String, apiKey: String): ByteArray? {
        val steps = interaction.optJSONArray("steps") ?: return null
        for (i in steps.length() - 1 downTo 0) {
            val step = steps.optJSONObject(i) ?: continue
            val content = step.optJSONArray("content") ?: continue
            for (j in 0 until content.length()) {
                val item = content.optJSONObject(j) ?: continue
                if (item.optString("type") == mediaType) {
                    val b64 = item.optString("data", "")
                    if (b64.isNotBlank()) return Base64.decode(b64, Base64.DEFAULT)
                    val uri = item.optString("uri", "")
                    if (uri.isNotBlank()) {
                        return getBytes(uri, mapOf("x-goog-api-key" to apiKey))
                    }
                }
            }
        }
        return null
    }

    private fun resolveFalOrRawMediaBytes(raw: ByteArray, isVideo: Boolean): ByteArray {
        val trimmed = raw.take(32).toByteArray().toString(Charsets.UTF_8).trimStart()
        if (!trimmed.startsWith("{")) return raw
        val obj = JSONObject(raw.toString(Charsets.UTF_8))
        val url: String? = if (isVideo) {
            obj.optJSONObject("video")?.optString("url", "")?.takeIf { it.isNotBlank() }
                ?: obj.optString("url", "").takeIf { it.isNotBlank() }
        } else {
            val arr = obj.optJSONArray("images")
            val firstUrl = arr?.optJSONObject(0)?.optString("url", "")?.takeIf { it.isNotBlank() }
            firstUrl ?: obj.optJSONObject("image")?.optString("url", "")?.takeIf { it.isNotBlank() }
        }
        if (!url.isNullOrBlank()) {
            return if (url.startsWith("data:") && url.contains(",")) {
                Base64.decode(url.substringAfter(","), Base64.DEFAULT)
            } else {
                getBytes(url)
            }
        }
        val b64 = obj.optJSONArray("data")?.optJSONObject(0)?.optString("b64_json", "")
        if (!b64.isNullOrBlank()) return Base64.decode(b64, Base64.DEFAULT)
        error("Unexpected provider payload: ${raw.toString(Charsets.UTF_8).take(260)}")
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
            readTimeout = 180_000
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

    private fun getString(urlStr: String, headers: Map<String, String> = emptyMap()): String =
        getBytes(urlStr, headers).toString(Charsets.UTF_8)

    private fun getBytes(urlStr: String, headers: Map<String, String> = emptyMap()): ByteArray {
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            connectTimeout = 25_000
            readTimeout = 180_000
            for ((k, v) in headers) setRequestProperty(k, v)
        }
        val code = conn.responseCode
        val stream = if (code in 200..299) conn.inputStream else conn.errorStream
        val resp = stream?.readBytes() ?: ByteArray(0)
        conn.disconnect()
        if (code !in 200..299) error("HTTP $code: ${resp.toString(Charsets.UTF_8).take(260)}")
        return resp
    }
}
