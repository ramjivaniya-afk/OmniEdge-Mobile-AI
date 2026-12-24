package com.omniedge.ai.engine

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

data class MobileModelSpec(
    val id: String,
    val title: String,
    val subtitle: String,
    val fileName: String,
    val sizeMb: Int,
    val url: String
)

object ModelHub {

    val catalog = listOf(
        MobileModelSpec(
            id = "qwen35_0.8b",
            title = "Qwen 3.5 0.8B (Fast • 4GB RAM)",
            subtitle = "533 MB • Fast Hindi, Gujarati, English & Coding",
            fileName = "Qwen3.5-0.8B-Q4_K_M.gguf",
            sizeMb = 533,
            url = "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf"
        ),
        MobileModelSpec(
            id = "qwen35_2b",
            title = "Qwen 3.5 2B (Balanced • 6GB RAM)",
            subtitle = "1.28 GB • Strong Coding, Math & 201 Languages",
            fileName = "Qwen3.5-2B-Q4_K_M.gguf",
            sizeMb = 1281,
            url = "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf"
        ),
        MobileModelSpec(
            id = "qwen35_4b",
            title = "Qwen 3.5 4B (Top Intelligence • 8GB RAM)",
            subtitle = "2.74 GB • High-score Reasoning, Coding, Hindi & Gujarati",
            fileName = "Qwen3.5-4B-Q4_K_M.gguf",
            sizeMb = 2741,
            url = "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf"
        ),
        MobileModelSpec(
            id = "gemma4_e2b",
            title = "Google Gemma 4 E2B (6-8GB RAM)",
            subtitle = "3.11 GB • Google Mobile Architecture (PLE + KV Sharing)",
            fileName = "gemma-4-E2B-it-Q4_K_M.gguf",
            sizeMb = 3107,
            url = "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf"
        ),
        MobileModelSpec(
            id = "gemma4_e4b",
            title = "Google Gemma 4 E4B (Flagship • 8-12GB RAM)",
            subtitle = "4.98 GB • Google Flagship Mobile Open Model",
            fileName = "gemma-4-E4B-it-Q4_K_M.gguf",
            sizeMb = 4977,
            url = "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf"
        ),
        MobileModelSpec(
            id = "qwen35_9b",
            title = "Qwen 3.5 9B (Ultra • 12GB+ RAM)",
            subtitle = "5.68 GB • Near-Desktop Flagship Reasoning & Coding",
            fileName = "Qwen3.5-9B-Q4_K_M.gguf",
            sizeMb = 5681,
            url = "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q4_K_M.gguf"
        )
    )

    fun modelsDir(context: Context): File {
        return File(context.filesDir, "gguf_models").apply { mkdirs() }
    }

    fun listDownloadedGgufModels(context: Context): List<File> {
        return modelsDir(context)
            .listFiles { f -> f.isFile && f.name.endsWith(".gguf", ignoreCase = true) && f.length() > 10_000_000L }
            ?.sortedByDescending { it.length() }
            ?: emptyList()
    }

    suspend fun downloadModel(
        context: Context,
        spec: MobileModelSpec,
        onProgress: (downloadedBytes: Long, totalBytes: Long) -> Unit
    ): Pair<File, String> = withContext(Dispatchers.IO) {
        val dir = modelsDir(context)
        val tmpFile = File(dir, "${spec.fileName}.part")
        val finalFile = File(dir, spec.fileName)

        var existingBytes = if (tmpFile.exists()) tmpFile.length() else 0L
        var currentUrl = spec.url
        var conn: HttpURLConnection
        var redirects = 0
        while (true) {
            conn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = 20_000
                readTimeout = 45_000
                setRequestProperty("User-Agent", "OmniEdgeAI-Android/5.1")
                if (existingBytes > 0L) {
                    setRequestProperty("Range", "bytes=$existingBytes-")
                }
            }
            val code = conn.responseCode
            if (code in 300..399) {
                val loc = conn.getHeaderField("Location") ?: error("Redirect missing Location")
                currentUrl = URL(URL(currentUrl), loc).toString()
                conn.disconnect()
                redirects++
                if (redirects > 8) error("Too many redirects")
                continue
            }
            if (code == 416) {
                // Range not satisfiable -> restart cleanly
                conn.disconnect()
                tmpFile.delete()
                existingBytes = 0L
                continue
            }
            if (code !in 200..299 && code != 206) {
                conn.disconnect()
                error("HTTP $code downloading ${spec.fileName}")
            }
            break
        }

        val isResume = conn.responseCode == 206 && existingBytes > 0L
        val contentLen = conn.contentLengthLong
        val totalBytes = if (contentLen > 0) {
            if (isResume) existingBytes + contentLen else contentLen
        } else {
            spec.sizeMb.toLong() * 1024L * 1024L
        }

        var downloaded = if (isResume) existingBytes else 0L
        conn.inputStream.use { input ->
            FileOutputStream(tmpFile, isResume).use { output ->
                val buf = ByteArray(256 * 1024)
                var lastReport = 0L
                while (isActive) {
                    val read = input.read(buf)
                    if (read <= 0) break
                    output.write(buf, 0, read)
                    downloaded += read
                    val now = System.currentTimeMillis()
                    if (now - lastReport > 250L) {
                        onProgress(downloaded, totalBytes)
                        lastReport = now
                    }
                }
            }
        }
        conn.disconnect()
        onProgress(downloaded, totalBytes)

        if (!isActive) {
            // Keep .part file so user can resume later!
            error("Download paused (you can resume later)")
        }
        if (finalFile.exists()) finalFile.delete()
        if (!tmpFile.renameTo(finalFile)) {
            tmpFile.copyTo(finalFile, overwrite = true)
            tmpFile.delete()
        }

        // Compute SHA-256 of completed file
        val md = MessageDigest.getInstance("SHA-256")
        finalFile.inputStream().use { s ->
            val buf = ByteArray(256 * 1024)
            while (true) {
                val r = s.read(buf)
                if (r <= 0) break
                md.update(buf, 0, r)
            }
        }
        val sha = md.digest().joinToString("") { "%02x".format(it) }
        finalFile to sha
    }
}
