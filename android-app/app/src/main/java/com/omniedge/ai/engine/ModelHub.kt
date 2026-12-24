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
            title = "Qwen 3.5 0.8B (Recommended • Fast)",
            subtitle = "533 MB • Best for 4GB+ RAM phones • Hindi, Hinglish, English & Coding",
            fileName = "Qwen3.5-0.8B-Q4_K_M.gguf",
            sizeMb = 533,
            url = "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf"
        ),
        MobileModelSpec(
            id = "qwen35_2b",
            title = "Qwen 3.5 2B (Smart • Balanced)",
            subtitle = "1.28 GB • Best for 6GB+ RAM phones • Deep reasoning & 201 languages",
            fileName = "Qwen3.5-2B-Q4_K_M.gguf",
            sizeMb = 1281,
            url = "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf"
        ),
        MobileModelSpec(
            id = "gemma4_e2b",
            title = "Google Gemma 4 E2B (Q4_K_M)",
            subtitle = "3.11 GB • For 6-8GB+ RAM • Per-Layer Embeddings & KV Sharing",
            fileName = "gemma-4-E2B-it-Q4_K_M.gguf",
            sizeMb = 3107,
            url = "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf"
        ),
        MobileModelSpec(
            id = "gemma4_e4b",
            title = "Google Gemma 4 E4B (Flagship)",
            subtitle = "4.98 GB • For 8-12GB+ RAM flagship phones",
            fileName = "gemma-4-E4B-it-Q4_K_M.gguf",
            sizeMb = 4977,
            url = "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf"
        )
    )

    fun modelsDir(context: Context): File {
        return File(context.filesDir, "gguf_models").apply { mkdirs() }
    }

    fun listDownloadedGgufModels(context: Context): List<File> {
        return modelsDir(context)
            .listFiles { f -> f.isFile && f.name.endsWith(".gguf", ignoreCase = true) && f.length() > 10_000_000L }
            ?.sortedByDescending { it.lastModified() }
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

        var currentUrl = spec.url
        var conn: HttpURLConnection
        var redirects = 0
        while (true) {
            conn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = 20_000
                readTimeout = 30_000
                setRequestProperty("User-Agent", "OmniEdgeAI-Android/2.0")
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
            if (code !in 200..299) {
                conn.disconnect()
                error("HTTP $code downloading ${spec.fileName}")
            }
            break
        }

        val totalBytes = conn.contentLengthLong.takeIf { it > 0 } ?: (spec.sizeMb.toLong() * 1024L * 1024L)
        val md = MessageDigest.getInstance("SHA-256")
        var downloaded = 0L

        conn.inputStream.use { input ->
            FileOutputStream(tmpFile).use { output ->
                val buf = ByteArray(128 * 1024)
                var lastReport = 0L
                while (isActive) {
                    val read = input.read(buf)
                    if (read <= 0) break
                    output.write(buf, 0, read)
                    md.update(buf, 0, read)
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
            tmpFile.delete()
            error("Download cancelled")
        }
        if (finalFile.exists()) finalFile.delete()
        if (!tmpFile.renameTo(finalFile)) {
            tmpFile.copyTo(finalFile, overwrite = true)
            tmpFile.delete()
        }
        val sha = md.digest().joinToString("") { "%02x".format(it) }
        finalFile to sha
    }
}
