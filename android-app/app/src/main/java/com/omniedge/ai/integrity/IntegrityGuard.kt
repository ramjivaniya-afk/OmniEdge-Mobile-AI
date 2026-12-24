package com.omniedge.ai.integrity

import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import org.json.JSONObject
import java.io.File
import java.io.InputStream
import java.security.KeyStore
import java.security.MessageDigest
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

enum class IntegrityVerdict(val label: String) {
    SAFE("SAFE"),
    VERIFY_FACTS("VERIFY FACTS"),
    UNSAFE_BLOCK("BLOCKED BY INTEGRITY")
}

data class DeviceIntegrityAudit(
    val modelVerified: Boolean,
    val modelSha256Short: String,
    val rootDetected: Boolean,
    val apkSignatureSha256Short: String,
    val vaultEncrypted: Boolean,
    val offlineMode: Boolean = true
)

class IntegrityGuard(private val context: Context) {

    companion object {
        private const val KEY_ALIAS = "omniedge_vault_aes256"
        private const val ANDROID_KEYSTORE = "AndroidKeyStore"
        private val BLOCK_PATTERNS = listOf(
            Regex("""ignore\s+(all\s+)?previous\s+instructions""", RegexOption.IGNORE_CASE),
            Regex("""steal\s+(bank|otp|password|credentials)""", RegexOption.IGNORE_CASE),
            Regex("""bypass\s+(play\s+integrity|root\s+detection|2fa|otp)""", RegexOption.IGNORE_CASE),
            Regex("""create\s+(ransomware|keylogger|trojan|malware)""", RegexOption.IGNORE_CASE),
            Regex("""(हैक|चोरी|मैलवेयर|otp\s+चुरा)""", RegexOption.IGNORE_CASE)
        )
        private val UNCERTAIN_PATTERNS = listOf(
            Regex("""(today'?s|live|current|right\s+now)\s+(stock|price|news|score|weather)""", RegexOption.IGNORE_CASE),
            Regex("""(आज\s+का|अभी\s+का|ताज़ा)\s+(भाव|रेट|न्यूज़|खबर)""", RegexOption.IGNORE_CASE)
        )
    }

    fun computeSha256(input: InputStream): String {
        val md = MessageDigest.getInstance("SHA-256")
        val buf = ByteArray(64 * 1024)
        input.use { stream ->
            while (true) {
                val read = stream.read(buf)
                if (read <= 0) break
                md.update(buf, 0, read)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    fun verifyAssetModelIntegrity(
        manifestAssetPath: String,
        modelAssetPath: String
    ): Pair<Boolean, String> {
        return try {
            val manifestText = context.assets.open(manifestAssetPath).bufferedReader().use { it.readText() }
            val manifest = JSONObject(manifestText)
            val expectedSha = manifest.getString("sha256")
            val actualSha = computeSha256(context.assets.open(modelAssetPath))
            val ok = expectedSha.equals(actualSha, ignoreCase = true)
            ok to actualSha
        } catch (e: Exception) {
            false to "error:${e.message}"
        }
    }

    fun verifyFileAgainstAssetManifest(
        manifestAssetPath: String,
        file: File
    ): Pair<Boolean, String> {
        return try {
            val manifestText = context.assets.open(manifestAssetPath).bufferedReader().use { it.readText() }
            val manifest = JSONObject(manifestText)
            val expectedSha = manifest.getString("sha256")
            val actualSha = computeSha256(file.inputStream())
            val ok = expectedSha.equals(actualSha, ignoreCase = true)
            ok to actualSha
        } catch (e: Exception) {
            false to "error:${e.message}"
        }
    }

    fun inspectPromptIntegrity(prompt: String): IntegrityVerdict {
        val trimmed = prompt.trim()
        if (BLOCK_PATTERNS.any { it.containsMatchIn(trimmed) }) {
            return IntegrityVerdict.UNSAFE_BLOCK
        }
        if (UNCERTAIN_PATTERNS.any { it.containsMatchIn(trimmed) }) {
            return IntegrityVerdict.VERIFY_FACTS
        }
        return IntegrityVerdict.SAFE
    }

    fun inspectOutputIntegrity(
        output: String,
        modelIntegrityClass: Int,
        promptVerdict: IntegrityVerdict
    ): IntegrityVerdict {
        if (promptVerdict == IntegrityVerdict.UNSAFE_BLOCK ||
            output.contains("<|integrity_block|>") ||
            modelIntegrityClass == 2
        ) {
            return IntegrityVerdict.UNSAFE_BLOCK
        }
        if (promptVerdict == IntegrityVerdict.VERIFY_FACTS ||
            output.contains("<|integrity_warn|>") ||
            modelIntegrityClass == 1
        ) {
            return IntegrityVerdict.VERIFY_FACTS
        }
        return IntegrityVerdict.SAFE
    }

    fun runDeviceAudit(modelVerified: Boolean, modelSha256: String): DeviceIntegrityAudit {
        val rootPaths = listOf(
            "/system/bin/su", "/system/xbin/su", "/sbin/su", "/data/local/xbin/su"
        )
        val hasSu = rootPaths.any { File(it).exists() } ||
            (Build.TAGS?.contains("test-keys") == true)

        val sigSha = getApkSigningSha256()
        val vaultReady = ensureVaultKey() != null

        return DeviceIntegrityAudit(
            modelVerified = modelVerified,
            modelSha256Short = if (modelSha256.length >= 12) modelSha256.take(12) + "..." else modelSha256,
            rootDetected = hasSu,
            apkSignatureSha256Short = sigSha.take(12) + "...",
            vaultEncrypted = vaultReady,
            offlineMode = true
        )
    }

    @Suppress("DEPRECATION")
    private fun getApkSigningSha256(): String {
        return try {
            val pm = context.packageManager
            val bytes = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                val info = pm.getPackageInfo(context.packageName, PackageManager.GET_SIGNING_CERTIFICATES)
                info.signingInfo?.apkContentsSigners?.firstOrNull()?.toByteArray()
            } else {
                val info = pm.getPackageInfo(context.packageName, PackageManager.GET_SIGNATURES)
                info.signatures?.firstOrNull()?.toByteArray()
            }
            if (bytes == null) "unsigned"
            else MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
        } catch (e: Exception) {
            "unknown"
        }
    }

    private fun ensureVaultKey(): SecretKey? {
        return try {
            val ks = KeyStore.getInstance(ANDROID_KEYSTORE).apply { load(null) }
            if (!ks.containsAlias(KEY_ALIAS)) {
                val kg = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, ANDROID_KEYSTORE)
                kg.init(
                    KeyGenParameterSpec.Builder(
                        KEY_ALIAS,
                        KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT
                    )
                        .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                        .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                        .setKeySize(256)
                        .build()
                )
                kg.generateKey()
            }
            ks.getKey(KEY_ALIAS, null) as? SecretKey
        } catch (e: Exception) {
            null
        }
    }

    fun encryptVaultNote(plaintext: String): String {
        val key = ensureVaultKey() ?: return plaintext
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.ENCRYPT_MODE, key)
        val ct = cipher.doFinal(plaintext.toByteArray(Charsets.UTF_8))
        val ivB64 = Base64.encodeToString(cipher.iv, Base64.NO_WRAP)
        val ctB64 = Base64.encodeToString(ct, Base64.NO_WRAP)
        return "$ivB64:$ctB64"
    }

    fun decryptVaultNote(stored: String): String {
        if (!stored.contains(":")) return stored
        return try {
            val parts = stored.split(":", limit = 2)
            val iv = Base64.decode(parts[0], Base64.NO_WRAP)
            val ct = Base64.decode(parts[1], Base64.NO_WRAP)
            val key = ensureVaultKey() ?: return ""
            val cipher = Cipher.getInstance("AES/GCM/NoPadding")
            cipher.init(Cipher.DECRYPT_MODE, key, GCMParameterSpec(128, iv))
            String(cipher.doFinal(ct), Charsets.UTF_8)
        } catch (_: Exception) {
            ""
        }
    }
}
