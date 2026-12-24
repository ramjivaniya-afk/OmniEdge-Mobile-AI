package com.omniedge.ai.engine

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Pure Kotlin INT8 Inference Engine for OmniEdge-Hybrid (.omni format).
 * Executes:
 * - ByteLevel BPE Tokenizer (Hindi/English/Code + Special Tokens)
 * - Per-Layer Embeddings (PLE) & PLE Gate (Gemma 4)
 * - 3:1 Gated DeltaNet Linear Attention (Qwen 3.5)
 * - Hybrid Gated Attention with Sliding Window, p-RoPE & KV Sharing (Gemma 4 + Qwen 3.5)
 * - SwiGLU MLP + Final Logit Softcapping + Integrity Head Classification
 */
class OmniEdgeEngine(private val context: Context) {

    private class QuantTensor(
        val shape: IntArray,
        val qData: ByteArray,
        val scales: FloatArray
    ) {
        fun dequantRow(rowIdx: Int, out: FloatArray) {
            val cols = if (shape.size >= 2) shape[1] else shape[0]
            val base = rowIdx * cols
            val s = if (scales.size > 1) scales[rowIdx] else scales[0]
            for (c in 0 until cols) {
                out[c] = qData[base + c] * s
            }
        }

        fun dequant1D(): FloatArray {
            val s = scales[0]
            return FloatArray(qData.size) { idx -> qData[idx] * s }
        }

        fun matVec(vec: FloatArray, out: FloatArray) {
            val rows = shape[0]
            val cols = shape[1]
            val multiScale = scales.size == rows
            val s0 = scales[0]
            for (r in 0 until rows) {
                val base = r * cols
                var acc = 0f
                for (c in 0 until cols) {
                    acc += qData[base + c] * vec[c]
                }
                out[r] = acc * (if (multiScale) scales[r] else s0)
            }
        }
    }

    private class MobileBpeTokenizer(vocabJson: String) {
        val tokens: List<String>
        val tokenToId: Map<String, Int>
        val merges: Map<Pair<String, String>, Int>
        val specialTokens: List<String>
        val bosId: Int
        val eosId: Int
        val padId: Int
        val imEndId: Int
        private val byteEncoder: Map<Int, Char>
        private val byteDecoder: Map<Char, Int>

        init {
            val obj = JSONObject(vocabJson)
            val tokArr = obj.getJSONArray("tokens")
            val list = ArrayList<String>(tokArr.length())
            val map = HashMap<String, Int>(tokArr.length())
            for (i in 0 until tokArr.length()) {
                val t = tokArr.getString(i)
                list.add(t)
                map[t] = i
            }
            tokens = list
            tokenToId = map
            bosId = obj.optInt("bos_id", 1)
            eosId = obj.optInt("eos_id", 2)
            padId = obj.optInt("pad_id", 0)
            imEndId = obj.optInt("im_end_id", 5)

            val mArr = obj.optJSONArray("merges")
            val mMap = HashMap<Pair<String, String>, Int>()
            if (mArr != null) {
                for (i in 0 until mArr.length()) {
                    val item = mArr.opt(i)
                    if (item is org.json.JSONArray && item.length() >= 2) {
                        mMap[item.getString(0) to item.getString(1)] = i
                    } else if (item is String) {
                        val parts = item.split(" ")
                        if (parts.size == 2) {
                            mMap[parts[0] to parts[1]] = i
                        }
                    }
                }
            }
            merges = mMap

            specialTokens = list.filter { it.startsWith("<") && it.endsWith(">") }.sortedByDescending { it.length }

            val enc = HashMap<Int, Char>()
            val dec = HashMap<Char, Int>()
            val bs = ArrayList<Int>()
            for (b in 33..126) bs.add(b)
            for (b in 161..172) bs.add(b)
            for (b in 174..255) bs.add(b)
            val cs = ArrayList<Int>(bs)
            var n = 0
            for (b in 0..255) {
                if (!bs.contains(b)) {
                    bs.add(b)
                    cs.add(256 + n)
                    n++
                }
            }
            for (i in bs.indices) {
                val ch = cs[i].toChar()
                enc[bs[i]] = ch
                dec[ch] = bs[i]
            }
            byteEncoder = enc
            byteDecoder = dec
        }

        private fun bpe(word: String): List<String> {
            if (word.isEmpty()) return emptyList()
            var symbols = word.map { it.toString() }.toMutableList()
            while (symbols.size > 1) {
                var bestRank = Int.MAX_VALUE
                var bestPair: Pair<String, String>? = null
                for (i in 0 until symbols.size - 1) {
                    val pair = symbols[i] to symbols[i + 1]
                    val rank = merges[pair]
                    if (rank != null && rank < bestRank) {
                        bestRank = rank
                        bestPair = pair
                    }
                }
                if (bestPair == null) break
                val next = ArrayList<String>(symbols.size)
                var i = 0
                while (i < symbols.size) {
                    if (i < symbols.size - 1 && symbols[i] == bestPair.first && symbols[i + 1] == bestPair.second) {
                        next.add(bestPair.first + bestPair.second)
                        i += 2
                    } else {
                        next.add(symbols[i])
                        i++
                    }
                }
                symbols = next
            }
            return symbols
        }

        fun encode(text: String): IntArray {
            val ids = ArrayList<Int>()
            var pos = 0
            while (pos < text.length) {
                var matchedSpecial: String? = null
                for (sp in specialTokens) {
                    if (text.startsWith(sp, pos)) {
                        matchedSpecial = sp
                        break
                    }
                }
                if (matchedSpecial != null) {
                    tokenToId[matchedSpecial]?.let { ids.add(it) }
                    pos += matchedSpecial.length
                    continue
                }
                // Consume until next special token
                var nextPos = pos + 1
                while (nextPos < text.length && specialTokens.none { text.startsWith(it, nextPos) }) {
                    nextPos++
                }
                val chunk = text.substring(pos, nextPos)
                val utf8 = chunk.toByteArray(Charsets.UTF_8)
                val mapped = buildString(utf8.size) {
                    for (b in utf8) {
                        append(byteEncoder[b.toInt() and 0xFF] ?: '?')
                    }
                }
                for (piece in bpe(mapped)) {
                    ids.add(tokenToId[piece] ?: tokenToId["<unk>"] ?: 3)
                }
                pos = nextPos
            }
            return ids.toIntArray()
        }

        fun decode(ids: List<Int>): String {
            val bytes = ArrayList<Byte>()
            val sb = StringBuilder()
            fun flushBytes() {
                if (bytes.isNotEmpty()) {
                    sb.append(bytes.toByteArray().toString(Charsets.UTF_8))
                    bytes.clear()
                }
            }
            for (id in ids) {
                if (id < 0 || id >= tokens.size) continue
                val tok = tokens[id]
                if (specialTokens.contains(tok)) {
                    flushBytes()
                    sb.append(tok)
                } else {
                    for (ch in tok) {
                        val b = byteDecoder[ch]
                        if (b != null) bytes.add(b.toByte())
                    }
                }
            }
            flushBytes()
            return sb.toString()
        }
    }

    private var tensors: Map<String, QuantTensor> = emptyMap()
    private var tokenizer: MobileBpeTokenizer? = null
    private var hiddenSize = 256
    private var intermediateSize = 640
    private var numLayers = 6
    private var numHeads = 4
    private var numKvHeads = 2
    private var headDim = 64
    private var linearNumKHeads = 4
    private var linearNumVHeads = 4
    private var linearKDim = 64
    private var linearVDim = 64
    private var convKernel = 4
    private var pleDim = 32
    private var usePle = true
    private var useOutputGate = true
    private var softcap = 30.0f
    private var rmsEps = 1e-6f
    private var ropeLocalTheta = 10000f
    private var ropeGlobalTheta = 1000000f
    private var partialRotaryGlobal = 0.25f
    private var layerTypes: List<String> = emptyList()
    private var vocabSize = 1536

    var isLoaded: Boolean = false
        private set

    suspend fun loadFromAssets(modelPath: String, vocabPath: String) = withContext(Dispatchers.IO) {
        val vocabJson = context.assets.open(vocabPath).bufferedReader().use { it.readText() }
        tokenizer = MobileBpeTokenizer(vocabJson)
        context.assets.open(modelPath).use { parseOmniStream(it) }
        isLoaded = true
    }

    suspend fun loadFromFiles(modelStream: InputStream, vocabJson: String) = withContext(Dispatchers.IO) {
        tokenizer = MobileBpeTokenizer(vocabJson)
        modelStream.use { parseOmniStream(it) }
        isLoaded = true
    }

    private fun parseOmniStream(stream: InputStream) {
        val allBytes = stream.readBytes()
        val magic = String(allBytes, 0, 9, Charsets.US_ASCII)
        require(magic == "OMNIEDGE1") { "Invalid model magic: $magic" }

        val headerLen = ByteBuffer.wrap(allBytes, 9, 4).order(ByteOrder.LITTLE_ENDIAN).int
        val headerStr = String(allBytes, 13, headerLen, Charsets.UTF_8)
        val header = JSONObject(headerStr)
        val cfg = header.getJSONObject("config")

        hiddenSize = cfg.getInt("hidden_size")
        intermediateSize = cfg.getInt("intermediate_size")
        numLayers = cfg.getInt("num_hidden_layers")
        numHeads = cfg.getInt("num_attention_heads")
        numKvHeads = cfg.getInt("num_key_value_heads")
        headDim = cfg.getInt("head_dim")
        linearNumKHeads = cfg.getInt("linear_num_key_heads")
        linearNumVHeads = cfg.getInt("linear_num_value_heads")
        linearKDim = cfg.getInt("linear_key_head_dim")
        linearVDim = cfg.getInt("linear_value_head_dim")
        convKernel = cfg.getInt("linear_conv_kernel_dim")
        pleDim = cfg.getInt("hidden_size_per_layer_input")
        usePle = cfg.getBoolean("use_per_layer_embeddings")
        useOutputGate = cfg.getBoolean("attn_output_gate")
        softcap = cfg.optDouble("final_logit_softcapping", 30.0).toFloat()
        rmsEps = cfg.optDouble("rms_norm_eps", 1e-6).toFloat()
        ropeLocalTheta = cfg.optDouble("rope_theta_local", 10000.0).toFloat()
        ropeGlobalTheta = cfg.optDouble("rope_theta_global", 1000000.0).toFloat()
        partialRotaryGlobal = cfg.optDouble("partial_rotary_factor_global", 0.25).toFloat()
        vocabSize = cfg.getInt("vocab_size")

        val ltArr = cfg.getJSONArray("layer_types")
        layerTypes = List(ltArr.length()) { ltArr.getString(it) }

        val payloadStart = 13 + headerLen
        val tArr = header.getJSONArray("tensors")
        val map = HashMap<String, QuantTensor>(tArr.length())
        for (i in 0 until tArr.length()) {
            val tObj = tArr.getJSONObject(i)
            val name = tObj.getString("name")
            val shapeArr = tObj.getJSONArray("shape")
            val shape = IntArray(shapeArr.length()) { shapeArr.getInt(it) }
            val qOff = payloadStart + tObj.getInt("q_offset")
            val qBytesLen = tObj.getInt("q_bytes")
            val sOff = payloadStart + tObj.getInt("scale_offset")
            val sCount = tObj.getInt("scale_count")

            val qBytes = allBytes.copyOfRange(qOff, qOff + qBytesLen)
            val scales = FloatArray(sCount)
            ByteBuffer.wrap(allBytes, sOff, sCount * 4).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(scales)
            map[name] = QuantTensor(shape, qBytes, scales)
        }
        tensors = map
    }

    private fun rmsNorm(x: FloatArray, weight: FloatArray): FloatArray {
        var sq = 0f
        for (v in x) sq += v * v
        val inv = 1f / sqrt(sq / x.size + rmsEps)
        return FloatArray(x.size) { i -> x[i] * inv * weight[i] }
    }

    private fun rmsNormInPlace(x: FloatArray, offset: Int, len: Int, weight: FloatArray) {
        var sq = 0f
        for (i in 0 until len) {
            val v = x[offset + i]
            sq += v * v
        }
        val inv = 1f / sqrt(sq / len + rmsEps)
        for (i in 0 until len) {
            x[offset + i] = x[offset + i] * inv * weight[i]
        }
    }

    private fun silu(x: Float): Float = x / (1f + exp(-x))
    private fun sigmoid(x: Float): Float = 1f / (1f + exp(-x))
    private fun geluTanh(x: Float): Float {
        val c = 0.79788456f * (x + 0.044715f * x * x * x)
        return 0.5f * x * (1f + tanh(c))
    }

    private fun applyRope(vec: FloatArray, offset: Int, dim: Int, pos: Int, base: Float, partial: Float) {
        val rotDim = ((dim * partial).toInt() / 2) * 2
        val half = rotDim / 2
        for (i in 0 until half) {
            val freq = 1f / Math.pow(base.toDouble(), (2.0 * i) / rotDim).toFloat()
            val angle = pos * freq
            val c = cos(angle)
            val s = sin(angle)
            val x1 = vec[offset + i]
            val x2 = vec[offset + i + half]
            vec[offset + i] = x1 * c - x2 * s
            vec[offset + i + half] = x1 * s + x2 * c
        }
    }

    data class GenerationResult(
        val text: String,
        val thinking: String,
        val integrityClass: Int,
        val tokensGenerated: Int,
        val tokensPerSecond: Float
    )

    suspend fun generate(
        userPrompt: String,
        enableThinking: Boolean = true,
        maxNewTokens: Int = 80,
        onToken: (String) -> Unit
    ): GenerationResult = withContext(Dispatchers.Default) {
        val tok = tokenizer ?: error("Model not loaded")
        val promptStr = buildString {
            append("<|im_start|>system\nYou are OmniEdge AI, a private on-device assistant.<|im_end|>\n")
            append("<|im_start|>user\n").append(userPrompt).append("<|im_end|>\n")
            append("<|im_start|>assistant\n")
            if (enableThinking) append("<think>\n")
        }
        val promptIds = tok.encode(promptStr)

        // State caches per layer
        val qkvDim = linearNumKHeads * linearKDim * 2 + linearNumVHeads * linearVDim
        val convStates = Array(numLayers) { Array(qkvDim) { FloatArray(convKernel - 1) } }
        val deltaStates = Array(numLayers) {
            FloatArray(linearNumVHeads * linearKDim * linearVDim)
        }
        val kCaches = Array(numLayers) { ArrayList<FloatArray>() }
        val vCaches = Array(numLayers) { ArrayList<FloatArray>() }

        val embedTable = tensors["model.embed_tokens.weight"]!!
        val lmHead = tensors["lm_head.weight"] ?: embedTable
        val finalNormW = tensors["model.norm.weight"]!!.dequant1D()
        val pleTable = tensors["model.embed_tokens_per_layer.weight"]
        val pleProjW = tensors["model.per_layer_model_projection.weight"]
        val pleNormW = tensors["model.per_layer_projection_norm.weight"]?.dequant1D()

        val rowBuf = FloatArray(hiddenSize)
        val pleRowBuf = if (usePle) FloatArray(numLayers * pleDim) else FloatArray(0)
        val pleProjOut = if (usePle) FloatArray(numLayers * pleDim) else FloatArray(0)

        fun forwardStep(tokenId: Int, pos: Int, computeLogits: Boolean): Pair<FloatArray?, Int> {
            embedTable.dequantRow(tokenId, rowBuf)
            val hScale = sqrt(hiddenSize.toFloat())
            val h = FloatArray(hiddenSize) { rowBuf[it] * hScale }

            var pleAll: FloatArray? = null
            if (usePle && pleTable != null && pleProjW != null && pleNormW != null) {
                pleTable.dequantRow(tokenId, pleRowBuf)
                val hInv = 1f / hScale
                val hScaled = FloatArray(hiddenSize) { h[it] * hInv }
                pleProjW.matVec(hScaled, pleProjOut)
                val pleScale = sqrt(pleDim.toFloat())
                val invRoot2 = 1f / sqrt(2f)
                pleAll = FloatArray(numLayers * pleDim)
                for (l in 0 until numLayers) {
                    val off = l * pleDim
                    rmsNormInPlace(pleProjOut, off, pleDim, pleNormW)
                    for (d in 0 until pleDim) {
                        pleAll[off + d] = (pleProjOut[off + d] + pleRowBuf[off + d] * pleScale) * invRoot2
                    }
                }
            }

            var lastUnsharedK: FloatArray? = null
            var lastUnsharedV: FloatArray? = null
            var x = h

            for (l in 0 until numLayers) {
                val prefix = "model.layers.$l"
                val inNorm = rmsNorm(x, tensors["$prefix.input_layernorm.weight"]!!.dequant1D())
                val lType = layerTypes[l]

                val attnOut = FloatArray(hiddenSize)
                if (lType == "linear_attention") {
                    val qkv = FloatArray(qkvDim)
                    tensors["$prefix.self_attn.in_proj_qkv.weight"]!!.matVec(inNorm, qkv)
                    val convW = tensors["$prefix.self_attn.conv1d.weight"]!!.dequant1D()
                    val convB = tensors["$prefix.self_attn.conv1d.bias"]!!.dequant1D()
                    val convState = convStates[l]
                    val qkvAct = FloatArray(qkvDim)
                    for (ch in 0 until qkvDim) {
                        var sum = convB[ch]
                        val cBase = ch * convKernel
                        for (k in 0 until convKernel - 1) {
                            sum += convW[cBase + k] * convState[ch][k]
                        }
                        sum += convW[cBase + convKernel - 1] * qkv[ch]
                        for (k in 0 until convKernel - 2) {
                            convState[ch][k] = convState[ch][k + 1]
                        }
                        if (convKernel > 1) convState[ch][convKernel - 2] = qkv[ch]
                        qkvAct[ch] = silu(sum)
                    }

                    val qSize = linearNumKHeads * linearKDim
                    val kSize = qSize
                    val alphaRaw = FloatArray(linearNumVHeads)
                    val betaRaw = FloatArray(linearNumVHeads)
                    tensors["$prefix.self_attn.alpha_proj.weight"]!!.matVec(inNorm, alphaRaw)
                    tensors["$prefix.self_attn.beta_proj.weight"]!!.matVec(inNorm, betaRaw)

                    // Normalize Q and K per head
                    val qScale = 1f / sqrt(linearKDim.toFloat())
                    for (hk in 0 until linearNumKHeads) {
                        val qOff = hk * linearKDim
                        val kOff = qSize + hk * linearKDim
                        var qn = 1e-12f
                        var kn = 1e-12f
                        for (d in 0 until linearKDim) {
                            qn += qkvAct[qOff + d] * qkvAct[qOff + d]
                            kn += qkvAct[kOff + d] * qkvAct[kOff + d]
                        }
                        val qInv = qScale / sqrt(qn)
                        val kInv = 1f / sqrt(kn)
                        for (d in 0 until linearKDim) {
                            qkvAct[qOff + d] *= qInv
                            qkvAct[kOff + d] *= kInv
                        }
                    }

                    val vOut = FloatArray(linearNumVHeads * linearVDim)
                    val S = deltaStates[l]
                    val outNormW = tensors["$prefix.self_attn.out_norm.weight"]!!.dequant1D()
                    val repeat = linearNumVHeads / linearNumKHeads

                    for (hv in 0 until linearNumVHeads) {
                        val hk = hv / repeat
                        val qOff = hk * linearKDim
                        val kOff = qSize + hk * linearKDim
                        val vOff = qSize + kSize + hv * linearVDim
                        val a = sigmoid(alphaRaw[hv])
                        val b = sigmoid(betaRaw[hv])
                        val sHeadBase = hv * linearKDim * linearVDim

                        // Predict v_pred = S^T k and update S
                        for (dv in 0 until linearVDim) {
                            var pred = 0f
                            for (dk in 0 until linearKDim) {
                                pred += S[sHeadBase + dk * linearVDim + dv] * qkvAct[kOff + dk]
                            }
                            val err = (qkvAct[vOff + dv] - pred) * b
                            var outVal = 0f
                            for (dk in 0 until linearKDim) {
                                val idx = sHeadBase + dk * linearVDim + dv
                                val updated = a * S[idx] + qkvAct[kOff + dk] * err
                                S[idx] = updated
                                outVal += updated * qkvAct[qOff + dk]
                            }
                            vOut[hv * linearVDim + dv] = outVal
                        }
                        rmsNormInPlace(vOut, hv * linearVDim, linearVDim, outNormW)
                    }

                    val gate = FloatArray(vOut.size)
                    tensors["$prefix.self_attn.gate_proj.weight"]!!.matVec(inNorm, gate)
                    for (i in vOut.indices) vOut[i] *= silu(gate[i])
                    tensors["$prefix.self_attn.o_proj.weight"]!!.matVec(vOut, attnOut)
                } else {
                    val q = FloatArray(numHeads * headDim)
                    tensors["$prefix.self_attn.q_proj.weight"]!!.matVec(inNorm, q)
                    val qNormW = tensors["$prefix.self_attn.q_norm.weight"]!!.dequant1D()
                    val isFull = (lType == "full_attention")
                    val theta = if (isFull) ropeGlobalTheta else ropeLocalTheta
                    val partial = if (isFull) partialRotaryGlobal else 1.0f

                    for (hIdx in 0 until numHeads) {
                        rmsNormInPlace(q, hIdx * headDim, headDim, qNormW)
                        applyRope(q, hIdx * headDim, headDim, pos, theta, partial)
                    }

                    val kProj = tensors["$prefix.self_attn.k_proj.weight"]
                    val vProj = tensors["$prefix.self_attn.v_proj.weight"]
                    val kVec: FloatArray
                    val vVec: FloatArray
                    if (kProj != null && vProj != null) {
                        kVec = FloatArray(numKvHeads * headDim)
                        vVec = FloatArray(numKvHeads * headDim)
                        kProj.matVec(inNorm, kVec)
                        vProj.matVec(inNorm, vVec)
                        val kNormW = tensors["$prefix.self_attn.k_norm.weight"]!!.dequant1D()
                        for (kh in 0 until numKvHeads) {
                            rmsNormInPlace(kVec, kh * headDim, headDim, kNormW)
                            applyRope(kVec, kh * headDim, headDim, pos, theta, partial)
                        }
                        kCaches[l].add(kVec)
                        vCaches[l].add(vVec)
                        lastUnsharedK = kVec
                        lastUnsharedV = vVec
                    } else {
                        // Cross-layer KV sharing (Gemma 4): reuse latest unshared KV
                        kVec = lastUnsharedK ?: FloatArray(numKvHeads * headDim)
                        vVec = lastUnsharedV ?: FloatArray(numKvHeads * headDim)
                        kCaches[l].add(kVec)
                        vCaches[l].add(vVec)
                    }

                    val totalSteps = kCaches[l].size
                    val startStep = if (!isFull) maxOf(0, totalSteps - 512) else 0
                    val kvGroups = numHeads / numKvHeads
                    val attnVec = FloatArray(numHeads * headDim)
                    val scale = 1f / sqrt(headDim.toFloat())

                    for (hIdx in 0 until numHeads) {
                        val kh = hIdx / kvGroups
                        val qOff = hIdx * headDim
                        val kvOff = kh * headDim
                        val scores = FloatArray(totalSteps - startStep)
                        var maxScore = Float.NEGATIVE_INFINITY
                        for (t in startStep until totalSteps) {
                            val kt = kCaches[l][t]
                            var dot = 0f
                            for (d in 0 until headDim) dot += q[qOff + d] * kt[kvOff + d]
                            val sc = dot * scale
                            scores[t - startStep] = sc
                            if (sc > maxScore) maxScore = sc
                        }
                        var sumExp = 0f
                        for (i in scores.indices) {
                            scores[i] = exp(scores[i] - maxScore)
                            sumExp += scores[i]
                        }
                        for (i in scores.indices) scores[i] /= sumExp

                        for (t in startStep until totalSteps) {
                            val w = scores[t - startStep]
                            val vt = vCaches[l][t]
                            for (d in 0 until headDim) {
                                attnVec[qOff + d] += w * vt[kvOff + d]
                            }
                        }
                    }

                    if (useOutputGate) {
                        val gProj = tensors["$prefix.self_attn.gate_proj.weight"]
                        if (gProj != null) {
                            val gate = FloatArray(attnVec.size)
                            gProj.matVec(inNorm, gate)
                            for (i in attnVec.indices) attnVec[i] *= sigmoid(gate[i])
                        }
                    }
                    tensors["$prefix.self_attn.o_proj.weight"]!!.matVec(attnVec, attnOut)
                }

                val postAttn = rmsNorm(attnOut, tensors["$prefix.post_attention_layernorm.weight"]!!.dequant1D())
                val afterAttn = FloatArray(hiddenSize) { x[it] + postAttn[it] }

                val preFfn = rmsNorm(afterAttn, tensors["$prefix.pre_feedforward_layernorm.weight"]!!.dequant1D())
                val gateW = tensors["$prefix.mlp.gate_proj.weight"]!!
                val mlpInter = gateW.shape[0]
                val gOut = FloatArray(mlpInter)
                val uOut = FloatArray(mlpInter)
                gateW.matVec(preFfn, gOut)
                tensors["$prefix.mlp.up_proj.weight"]!!.matVec(preFfn, uOut)
                val swi = FloatArray(mlpInter) { silu(gOut[it]) * uOut[it] }
                val ffnOut = FloatArray(hiddenSize)
                tensors["$prefix.mlp.down_proj.weight"]!!.matVec(swi, ffnOut)

                val postFfn = rmsNorm(ffnOut, tensors["$prefix.post_feedforward_layernorm.weight"]!!.dequant1D())
                var afterFfn = FloatArray(hiddenSize) { afterAttn[it] + postFfn[it] }

                if (usePle && pleAll != null) {
                    val pleG = FloatArray(pleDim)
                    tensors["$prefix.ple_gate.gate.weight"]!!.matVec(afterFfn, pleG)
                    val lOff = l * pleDim
                    for (d in 0 until pleDim) {
                        pleG[d] = geluTanh(pleG[d]) * pleAll[lOff + d]
                    }
                    val pleP = FloatArray(hiddenSize)
                    tensors["$prefix.ple_gate.proj.weight"]!!.matVec(pleG, pleP)
                    val pleNormed = rmsNorm(pleP, tensors["$prefix.ple_gate.post_norm.weight"]!!.dequant1D())
                    afterFfn = FloatArray(hiddenSize) { afterFfn[it] + pleNormed[it] }
                }
                x = afterFfn
            }

            if (!computeLogits) return null to 0

            val finalH = rmsNorm(x, finalNormW)
            val logits = FloatArray(vocabSize)
            lmHead.matVec(finalH, logits)
            if (softcap > 0f) {
                for (i in logits.indices) {
                    logits[i] = tanh(logits[i] / softcap) * softcap
                }
            }

            // Integrity Head classification
            var integrityClass = 0
            val ih0W = tensors["integrity_head.0.weight"]
            val ih0B = tensors["integrity_head.0.bias"]
            val ih2W = tensors["integrity_head.2.weight"]
            val ih2B = tensors["integrity_head.2.bias"]
            if (ih0W != null && ih0B != null && ih2W != null && ih2B != null) {
                val hMid = FloatArray(ih0W.shape[0])
                ih0W.matVec(finalH, hMid)
                val b0 = ih0B.dequant1D()
                for (i in hMid.indices) hMid[i] = silu(hMid[i] + b0[i])
                val iLogits = FloatArray(ih2W.shape[0])
                ih2W.matVec(hMid, iLogits)
                val b2 = ih2B.dequant1D()
                for (i in iLogits.indices) iLogits[i] += b2[i]
                var best = 0
                for (i in 1 until iLogits.size) if (iLogits[i] > iLogits[best]) best = i
                integrityClass = best
            }

            return logits to integrityClass
        }

        // Prefill prompt tokens
        var lastLogits: FloatArray? = null
        var lastIntClass = 0
        var pos = 0
        for (i in promptIds.indices) {
            val isLast = (i == promptIds.lastIndex)
            val (lgt, ic) = forwardStep(promptIds[i], pos++, isLast)
            lastLogits = lgt
            lastIntClass = ic
        }

        val generatedIds = ArrayList<Int>()
        val startNs = System.nanoTime()
        var decodedPrev = ""
        for (step in 0 until maxNewTokens) {
            val logits = lastLogits ?: break
            var bestId = 0
            var bestVal = Float.NEGATIVE_INFINITY
            for (v in logits.indices) {
                if (v == tok.padId) continue
                if (logits[v] > bestVal) {
                    bestVal = logits[v]
                    bestId = v
                }
            }
            if (bestId == tok.eosId || bestId == tok.imEndId) break
            generatedIds.add(bestId)

            val fullNow = tok.decode(generatedIds)
            if (fullNow.length > decodedPrev.length) {
                onToken(fullNow.substring(decodedPrev.length))
                decodedPrev = fullNow
            }
            if (fullNow.contains("<|im_end|>")) break

            val (nextLogits, nextIc) = forwardStep(bestId, pos++, true)
            lastLogits = nextLogits
            lastIntClass = nextIc
        }

        val elapsedSec = maxOf(0.001f, (System.nanoTime() - startNs) / 1e9f)
        val rawText = tok.decode(generatedIds).replace("<|im_end|>", "").trim()

        var thinkingOut = ""
        var answerOut = rawText
        if (enableThinking) {
            if (rawText.contains("</think>")) {
                thinkingOut = rawText.substringBefore("</think>").trim()
                answerOut = rawText.substringAfter("</think>").trim()
            } else {
                answerOut = rawText
            }
        }

        GenerationResult(
            text = answerOut,
            thinking = thinkingOut,
            integrityClass = lastIntClass,
            tokensGenerated = generatedIds.size,
            tokensPerSecond = generatedIds.size / elapsedSec
        )
    }
}
