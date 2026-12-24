package com.omniedge.ai.cloud

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder

/**
 * Lightweight Live Internet Data Fetcher (Wikipedia + DuckDuckGo Instant API)
 * so OmniEdge AI can pull fresh real-world context from the web in Online/Auto mode.
 */
object WebSearchTool {

    suspend fun fetchLiveContext(query: String, langCode: String = "en"): String = withContext(Dispatchers.IO) {
        val snippets = ArrayList<String>()
        val encoded = URLEncoder.encode(query.take(180), "UTF-8")

        // 1. DuckDuckGo Instant Answer JSON
        try {
            val ddgUrl = "https://api.duckduckgo.com/?q=$encoded&format=json&no_html=1&skip_disambig=1"
            val ddgJson = JSONObject(httpGet(ddgUrl))
            val abs = ddgJson.optString("AbstractText", "").trim()
            if (abs.isNotBlank()) {
                val src = ddgJson.optString("AbstractSource", "Web")
                snippets.add("[$src] $abs")
            }
            val rel = ddgJson.optJSONArray("RelatedTopics")
            if (rel != null) {
                for (i in 0 until minOf(2, rel.length())) {
                    val item = rel.optJSONObject(i) ?: continue
                    val txt = item.optString("Text", "").trim()
                    if (txt.isNotBlank()) snippets.add("[Web] $txt")
                }
            }
        } catch (_: Exception) {
        }

        // 2. Wikipedia Search + Summary (supports en / hi / gu)
        try {
            val wikiLang = when (langCode) {
                "hi" -> "hi"
                "gu" -> "gu"
                else -> "en"
            }
            val searchUrl = "https://$wikiLang.wikipedia.org/w/api.php?action=opensearch&search=$encoded&limit=2&namespace=0&format=json"
            val arr = JSONArray(httpGet(searchUrl))
            val titles = arr.optJSONArray(1)
            if (titles != null && titles.length() > 0) {
                val title = titles.getString(0)
                val encTitle = URLEncoder.encode(title.replace(" ", "_"), "UTF-8")
                val sumUrl = "https://$wikiLang.wikipedia.org/api/rest_v1/page/summary/$encTitle"
                val sumObj = JSONObject(httpGet(sumUrl))
                val extract = sumObj.optString("extract", "").trim()
                if (extract.isNotBlank()) {
                    snippets.add("[Wikipedia:$wikiLang - $title] ${extract.take(500)}")
                }
            }
        } catch (_: Exception) {
        }

        if (snippets.isEmpty()) "" else snippets.joinToString("\n")
    }

    private fun httpGet(urlStr: String): String {
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            connectTimeout = 5000
            readTimeout = 5000
            setRequestProperty("User-Agent", "OmniEdgeAI/5.0 (Android)")
        }
        return try {
            if (conn.responseCode in 200..299) {
                conn.inputStream.bufferedReader().use { it.readText() }
            } else {
                ""
            }
        } finally {
            conn.disconnect()
        }
    }
}
