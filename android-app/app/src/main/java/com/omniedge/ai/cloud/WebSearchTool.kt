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
            val ddgRaw = httpGet(ddgUrl)
            if (ddgRaw.startsWith("{")) {
                val ddgJson = JSONObject(ddgRaw)
                val answer = ddgJson.optString("Answer", "").trim()
                if (answer.isNotBlank()) snippets.add("[Instant Answer] $answer")
                val abs = ddgJson.optString("AbstractText", "").trim()
                if (abs.isNotBlank()) {
                    val src = ddgJson.optString("AbstractSource", "Web")
                    snippets.add("[$src] $abs")
                }
                val defn = ddgJson.optString("Definition", "").trim()
                if (defn.isNotBlank() && abs.isBlank()) {
                    snippets.add("[Definition] $defn")
                }
                val rel = ddgJson.optJSONArray("RelatedTopics")
                if (rel != null) {
                    for (i in 0 until minOf(2, rel.length())) {
                        val item = rel.optJSONObject(i) ?: continue
                        val txt = item.optString("Text", "").trim()
                        if (txt.isNotBlank()) snippets.add("[Web] $txt")
                    }
                }
            }
        } catch (_: Exception) {
        }

        // 2. Wikipedia Search + Summary (supports en / hi / gu; falls back to full-text query search)
        try {
            val wikiLang = when (langCode) {
                "hi" -> "hi"
                "gu" -> "gu"
                else -> "en"
            }
            var title: String? = null
            val searchUrl = "https://$wikiLang.wikipedia.org/w/api.php?action=opensearch&search=$encoded&limit=2&namespace=0&format=json"
            val openRaw = httpGet(searchUrl)
            if (openRaw.startsWith("[")) {
                val arr = JSONArray(openRaw)
                val titles = arr.optJSONArray(1)
                if (titles != null && titles.length() > 0) {
                    title = titles.optString(0, "").takeIf { it.isNotBlank() }
                }
            }
            if (title != null) {
                val encTitle = URLEncoder.encode(title.replace(" ", "_"), "UTF-8")
                val sumUrl = "https://$wikiLang.wikipedia.org/api/rest_v1/page/summary/$encTitle"
                val sumRaw = httpGet(sumUrl)
                if (sumRaw.startsWith("{")) {
                    val sumObj = JSONObject(sumRaw)
                    val extract = sumObj.optString("extract", "").trim()
                    if (extract.isNotBlank()) {
                        snippets.add("[Wikipedia:$wikiLang - $title] ${extract.take(500)}")
                    }
                }
            } else {
                val fullSearchUrl = "https://$wikiLang.wikipedia.org/w/api.php?action=query&list=search&srsearch=$encoded&format=json&srlimit=2"
                val qRaw = httpGet(fullSearchUrl)
                if (qRaw.startsWith("{")) {
                    val results = JSONObject(qRaw).optJSONObject("query")?.optJSONArray("search")
                    if (results != null) {
                        for (i in 0 until minOf(2, results.length())) {
                            val item = results.optJSONObject(i) ?: continue
                            val t = item.optString("title", "").trim()
                            val snip = item.optString("snippet", "")
                                .replace(Regex("<[^>]+>"), "")
                                .replace("&#039;", "'")
                                .replace("&quot;", "\"")
                                .replace("&amp;", "&")
                                .trim()
                            if (t.isNotBlank() && snip.isNotBlank()) {
                                snippets.add("[Wikipedia:$wikiLang - $t] $snip")
                            }
                        }
                    }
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
