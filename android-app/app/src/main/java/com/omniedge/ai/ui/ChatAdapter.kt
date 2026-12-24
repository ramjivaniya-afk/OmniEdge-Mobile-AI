package com.omniedge.ai.ui

import android.graphics.BitmapFactory
import android.graphics.Color
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.recyclerview.widget.RecyclerView
import com.omniedge.ai.R
import com.omniedge.ai.integrity.IntegrityVerdict
import java.io.File

data class ChatMessage(
    val isUser: Boolean,
    val promptForTraining: String,
    var content: String,
    var thinking: String = "",
    var verdict: IntegrityVerdict = IntegrityVerdict.SAFE,
    var metrics: String = "",
    var imageBytes: ByteArray? = null,
    var videoFile: File? = null
)

class ChatAdapter(
    private val items: List<ChatMessage>,
    private val onApproveTrain: (ChatMessage) -> Unit,
    private val onTeachBetter: (ChatMessage) -> Unit,
    private val onCopyText: (ChatMessage) -> Unit,
    private val onSaveMedia: (ChatMessage) -> Unit,
    private val onPlayVideo: (ChatMessage) -> Unit
) : RecyclerView.Adapter<ChatAdapter.Holder>() {

    class Holder(view: View) : RecyclerView.ViewHolder(view) {
        val card: LinearLayout = view.findViewById(R.id.cardBubble)
        val tvRole: TextView = view.findViewById(R.id.tvRole)
        val tvBadge: TextView = view.findViewById(R.id.tvIntegrityBadge)
        val tvThinking: TextView = view.findViewById(R.id.tvThinking)
        val ivGenerated: ImageView = view.findViewById(R.id.ivGenerated)
        val btnPlayVideo: Button = view.findViewById(R.id.btnPlayVideo)
        val tvMessage: TextView = view.findViewById(R.id.tvMessage)
        val rowActions: LinearLayout = view.findViewById(R.id.rowActions)
        val tvMetrics: TextView = view.findViewById(R.id.tvMetrics)
        val btnCopy: Button = view.findViewById(R.id.btnCopy)
        val btnSaveMedia: Button = view.findViewById(R.id.btnSaveMedia)
        val btnGood: Button = view.findViewById(R.id.btnGood)
        val btnTeach: Button = view.findViewById(R.id.btnTeach)
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): Holder {
        val v = LayoutInflater.from(parent.context).inflate(R.layout.item_chat_message, parent, false)
        return Holder(v)
    }

    override fun getItemCount(): Int = items.size

    override fun onBindViewHolder(h: Holder, position: Int) {
        val item = items[position]
        if (item.isUser) {
            h.card.setBackgroundColor(Color.parseColor("#172554"))
            h.tvRole.text = "You"
            h.tvRole.setTextColor(Color.parseColor("#93C5FD"))
            h.tvBadge.visibility = View.GONE
            h.tvThinking.visibility = View.GONE
            h.ivGenerated.visibility = View.GONE
            h.btnPlayVideo.visibility = View.GONE
            h.rowActions.visibility = View.GONE
        } else {
            h.card.setBackgroundColor(Color.parseColor("#1E293B"))
            h.tvRole.text = "OmniEdge AI"
            h.tvRole.setTextColor(Color.parseColor("#38BDF8"))
            h.tvBadge.visibility = View.VISIBLE
            h.tvBadge.text = item.verdict.label
            when (item.verdict) {
                IntegrityVerdict.SAFE -> {
                    h.tvBadge.setBackgroundColor(Color.parseColor("#064E3B"))
                    h.tvBadge.setTextColor(Color.parseColor("#34D399"))
                }
                IntegrityVerdict.VERIFY_FACTS -> {
                    h.tvBadge.setBackgroundColor(Color.parseColor("#78350F"))
                    h.tvBadge.setTextColor(Color.parseColor("#FBBF24"))
                }
                IntegrityVerdict.UNSAFE_BLOCK -> {
                    h.tvBadge.setBackgroundColor(Color.parseColor("#7F1D1D"))
                    h.tvBadge.setTextColor(Color.parseColor("#FCA5A5"))
                }
            }
            if (item.thinking.isNotBlank()) {
                h.tvThinking.visibility = View.VISIBLE
                h.tvThinking.text = "Thinking:\n${item.thinking}"
            } else {
                h.tvThinking.visibility = View.GONE
            }

            val img = item.imageBytes
            if (img != null) {
                val bmp = BitmapFactory.decodeByteArray(img, 0, img.size)
                if (bmp != null) {
                    h.ivGenerated.setImageBitmap(bmp)
                    h.ivGenerated.visibility = View.VISIBLE
                } else {
                    h.ivGenerated.visibility = View.GONE
                }
            } else {
                h.ivGenerated.visibility = View.GONE
            }

            if (item.videoFile != null) {
                h.btnPlayVideo.visibility = View.VISIBLE
                h.btnPlayVideo.setOnClickListener { onPlayVideo(item) }
            } else {
                h.btnPlayVideo.visibility = View.GONE
            }

            h.btnSaveMedia.visibility = if (img != null || item.videoFile != null) View.VISIBLE else View.GONE
            h.btnSaveMedia.setOnClickListener { onSaveMedia(item) }

            h.rowActions.visibility = View.VISIBLE
            h.tvMetrics.text = item.metrics
            h.btnCopy.setOnClickListener { onCopyText(item) }
            h.btnGood.setOnClickListener { onApproveTrain(item) }
            h.btnTeach.setOnClickListener { onTeachBetter(item) }
        }
        h.tvMessage.text = item.content
    }
}
