package edu.uon.psltranslator

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult

class HandLandmarkOverlay @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private var latestResult: HandLandmarkerResult? = null
    private var mirrorX: Boolean = true

    private val connections = arrayOf(
        intArrayOf(0, 1), intArrayOf(1, 2), intArrayOf(2, 3), intArrayOf(3, 4),
        intArrayOf(0, 5), intArrayOf(5, 6), intArrayOf(6, 7), intArrayOf(7, 8),
        intArrayOf(5, 9), intArrayOf(9, 10), intArrayOf(10, 11), intArrayOf(11, 12),
        intArrayOf(9, 13), intArrayOf(13, 14), intArrayOf(14, 15), intArrayOf(15, 16),
        intArrayOf(13, 17), intArrayOf(17, 18), intArrayOf(18, 19), intArrayOf(19, 20),
        intArrayOf(0, 17)
    )

    private val linePaint = Paint().apply {
        color = Color.parseColor("#10B981")
        strokeWidth = 6f
        style = Paint.Style.STROKE
        isAntiAlias = true
    }

    private val pointPaint = Paint().apply {
        color = Color.parseColor("#F8FAFC")
        style = Paint.Style.FILL
        isAntiAlias = true
    }

    fun updateResults(result: HandLandmarkerResult?, isFrontCamera: Boolean) {
        latestResult = result
        mirrorX = isFrontCamera
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val result = latestResult ?: return
        val hands = result.landmarks()
        if (hands.isEmpty()) return

        for (hand in hands) {
            for (conn in connections) {
                val a = hand[conn[0]]
                val b = hand[conn[1]]
                val ax = (if (mirrorX) 1f - a.x() else a.x()) * width
                val ay = a.y() * height
                val bx = (if (mirrorX) 1f - b.x() else b.x()) * width
                val by = b.y() * height
                canvas.drawLine(ax, ay, bx, by, linePaint)
            }
            for (pt in hand) {
                val px = (if (mirrorX) 1f - pt.x() else pt.x()) * width
                val py = pt.y() * height
                canvas.drawCircle(px, py, 8f, pointPaint)
            }
        }
    }
}
