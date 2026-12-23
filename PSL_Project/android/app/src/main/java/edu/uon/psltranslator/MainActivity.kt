package edu.uon.psltranslator

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.os.SystemClock
import android.widget.ProgressBar
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.google.android.material.button.MaterialButton
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import org.json.JSONObject
import java.nio.FloatBuffer
import java.util.ArrayDeque
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.exp

class MainActivity : AppCompatActivity() {

    companion object {
        private const val SEQUENCE_LENGTH = 60
        private const val FEATURE_SIZE = 126
        private const val REQUIRED_STREAK = 5
    }

    private lateinit var previewView: PreviewView
    private lateinit var landmarkOverlay: HandLandmarkOverlay
    private lateinit var statusBadge: TextView
    private lateinit var bufferBadge: TextView
    private lateinit var predictedSignText: TextView
    private lateinit var confidenceText: TextView
    private lateinit var stabilityText: TextView
    private lateinit var confidenceBar: ProgressBar
    private lateinit var thresholdLabel: TextView
    private lateinit var thresholdSeekBar: SeekBar
    private lateinit var transcriptText: TextView
    private lateinit var flipCameraBtn: MaterialButton
    private lateinit var clearBtn: MaterialButton

    private lateinit var cameraExecutor: ExecutorService
    private var handLandmarker: HandLandmarker? = null
    private var ortEnv: OrtEnvironment? = null
    private var ortSession: OrtSession? = null
    private var classLabels: List<String> = emptyList()

    private var isFrontCamera = true
    private var confidenceThreshold = 0.85f

    private val sequence = ArrayDeque<FloatArray>(SEQUENCE_LENGTH)
    private var candidateWord: String? = null
    private var candidateStreak = 0
    private var lastConfirmedWord: String? = null
    private val transcriptWords = mutableListOf<String>()

    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            startCamera()
        } else {
            statusBadge.text = "Camera permission required"
            Toast.makeText(this, "Camera permission is required for PSL recognition", Toast.LENGTH_LONG).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        landmarkOverlay = findViewById(R.id.landmarkOverlay)
        statusBadge = findViewById(R.id.statusBadge)
        bufferBadge = findViewById(R.id.bufferBadge)
        predictedSignText = findViewById(R.id.predictedSignText)
        confidenceText = findViewById(R.id.confidenceText)
        stabilityText = findViewById(R.id.stabilityText)
        confidenceBar = findViewById(R.id.confidenceBar)
        thresholdLabel = findViewById(R.id.thresholdLabel)
        thresholdSeekBar = findViewById(R.id.thresholdSeekBar)
        transcriptText = findViewById(R.id.transcriptText)
        flipCameraBtn = findViewById(R.id.flipCameraBtn)
        clearBtn = findViewById(R.id.clearBtn)

        cameraExecutor = Executors.newSingleThreadExecutor()

        thresholdSeekBar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                val pct = 50 + progress
                confidenceThreshold = pct / 100f
                thresholdLabel.text = "Min Confidence: $pct%"
            }

            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })

        flipCameraBtn.setOnClickListener {
            isFrontCamera = !isFrontCamera
            sequence.clear()
            candidateWord = null
            candidateStreak = 0
            startCamera()
        }

        clearBtn.setOnClickListener {
            transcriptWords.clear()
            lastConfirmedWord = null
            transcriptText.text = "Confirmed signs will appear here."
        }

        cameraExecutor.execute {
            initModels()
            runOnUiThread {
                if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                    == PackageManager.PERMISSION_GRANTED
                ) {
                    startCamera()
                } else {
                    cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
                }
            }
        }
    }

    private fun initModels() {
        try {
            val labelsJson = assets.open("labels.json").bufferedReader().use { it.readText() }
            val arr = JSONObject(labelsJson).getJSONArray("classes")
            val list = mutableListOf<String>()
            for (i in 0 until arr.length()) {
                list.add(arr.getString(i))
            }
            classLabels = list

            val onnxBytes = assets.open("sign_model.onnx").use { it.readBytes() }
            ortEnv = OrtEnvironment.getEnvironment()
            ortSession = ortEnv?.createSession(onnxBytes)

            val baseOptions = BaseOptions.builder()
                .setModelAssetPath("hand_landmarker.task")
                .build()
            val options = HandLandmarker.HandLandmarkerOptions.builder()
                .setBaseOptions(baseOptions)
                .setRunningMode(RunningMode.LIVE_STREAM)
                .setNumHands(2)
                .setMinHandDetectionConfidence(0.5f)
                .setMinHandPresenceConfidence(0.5f)
                .setMinTrackingConfidence(0.5f)
                .setResultListener { result, _ -> onHandResult(result) }
                .build()
            handLandmarker = HandLandmarker.createFromOptions(this, options)

            runOnUiThread {
                statusBadge.text = "Live Recognition Active"
            }
        } catch (e: Exception) {
            runOnUiThread {
                statusBadge.text = "Model load error: ${e.message}"
            }
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }

            val imageAnalyzer = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
                .also { analysis ->
                    analysis.setAnalyzer(cameraExecutor) { imageProxy ->
                        processImageProxy(imageProxy)
                    }
                }

            val selector = if (isFrontCamera) {
                CameraSelector.DEFAULT_FRONT_CAMERA
            } else {
                CameraSelector.DEFAULT_BACK_CAMERA
            }

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(this, selector, preview, imageAnalyzer)
            } catch (e: Exception) {
                runOnUiThread { statusBadge.text = "Camera error" }
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun processImageProxy(imageProxy: ImageProxy) {
        try {
            val landmarker = handLandmarker ?: return
            val bitmap = Bitmap.createBitmap(
                imageProxy.width,
                imageProxy.height,
                Bitmap.Config.ARGB_8888
            )
            bitmap.copyPixelsFromBuffer(imageProxy.planes[0].buffer)

            val matrix = Matrix().apply {
                postRotate(imageProxy.imageInfo.rotationDegrees.toFloat())
            }
            val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
            val mpImage = BitmapImageBuilder(rotated).build()
            landmarker.detectAsync(mpImage, SystemClock.uptimeMillis())
        } finally {
            imageProxy.close()
        }
    }

    private fun onHandResult(result: HandLandmarkerResult) {
        landmarkOverlay.updateResults(result, isFrontCamera)

        val hands = result.landmarks()
        if (hands.isEmpty()) {
            if (sequence.isNotEmpty()) {
                sequence.clear()
                candidateWord = null
                candidateStreak = 0
                runOnUiThread {
                    bufferBadge.text = "Buffer: 0/$SEQUENCE_LENGTH"
                    confidenceText.text = "0.0%"
                    confidenceBar.progress = 0
                    stabilityText.text = "Stability: 0/$REQUIRED_STREAK"
                    predictedSignText.text = "Waiting for sign"
                    predictedSignText.setTextColor(ContextCompat.getColor(this, R.color.text_secondary))
                }
            }
            return
        }

        val features = FloatArray(FEATURE_SIZE)
        for (i in hands.indices) {
            val hand = hands[i]
            val handedness = result.handednesses().getOrNull(i)?.firstOrNull()?.categoryName()
            val offset = if (handedness == "Right") 63 else 0
            for (j in 0 until minOf(21, hand.size)) {
                val idx = offset + j * 3
                features[idx] = hand[j].x()
                features[idx + 1] = hand[j].y()
                features[idx + 2] = hand[j].z()
            }
        }

        synchronized(sequence) {
            if (sequence.size == SEQUENCE_LENGTH) {
                sequence.removeFirst()
            }
            sequence.addLast(features)
        }

        val currentSize = sequence.size
        runOnUiThread {
            bufferBadge.text = "Buffer: $currentSize/$SEQUENCE_LENGTH"
        }

        if (currentSize == SEQUENCE_LENGTH) {
            runOnnxInference()
        }
    }

    private fun runOnnxInference() {
        val env = ortEnv ?: return
        val session = ortSession ?: return

        val flat = FloatArray(SEQUENCE_LENGTH * FEATURE_SIZE)
        synchronized(sequence) {
            var idx = 0
            for (frame in sequence) {
                System.arraycopy(frame, 0, flat, idx, FEATURE_SIZE)
                idx += FEATURE_SIZE
            }
        }

        val shape = longArrayOf(1L, SEQUENCE_LENGTH.toLong(), FEATURE_SIZE.toLong())
        OnnxTensor.createTensor(env, FloatBuffer.wrap(flat), shape).use { tensor ->
            session.run(mapOf("input" to tensor)).use { outputs ->
                @Suppress("UNCHECKED_CAST")
                val logits = (outputs[0].value as Array<FloatArray>)[0]
                val probs = softmax(logits)

                var bestIdx = 0
                var bestProb = probs[0]
                for (i in 1 until probs.size) {
                    if (probs[i] > bestProb) {
                        bestProb = probs[i]
                        bestIdx = i
                    }
                }

                val pctInt = (bestProb * 100f).toInt().coerceIn(0, 100)
                val pctStr = String.format("%.1f%%", bestProb * 100f)

                if (bestProb >= confidenceThreshold) {
                    val word = classLabels.getOrElse(bestIdx) { "Class $bestIdx" }
                        .replaceFirstChar { it.uppercase() }
                    if (word == candidateWord) {
                        candidateStreak = minOf(REQUIRED_STREAK, candidateStreak + 1)
                    } else {
                        candidateWord = word
                        candidateStreak = 1
                    }

                    val confirmed = candidateStreak >= REQUIRED_STREAK
                    if (confirmed && word != lastConfirmedWord) {
                        lastConfirmedWord = word
                        transcriptWords.add(word)
                    }

                    runOnUiThread {
                        confidenceText.text = pctStr
                        confidenceBar.progress = pctInt
                        stabilityText.text = "Stability: $candidateStreak/$REQUIRED_STREAK"
                        if (confirmed) {
                            predictedSignText.text = word
                            predictedSignText.setTextColor(
                                ContextCompat.getColor(this, R.color.accent_emerald)
                            )
                            transcriptText.text = transcriptWords.joinToString("  ·  ")
                        }
                    }
                } else {
                    candidateWord = null
                    candidateStreak = 0
                    runOnUiThread {
                        confidenceText.text = pctStr
                        confidenceBar.progress = pctInt
                        stabilityText.text = "Stability: 0/$REQUIRED_STREAK"
                        predictedSignText.text = "Waiting for sign"
                        predictedSignText.setTextColor(
                            ContextCompat.getColor(this, R.color.text_secondary)
                        )
                    }
                }
            }
        }
    }

    private fun softmax(logits: FloatArray): FloatArray {
        val maxVal = logits.maxOrNull() ?: 0f
        val exps = FloatArray(logits.size)
        var sum = 0f
        for (i in logits.indices) {
            val e = exp((logits[i] - maxVal).toDouble()).toFloat()
            exps[i] = e
            sum += e
        }
        for (i in exps.indices) {
            exps[i] /= sum
        }
        return exps
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        handLandmarker?.close()
        ortSession?.close()
        ortEnv?.close()
    }
}
