import {
  FilesetResolver,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const SEQUENCE_LENGTH = 60;
const FEATURE_SIZE = 126;

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const video = document.getElementById("webcam");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");
const placeholder = document.getElementById("placeholder");
const toggleCameraBtn = document.getElementById("toggleCameraBtn");
const videoUploadInput = document.getElementById("videoUploadInput");
const cameraSelect = document.getElementById("cameraSelect");
const landmarksToggle = document.getElementById("landmarksToggle");
const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const fpsChip = document.getElementById("fpsChip");
const bufferChip = document.getElementById("bufferChip");

const predictedWordEl = document.getElementById("predictedWord");
const confidenceValueEl = document.getElementById("confidenceValue");
const confidenceBarEl = document.getElementById("confidenceBar");
const stabilityValueEl = document.getElementById("stabilityValue");
const stabilityBarEl = document.getElementById("stabilityBar");

const thresholdSlider = document.getElementById("thresholdSlider");
const thresholdLabel = document.getElementById("thresholdLabel");
const stabilitySlider = document.getElementById("stabilitySlider");
const stabilityLabel = document.getElementById("stabilityLabel");

const transcriptBox = document.getElementById("transcriptBox");
const copyBtn = document.getElementById("copyBtn");
const clearBtn = document.getElementById("clearBtn");
const modelFooter = document.getElementById("modelFooter");

let handLandmarker = null;
let ortSession = null;
let classLabels = [];
let stream = null;
let isRunning = false;
let isInferring = false;
let rafId = null;

let sequence = [];
let candidateWord = null;
let candidateStreak = 0;
let lastConfirmedWord = null;
let transcriptWords = [];

let lastFrameTime = performance.now();
let fpsSmooth = 0;
let lastVideoTime = -1;

let confidenceThreshold = Number(thresholdSlider.value) / 100;
let requiredStreak = Number(stabilitySlider.value);

function setStatus(text, state = "loading") {
  statusText.textContent = text;
  statusDot.className = "status-dot";
  if (state === "ready") statusDot.classList.add("ready");
  if (state === "error") statusDot.classList.add("error");
}

function softmax(logits) {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < logits.length; i++) {
    exps[i] /= sum;
  }
  return exps;
}

function extractKeypoints(results) {
  const features = new Float32Array(FEATURE_SIZE);
  if (!results || !results.landmarks || results.landmarks.length === 0) {
    return features;
  }

  for (let i = 0; i < results.landmarks.length; i++) {
    const hand = results.landmarks[i];
    const handedness = results.handednesses?.[i]?.[0]?.categoryName;
    // Match 3_app.py layout: [left_hand (0..62), right_hand (63..125)]
    const offset = handedness === "Right" ? 63 : 0;

    for (let j = 0; j < Math.min(21, hand.length); j++) {
      const idx = offset + j * 3;
      features[idx] = hand[j].x;
      features[idx + 1] = hand[j].y;
      features[idx + 2] = hand[j].z;
    }
  }
  return features;
}

function drawLandmarks(results) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!landmarksToggle.checked || !results?.landmarks?.length) return;

  for (let i = 0; i < results.landmarks.length; i++) {
    const hand = results.landmarks[i];
    const isRight = results.handednesses?.[i]?.[0]?.categoryName === "Right";
    const strokeColor = isRight ? "#10b981" : "#38bdf8";

    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 2;
    for (const [start, end] of HAND_CONNECTIONS) {
      const a = hand[start];
      const b = hand[end];
      if (!a || !b) continue;
      ctx.beginPath();
      ctx.moveTo(a.x * canvas.width, a.y * canvas.height);
      ctx.lineTo(b.x * canvas.width, b.y * canvas.height);
      ctx.stroke();
    }

    ctx.fillStyle = "#f8fafc";
    for (const pt of hand) {
      ctx.beginPath();
      ctx.arc(pt.x * canvas.width, pt.y * canvas.height, 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function renderTranscript() {
  transcriptBox.innerHTML = "";
  if (transcriptWords.length === 0) {
    const empty = document.createElement("span");
    empty.className = "transcript-empty";
    empty.textContent = "Confirmed signs will appear here.";
    transcriptBox.appendChild(empty);
    return;
  }

  for (const word of transcriptWords) {
    const chip = document.createElement("span");
    chip.className = "word-chip";
    chip.textContent = word;
    transcriptBox.appendChild(chip);
  }
  transcriptBox.scrollTop = transcriptBox.scrollHeight;
}

async function runInference() {
  if (!ortSession || sequence.length < SEQUENCE_LENGTH || isInferring) return;
  isInferring = true;

  try {
    const flat = new Float32Array(SEQUENCE_LENGTH * FEATURE_SIZE);
    for (let i = 0; i < SEQUENCE_LENGTH; i++) {
      flat.set(sequence[i], i * FEATURE_SIZE);
    }

    const inputTensor = new window.ort.Tensor("float32", flat, [
      1,
      SEQUENCE_LENGTH,
      FEATURE_SIZE,
    ]);
    const outputs = await ortSession.run({ input: inputTensor });
    const logits = outputs.logits.data;
    const probs = softmax(logits);

    let bestIdx = 0;
    let bestProb = probs[0];
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > bestProb) {
        bestProb = probs[i];
        bestIdx = i;
      }
    }

    const pct = (bestProb * 100).toFixed(1);
    confidenceValueEl.textContent = `${pct}%`;
    confidenceBarEl.style.width = `${Math.min(100, bestProb * 100)}%`;

    if (bestProb >= confidenceThreshold) {
      const word = classLabels[bestIdx] ?? `Class ${bestIdx}`;
      if (word === candidateWord) {
        candidateStreak = Math.min(requiredStreak, candidateStreak + 1);
      } else {
        candidateWord = word;
        candidateStreak = 1;
      }

      stabilityValueEl.textContent = `${candidateStreak} / ${requiredStreak}`;
      stabilityBarEl.style.width = `${(candidateStreak / requiredStreak) * 100}%`;

      if (candidateStreak >= requiredStreak) {
        predictedWordEl.textContent = word;
        predictedWordEl.classList.add("confirmed");

        if (word !== lastConfirmedWord) {
          lastConfirmedWord = word;
          transcriptWords.push(word);
          renderTranscript();
        }
      }
    } else {
      candidateWord = null;
      candidateStreak = 0;
      stabilityValueEl.textContent = `0 / ${requiredStreak}`;
      stabilityBarEl.style.width = "0%";
      predictedWordEl.textContent = "Waiting for sign";
      predictedWordEl.classList.remove("confirmed");
    }
  } catch (err) {
    console.error("Inference error:", err);
  } finally {
    isInferring = false;
  }
}

function processLoop() {
  if (!isRunning) return;

  const now = performance.now();
  const dt = now - lastFrameTime;
  lastFrameTime = now;
  const instFps = dt > 0 ? 1000 / dt : 0;
  fpsSmooth = fpsSmooth ? fpsSmooth * 0.85 + instFps * 0.15 : instFps;
  fpsChip.textContent = `${Math.round(fpsSmooth)} FPS`;

  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;

    if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }

    const results = handLandmarker.detectForVideo(video, now);
    drawLandmarks(results);

    // Zero-pad missing hands just like 3_app.py instead of resetting the buffer
    const keypoints = extractKeypoints(results);
    sequence.push(keypoints);
    if (sequence.length > SEQUENCE_LENGTH) {
      sequence.shift();
    }
    bufferChip.textContent = `Buffer: ${sequence.length} / ${SEQUENCE_LENGTH}`;

    if (sequence.length === SEQUENCE_LENGTH) {
      runInference();
    }
  }

  rafId = requestAnimationFrame(processLoop);
}

async function populateCameras() {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const videoDevices = devices.filter((d) => d.kind === "videoinput");
    cameraSelect.innerHTML = "";
    if (videoDevices.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No camera found";
      cameraSelect.appendChild(opt);
      return;
    }
    videoDevices.forEach((device, idx) => {
      const opt = document.createElement("option");
      opt.value = device.deviceId;
      opt.textContent = device.label || `Camera ${idx + 1}`;
      cameraSelect.appendChild(opt);
    });
  } catch (err) {
    console.warn("Could not enumerate cameras:", err);
  }
}

async function startCamera() {
  try {
    const deviceId = cameraSelect.value;
    const constraints = {
      video: deviceId
        ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
        : { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    };

    stream = await navigator.mediaDevices.getUserMedia(constraints);
    video.srcObject = stream;
    await video.play();
    await populateCameras();

    isRunning = true;
    sequence = [];
    candidateWord = null;
    candidateStreak = 0;
    lastConfirmedWord = null;
    lastVideoTime = -1;

    placeholder.classList.add("hidden");
    toggleCameraBtn.textContent = "Stop Camera";
    toggleCameraBtn.classList.remove("btn-primary");
    toggleCameraBtn.classList.add("btn-danger");
    setStatus("Live Recognition Active", "ready");

    rafId = requestAnimationFrame(processLoop);
  } catch (err) {
    console.error("Camera error:", err);
    setStatus("Camera permission denied", "error");
  }
}

function stopCamera() {
  isRunning = false;
  if (rafId) cancelAnimationFrame(rafId);
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  video.pause();
  video.srcObject = null;
  video.removeAttribute("src");
  video.load();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  placeholder.classList.remove("hidden");

  toggleCameraBtn.textContent = "Start Camera";
  toggleCameraBtn.classList.remove("btn-danger");
  toggleCameraBtn.classList.add("btn-primary");
  fpsChip.textContent = "0 FPS";
  bufferChip.textContent = `Buffer: 0 / ${SEQUENCE_LENGTH}`;
  setStatus("Ready", "ready");
}

videoUploadInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file || !handLandmarker || !ortSession) return;
  if (isRunning) stopCamera();

  const url = URL.createObjectURL(file);
  video.srcObject = null;
  video.src = url;
  video.loop = true;
  video.muted = true;
  await video.play();

  isRunning = true;
  sequence = [];
  candidateWord = null;
  candidateStreak = 0;
  lastConfirmedWord = null;
  lastVideoTime = -1;

  placeholder.classList.add("hidden");
  toggleCameraBtn.textContent = "Stop";
  toggleCameraBtn.classList.remove("btn-primary");
  toggleCameraBtn.classList.add("btn-danger");
  setStatus(`Video: ${file.name}`, "ready");
  rafId = requestAnimationFrame(processLoop);
  videoUploadInput.value = "";
});

async function init() {
  try {
    setStatus("Loading ONNX model & MediaPipe...");

    const [labelsRes, vision] = await Promise.all([
      fetch("./public/model/labels.json"),
      FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
      ),
    ]);

    if (!labelsRes.ok) throw new Error("Failed to load labels.json");
    const labelsData = await labelsRes.json();
    classLabels = labelsData.classes || [];
    modelFooter.children[1].textContent = `${classLabels.length} PSL Classes`;

    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });

    ortSession = await window.ort.InferenceSession.create(
      "./public/model/sign_model.onnx",
      { executionProviders: ["wasm"] }
    );

    await populateCameras();
    toggleCameraBtn.disabled = false;
    setStatus("Ready", "ready");
  } catch (err) {
    console.error("Initialization failed:", err);
    setStatus("Model failed to load", "error");
  }
}

toggleCameraBtn.addEventListener("click", () => {
  if (isRunning) {
    stopCamera();
  } else {
    startCamera();
  }
});

cameraSelect.addEventListener("change", () => {
  if (isRunning) {
    stopCamera();
    startCamera();
  }
});

thresholdSlider.addEventListener("input", () => {
  confidenceThreshold = Number(thresholdSlider.value) / 100;
  thresholdLabel.textContent = `${thresholdSlider.value}%`;
});

stabilitySlider.addEventListener("input", () => {
  requiredStreak = Number(stabilitySlider.value);
  stabilityLabel.textContent = `${requiredStreak} frames`;
  stabilityValueEl.textContent = `${Math.min(candidateStreak, requiredStreak)} / ${requiredStreak}`;
});

copyBtn.addEventListener("click", async () => {
  if (transcriptWords.length === 0) return;
  try {
    await navigator.clipboard.writeText(transcriptWords.join(" "));
    copyBtn.textContent = "Copied";
    setTimeout(() => {
      copyBtn.textContent = "Copy";
    }, 1400);
  } catch (err) {
    console.warn("Clipboard failed:", err);
  }
});

clearBtn.addEventListener("click", () => {
  transcriptWords = [];
  lastConfirmedWord = null;
  renderTranscript();
});

init();
