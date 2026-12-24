import asyncio
import json
import os
import pickle
import shutil
import tempfile
import threading
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles


class SignLanguageLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = out[:, -1, :]
        return self.fc(out)


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB_DIR = os.path.join(BASE_DIR, "web")
MODEL_PATH = os.path.join(BASE_DIR, "models", "sign_model.pth")
LABELS_PATH = os.path.join(BASE_DIR, "processed_data", "label_classes.pkl")

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# Load PyTorch model and labels
with open(LABELS_PATH, "rb") as f:
    CLASSES = [str(c) for c in pickle.load(f)]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT = torch.load(MODEL_PATH, map_location=DEVICE)
MODEL = SignLanguageLSTM(
    CHECKPOINT["input_size"],
    CHECKPOINT["hidden_size"],
    CHECKPOINT["num_layers"],
    CHECKPOINT["num_classes"],
).to(DEVICE)
MODEL.load_state_dict(CHECKPOINT["state_dict"])
MODEL.eval()


def extract_keypoints(results):
    lh = (
        np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten()
        if results.left_hand_landmarks
        else np.zeros(21 * 3)
    )
    rh = (
        np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten()
        if results.right_hand_landmarks
        else np.zeros(21 * 3)
    )
    return np.concatenate([lh, rh])


def draw_styled_landmarks(image, results):
    mp_drawing.draw_landmarks(
        image,
        results.pose_landmarks,
        mp_holistic.POSE_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(80, 22, 10), thickness=2, circle_radius=3),
        mp_drawing.DrawingSpec(color=(80, 44, 121), thickness=2, circle_radius=2),
    )
    mp_drawing.draw_landmarks(
        image,
        results.left_hand_landmarks,
        mp_holistic.HAND_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(248, 189, 56), thickness=2, circle_radius=3),
        mp_drawing.DrawingSpec(color=(248, 189, 56), thickness=2, circle_radius=2),
    )
    mp_drawing.draw_landmarks(
        image,
        results.right_hand_landmarks,
        mp_holistic.HAND_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(129, 185, 16), thickness=2, circle_radius=3),
        mp_drawing.DrawingSpec(color=(129, 185, 16), thickness=2, circle_radius=2),
    )


class CameraWorker:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.source = 0
        self.is_video_file = False
        self.show_landmarks = True
        self.threshold = 0.70
        self.required_streak = 5
        self.latest_jpeg = None
        self.state = {
            "running": False,
            "mode": "idle",
            "word": "Waiting for sign",
            "confirmed": False,
            "confidence": 0.0,
            "streak": 0,
            "required_streak": 5,
            "buffer": 0,
            "fps": 0,
            "transcript": [],
            "num_classes": len(CLASSES),
        }
        self._thread = None

    def start(self, source=0, is_video_file: bool = False):
        with self.lock:
            self.running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

        with self.lock:
            self.source = source
            self.is_video_file = is_video_file
            self.running = True
            self.state["running"] = True
            self.state["mode"] = "video" if is_video_file else "camera"
            self.state["word"] = "Waiting for sign"
            self.state["confirmed"] = False
            self.state["confidence"] = 0.0
            self.state["streak"] = 0
            self.state["buffer"] = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        with self.lock:
            self.running = False
            self.state["running"] = False
            self.state["fps"] = 0
            self.state["buffer"] = 0

    def clear_transcript(self):
        with self.lock:
            self.state["transcript"] = []

    def update_settings(self, threshold=None, required_streak=None, show_landmarks=None):
        with self.lock:
            if threshold is not None:
                self.threshold = float(threshold)
            if required_streak is not None:
                self.required_streak = int(required_streak)
                self.state["required_streak"] = self.required_streak
            if show_landmarks is not None:
                self.show_landmarks = bool(show_landmarks)

    def _loop(self):
        cap = cv2.VideoCapture(self.source)
        sequence = deque(maxlen=60)
        candidate_word = None
        candidate_streak = 0
        last_confirmed = None
        last_time = time.time()
        fps_smooth = 0.0

        with mp_holistic.Holistic(
            min_detection_confidence=0.5, min_tracking_confidence=0.5
        ) as holistic:
            while True:
                with self.lock:
                    if not self.running:
                        break
                    show_lm = self.show_landmarks
                    threshold = self.threshold
                    req_streak = self.required_streak
                    is_vid = self.is_video_file

                ret, frame = cap.read()
                if not ret:
                    if is_vid:
                        # Loop video playback or stop cleanly after finishing
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        sequence.clear()
                        candidate_word = None
                        candidate_streak = 0
                        continue
                    time.sleep(0.05)
                    continue

                now = time.time()
                dt = now - last_time
                last_time = now
                if dt > 0:
                    fps_smooth = fps_smooth * 0.85 + (1.0 / dt) * 0.15 if fps_smooth else (1.0 / dt)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = holistic.process(rgb)
                rgb.flags.writeable = True
                image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

                if show_lm:
                    draw_styled_landmarks(image, results)

                keypoints = extract_keypoints(results)
                sequence.append(keypoints)

                word = "Waiting for sign"
                confirmed = False
                conf = 0.0

                if len(sequence) == 60:
                    input_tensor = torch.tensor(
                        np.expand_dims(list(sequence), axis=0), dtype=torch.float32
                    ).to(DEVICE)
                    with torch.no_grad():
                        logits = MODEL(input_tensor)
                        probs = torch.softmax(logits, dim=1)
                        idx = int(torch.argmax(probs).item())
                        conf = float(probs[0][idx].item())

                    if conf >= threshold:
                        pred = CLASSES[idx]
                        if pred == candidate_word:
                            candidate_streak = min(req_streak, candidate_streak + 1)
                        else:
                            candidate_word = pred
                            candidate_streak = 1

                        if candidate_streak >= req_streak:
                            word = pred
                            confirmed = True
                            if pred != last_confirmed:
                                last_confirmed = pred
                                with self.lock:
                                    self.state["transcript"].append(pred)
                    else:
                        candidate_word = None
                        candidate_streak = 0

                ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                with self.lock:
                    if ok:
                        self.latest_jpeg = buf.tobytes()
                    self.state.update(
                        {
                            "running": True,
                            "word": word,
                            "confirmed": confirmed,
                            "confidence": round(conf * 100.0, 1),
                            "streak": candidate_streak,
                            "required_streak": req_streak,
                            "buffer": len(sequence),
                            "fps": round(fps_smooth),
                        }
                    )

        cap.release()


worker = CameraWorker()
app = FastAPI(title="PSL Real-Time Translator (PyTorch)")
app.mount("/public", StaticFiles(directory=os.path.join(WEB_DIR, "public")), name="public")


@app.get("/")
def index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "index.html"))


@app.get("/styles.css")
def styles():
    return FileResponse(os.path.join(WEB_DIR, "styles.css"))


@app.post("/api/start")
def api_start(camera_index: int = 0):
    worker.start(camera_index, is_video_file=False)
    return {"ok": True}


@app.post("/api/upload_video")
async def api_upload_video(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename or "upload.mp4")[1] or ".mp4"
    tmp_dir = os.path.join(tempfile.gettempdir(), "psl_uploads")
    os.makedirs(tmp_dir, exist_ok=True)
    dest_path = os.path.join(tmp_dir, f"input_{int(time.time())}{suffix}")
    with open(dest_path, "wb") as out:
        shutil.copyfileobj(file.file, out)
    worker.start(dest_path, is_video_file=True)
    return {"ok": True, "filename": file.filename}


@app.post("/api/stop")
def api_stop():
    worker.stop()
    return {"ok": True}


@app.post("/api/clear")
def api_clear():
    worker.clear_transcript()
    return {"ok": True}


@app.post("/api/settings")
def api_settings(threshold: float = 0.70, required_streak: int = 5, show_landmarks: bool = True):
    worker.update_settings(threshold, required_streak, show_landmarks)
    return {"ok": True}


@app.get("/video_feed")
def video_feed():
    def gen():
        while True:
            with worker.lock:
                frame = worker.latest_jpeg
                running = worker.running
            if not running:
                break
            if frame:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                )
            time.sleep(0.03)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            with worker.lock:
                payload = dict(worker.state)
            await ws.send_text(json.dumps(payload))
            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
