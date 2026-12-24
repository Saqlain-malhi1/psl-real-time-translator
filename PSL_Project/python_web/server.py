import base64
import json
import os
import pickle
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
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


APP_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(APP_DIR, "assets")
MODEL_PATH = os.path.join(ASSETS_DIR, "sign_model.pth")
LABELS_PATH = os.path.join(ASSETS_DIR, "label_classes.pkl")

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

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


app = FastAPI(title="PSL Real-Time Translator (PyTorch)")
app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")


@app.get("/health")
def health():
    return {"status": "ok", "classes": len(CLASSES)}


@app.get("/")
def index():
    return FileResponse(os.path.join(APP_DIR, "index.html"))


@app.websocket("/ws/process")
async def ws_process(ws: WebSocket):
    await ws.accept()
    sequence = deque(maxlen=60)
    candidate_word = None
    candidate_streak = 0
    last_confirmed = None
    transcript = []
    threshold = 0.70
    required_streak = 5
    show_landmarks = True

    with mp_holistic.Holistic(
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    ) as holistic:
        try:
            while True:
                raw = await ws.receive_text()
                msg = json.loads(raw)

                msg_type = msg.get("type")
                if msg_type == "settings":
                    threshold = float(msg.get("threshold", threshold))
                    required_streak = int(msg.get("required_streak", required_streak))
                    show_landmarks = bool(msg.get("show_landmarks", show_landmarks))
                    continue
                if msg_type == "reset":
                    sequence.clear()
                    candidate_word = None
                    candidate_streak = 0
                    last_confirmed = None
                    continue
                if msg_type == "clear":
                    transcript.clear()
                    last_confirmed = None
                    await ws.send_text(json.dumps({"type": "cleared"}))
                    continue

                if msg_type != "frame":
                    continue

                b64_data = msg.get("data", "")
                if "," in b64_data:
                    b64_data = b64_data.split(",", 1)[1]
                jpg_bytes = base64.b64decode(b64_data)
                arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = holistic.process(rgb)
                rgb.flags.writeable = True
                image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

                if show_landmarks:
                    draw_styled_landmarks(image, results)

                sequence.append(extract_keypoints(results))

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
                            candidate_streak = min(required_streak, candidate_streak + 1)
                        else:
                            candidate_word = pred
                            candidate_streak = 1

                        if candidate_streak >= required_streak:
                            word = pred
                            confirmed = True
                            if pred != last_confirmed:
                                last_confirmed = pred
                                transcript.append(pred)
                    else:
                        candidate_word = None
                        candidate_streak = 0

                ok, out_buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                out_b64 = base64.b64encode(out_buf.tobytes()).decode("ascii") if ok else ""

                await ws.send_text(
                    json.dumps(
                        {
                            "type": "result",
                            "image": f"data:image/jpeg;base64,{out_b64}",
                            "word": word,
                            "confirmed": confirmed,
                            "confidence": round(conf * 100.0, 1),
                            "streak": candidate_streak,
                            "required_streak": required_streak,
                            "buffer": len(sequence),
                            "transcript": transcript,
                            "num_classes": len(CLASSES),
                        }
                    )
                )
        except WebSocketDisconnect:
            pass


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
