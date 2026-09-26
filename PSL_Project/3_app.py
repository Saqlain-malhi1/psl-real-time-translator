import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
import os
import pickle

st.set_page_config(page_title="PSL Real-Time Translator", layout="wide")

# Define LSTM Model Architecture (Must match training script exactly)
class SignLanguageLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(SignLanguageLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = out[:, -1, :]
        out = self.fc(out)
        return out

# Load MediaPipe
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # COLOR CONVERSION BGR 2 RGB
    image.flags.writeable = False                  # Image is no longer writeable
    results = model.process(image)                 # Make prediction
    image.flags.writeable = True                   # Image is now writeable 
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) # COLOR COVERSION RGB 2 BGR
    return image, results

def draw_styled_landmarks(image, results):
    # Draw pose connections
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                             mp_drawing.DrawingSpec(color=(80,22,10), thickness=2, circle_radius=4), 
                             mp_drawing.DrawingSpec(color=(80,44,121), thickness=2, circle_radius=2)
                             ) 
    # Draw left hand connections
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
                             mp_drawing.DrawingSpec(color=(121,22,76), thickness=2, circle_radius=4), 
                             mp_drawing.DrawingSpec(color=(121,44,250), thickness=2, circle_radius=2)
                             ) 
    # Draw right hand connections  
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
                             mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=4), 
                             mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
                             )

def extract_keypoints(results):
    # Extracts exactly 126 features: (21*3) + (21*3) for left and right hands
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([lh, rh])

# --- Streamlit UI ---

st.title("Sign Language Real-Time Recognition 🤟")
st.markdown("This application uses your webcam and a PyTorch LSTM to classify 70+ Pakistan Sign Language signs in real-time.")

# Load paths
base_dir = r"c:\Users\SM Trader\Downloads\archive (1)\PSL_Project"
model_path = os.path.join(base_dir, 'models', 'sign_model.pth')
labels_path = os.path.join(base_dir, 'processed_data', 'label_classes.pkl')

@st.cache_resource
def load_model_and_labels():
    if not os.path.exists(model_path):
        return None, None
    
    # Load labels
    with open(labels_path, 'rb') as f:
        classes = pickle.load(f)
        
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(model_path, map_location=device)
    
    model = SignLanguageLSTM(checkpoint['input_size'], checkpoint['hidden_size'], 
                             checkpoint['num_layers'], checkpoint['num_classes']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    
    return model, classes, device

model, classes, device = load_model_and_labels()

if model is None:
    st.warning("⚠️ Model not found! Please run `1_prepare_data.py` and `2_train_model.py` first to generate the model.")
else:
    st.success(f"✅ Model loaded successfully! Recognizing {len(classes)} signs.")
    
    start_webcam = st.button("Start / Stop Webcam")
    
    FRAME_WINDOW = st.image([])
    pred_placeholder = st.empty()
    
    if start_webcam:
        cap = cv2.VideoCapture(0)
        
        sequence = []
        sentence = []
        predictions = []
        threshold = 0.5
        
        with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    st.error("Failed to read webcam")
                    break
                    
                # Process the frame with mediapipe
                image, results = mediapipe_detection(frame, holistic)
                draw_styled_landmarks(image, results)
                
                # Extract keypoints
                keypoints = extract_keypoints(results)
                sequence.append(keypoints)
                sequence = sequence[-60:] # Keep only the last 60 frames
                
                if len(sequence) == 60:
                    # Predict
                    input_tensor = torch.tensor(np.expand_dims(sequence, axis=0), dtype=torch.float32).to(device)
                    with torch.no_grad():
                        res = model(input_tensor)
                        probs = torch.softmax(res, dim=1)
                        predicted_class_idx = torch.argmax(probs).item()
                        confidence = probs[0][predicted_class_idx].item()
                        
                    if confidence > threshold:
                        predicted_sign = classes[predicted_class_idx]
                        pred_placeholder.markdown(f"<h2 style='text-align: center; color: #4CAF50;'>Prediction: {predicted_sign} ({confidence*100:.1f}%)</h2>", unsafe_allow_html=True)
                    else:
                        pred_placeholder.markdown(f"<h2 style='text-align: center; color: #FF9800;'>Prediction: ...</h2>", unsafe_allow_html=True)
                
                # Render to streamlit (Convert BGR to RGB for st.image)
                FRAME_WINDOW.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                
        cap.release()
