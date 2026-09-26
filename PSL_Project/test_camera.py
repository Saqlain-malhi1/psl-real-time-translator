import cv2

print("Testing cameras...")
for i in range(3):
    cap = cv2.VideoCapture(i)
    if cap is None or not cap.isOpened():
        print(f"Camera index {i}: Failed to open")
    else:
        ret, frame = cap.read()
        if not ret:
            print(f"Camera index {i}: Opened but failed to read frame")
        else:
            print(f"Camera index {i}: Success! Resolution: {frame.shape}")
        cap.release()
