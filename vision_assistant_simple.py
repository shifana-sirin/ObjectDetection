# vision_assistant_simple_picam.py
from ultralytics import YOLO
import cv2

MODEL = "yolo11s.pt"
USE_PICAMERA2 = False
try:
    from picamera2 import Picamera2
    USE_PICAMERA2 = True
except Exception:
    USE_PICAMERA2 = False

model = YOLO(MODEL)

if USE_PICAMERA2:
    picam2 = Picamera2()
    picam2.configure(picam2.create_preview_configuration({"size": (640,480)}))
    picam2.start()
else:
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        print("Cannot open video source")
        raise SystemExit(1)

while True:
    if USE_PICAMERA2:
        frame = picam2.capture_array()
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    else:
        ret, frame = cap.read()
        if not ret:
            break

    results = model(frame, conf=0.4)
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            name = model.names[cls]
            print("Detected:", name)

    cv2.imshow("test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

if USE_PICAMERA2:
    picam2.stop()
else:
    cap.release()
cv2.destroyAllWindows()
