# blind_assist_full_picamera2.py
"""
Blind assist program adapted for Raspberry Pi Camera Module via Picamera2.
Falls back to OpenCV VideoCapture if Picamera2 not available (useful for testing).
Keeps YOLO, CLIP, TTS, ultrasonic features from original script.
"""

from ultralytics import YOLO
import cv2
import pyttsx3
import threading
import queue
import time
import numpy as np

# Optional imports handled safely
try:
    import clip
    from PIL import Image
    import torch
    CLIP_AVAILABLE = True
except Exception:
    CLIP_AVAILABLE = False

# GPIO presence detection (for ultrasonic)
try:
    import RPi.GPIO as GPIO
    RPI_AVAILABLE = True
except Exception:
    RPI_AVAILABLE = False

# Picamera2 import
try:
    from picamera2 import Picamera2
    PICAMERA2_AVAILABLE = True
except Exception:
    PICAMERA2_AVAILABLE = False

# ---------------------------
# CONFIGURATION (edit here)
# ---------------------------
# If using Picamera2 set VIDEO_SOURCE = "picamera2", else numeric for cv2.VideoCapture
VIDEO_SOURCE = "picamera2"  # use "picamera2" for Pi Camera, or 0 for USB/webcam
MODEL_PATH = "yolo11s.pt"   # change to smaller model on Pi (e.g., yolo11n.pt) if needed
CONF_THRESH = 0.35
COOLDOWN = 2.0
MAX_SPEECH_QUEUE = 10
USE_CLIP = CLIP_AVAILABLE
USE_ULTRASONIC = False  # set True on Raspberry Pi if using sensors
ULTRASONIC_CONFIG = {"front": {"TRIG": 23, "ECHO": 24}}
DISTANCE_WARNING_THRESHOLD_CM = 70

LABEL_DESCRIPTIONS = {
    "person": "a person or human being",
    "dog": "a dog, probably a pet",
    "cat": "a cat, likely a pet",
    "car": "a car or vehicle",
    "chair": "a chair or piece of furniture",
    "bottle": "a bottle or container",
    "cell phone": "a mobile phone",
    "book": "a book"
}

# ---------------------------
# INITIAL SETUP
# ---------------------------
print("Loading YOLO model:", MODEL_PATH)
model = YOLO(MODEL_PATH)

# CLIP initialization (optional)
if USE_CLIP:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)
        SCENE_LABELS = ["indoor", "outdoor", "street", "kitchen", "office", "park", "classroom", "market"]
        text_tokens = clip.tokenize(SCENE_LABELS).to(device)
        print("CLIP loaded on", device)
    except Exception as e:
        print("CLIP load failed:", e)
        USE_CLIP = False

# TTS queue & worker
tts_engine = pyttsx3.init()
tts_engine.setProperty('rate', 170)
tts_q = queue.Queue()

def tts_worker():
    while True:
        text = tts_q.get()
        if text is None:
            break
        try:
            tts_engine.say(text)
            tts_engine.runAndWait()
        except Exception as e:
            print("TTS error:", e)
        finally:
            tts_q.task_done()

threading.Thread(target=tts_worker, daemon=True).start()

def speak(text):
    if tts_q.qsize() < MAX_SPEECH_QUEUE:
        tts_q.put(text)

# Ultrasonic setup (optional)
if USE_ULTRASONIC and RPI_AVAILABLE:
    import ultrasonic  # the ultrasonic.py in same folder
    inited = ultrasonic.init_ultrasonic(ULTRASONIC_CONFIG)
    if not inited:
        print("Ultrasonic init failed or running off-Pi.")

# cooldown tracker
last_spoken_time = {}

# CLIP helper
def clip_scene_guess(frame_bgr):
    if not USE_CLIP:
        return None
    try:
        # frame_bgr -> convert to PIL Image (RGB)
        img_pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        img_in = clip_preprocess(img_pil).unsqueeze(0).to(device)
        with torch.no_grad():
            img_feat = clip_model.encode_image(img_in)
            text_feat = clip_model.encode_text(text_tokens)
            sims = (img_feat @ text_feat.T).softmax(dim=-1).cpu().numpy()[0]
            best_idx = int(np.argmax(sims))
            return SCENE_LABELS[best_idx], float(sims[best_idx])
    except Exception as e:
        return None

# Setup camera
picam2 = None
cap = None
USE_PICAMERA2 = False

if VIDEO_SOURCE == "picamera2" and PICAMERA2_AVAILABLE:
    try:
        print("Initializing Picamera2...")
        picam2 = Picamera2()
        camera_config = picam2.create_preview_configuration({"size": (640, 480)})
        picam2.configure(camera_config)
        picam2.start()
        USE_PICAMERA2 = True
        print("Picamera2 started.")
    except Exception as e:
        print("Picamera2 startup failed:", e)
        USE_PICAMERA2 = False

# Fallback to OpenCV if Picamera2 not used
if not USE_PICAMERA2:
    if isinstance(VIDEO_SOURCE, int) or isinstance(VIDEO_SOURCE, str):
        print("Opening VideoCapture with source:", VIDEO_SOURCE)
        cap = cv2.VideoCapture(0 if VIDEO_SOURCE == "picamera2" else VIDEO_SOURCE)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            print("ERROR: Could not open video source. Check camera or VIDEO_SOURCE.")
            raise SystemExit(1)

print("Starting main loop. Press 'q' to quit.")

try:
    while True:
        start_time = time.time()

        if USE_PICAMERA2:
            # Picamera2 returns RGB arrays; convert to BGR for OpenCV code
            frame_rgb = picam2.capture_array()
            if frame_rgb is None:
                time.sleep(0.05)
                continue
            frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        else:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.05)
                continue

        proc = cv2.resize(frame, (640, 480))

        # Run YOLO with streaming; conf controls threshold
        results = model(proc, conf=CONF_THRESH, stream=True)

        detected_this_frame = []
        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                if conf < CONF_THRESH:
                    continue
                cls_idx = int(box.cls[0])
                label = model.names[cls_idx]
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                detected_this_frame.append((label, conf, (x1, y1, x2, y2)))

        # CLIP scene (optional)
        scene_guess = None
        scene_conf = None
        if USE_CLIP:
            sc = clip_scene_guess(proc)
            if sc:
                scene_guess, scene_conf = sc

        now = time.time()
        # Draw and prepare messages
        for (label, conf, (x1, y1, x2, y2)) in detected_this_frame:
            cv2.rectangle(proc, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(proc, f"{label} {conf:.2f}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            last_time = last_spoken_time.get(label, 0)
            if now - last_time < COOLDOWN:
                continue

            if conf >= 0.75:
                confidence_phrase = "I am quite sure this is"
            elif conf >= 0.45:
                confidence_phrase = "This might be"
            else:
                confidence_phrase = "Possibly"

            desc = LABEL_DESCRIPTIONS.get(label, "")
            desc_part = f". {desc}" if desc else ""

            msg = f"{confidence_phrase} {label}{desc_part}. Confidence {conf:.2f}"

            if scene_guess and scene_conf and scene_conf > 0.25:
                msg += f" Scene looks like {scene_guess}."

            if USE_ULTRASONIC and RPI_AVAILABLE:
                d = ultrasonic.read_distance_cm(ULTRASONIC_CONFIG["front"]["TRIG"],
                                                ULTRASONIC_CONFIG["front"]["ECHO"])
                if d is not None and d < DISTANCE_WARNING_THRESHOLD_CM:
                    msg += f" Warning: obstacle {int(d)} centimeters ahead."

            speak(msg)
            last_spoken_time[label] = now

        # Announce scene occasionally if nothing else
        if not detected_this_frame and scene_guess and now - last_spoken_time.get("scene", 0) > 8:
            if scene_conf > 0.35:
                speak(f"It appears you are in a {scene_guess}.")
                last_spoken_time["scene"] = now

        cv2.imshow("Blind Assist — YOLO + CLIP", proc)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # simple FPS throttle
        elapsed = time.time() - start_time
        if elapsed < 0.03:
            time.sleep(0.03 - elapsed)

finally:
    if picam2 and USE_PICAMERA2:
        try:
            picam2.stop()
        except Exception:
            pass
    if cap:
        cap.release()
    cv2.destroyAllWindows()
    # stop TTS
    tts_q.put(None)
    if USE_ULTRASONIC and RPI_AVAILABLE:
        ultrasonic.cleanup_ultrasonic()
