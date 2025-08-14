import cv2
import numpy as np
import mediapipe as mp
import time
from collections import deque
import platform
from ultralytics import YOLO

# === CONFIG ===
EAR_THRESHOLD = 0.25
EAR_CONSEC_FRAMES = 15
HEAD_YAW_THRESHOLD = 20.0
LOOK_AWAY_TIME = 2.0

BEEP_FREQ = 2500
BEEP_DURATION = 800  # ms

# Cooldowns
COOLDOWN_DROWSY = 3.0
COOLDOWN_LOOKAWAY = 3.0
COOLDOWN_OBJECT = 3.0
COOLDOWN_PHONE = 3.0
COOLDOWN_EATING = 3.0

# Mouth motion thresholds
MOUTH_WINDOW = 20
MOUTH_STD_THRESHOLD = 2.0
EATING_MOUTH_WINDOW = 30
EATING_MOUTH_STD_THRESHOLD = 1.5
EATING_MIN_FRAMES = 100

# YOLO settings
YOLO_CONF = 0.5

# === Load YOLOv10 Model ===
model = YOLO("yolov10m.pt")  # Medium variant

# === Mediapipe setup ===
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# === Beep function ===
def beep():
    try:
        if platform.system() == "Windows":
            import winsound
            winsound.Beep(BEEP_FREQ, BEEP_DURATION)
        else:
            import os
            os.system(f'play -nq -t alsa synth {BEEP_DURATION/1000} sine {BEEP_FREQ}')
    except Exception as e:
        print(f"Beep failed: {e}")

# === Helper functions ===
def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C) if C != 0 else 0.0

def get_head_pose(landmarks, frame_size):
    try:
        model_points = np.array([
            (0.0, 0.0, 0.0),
            (0.0, -330.0, -65.0),
            (-225.0, 170.0, -135.0),
            (225.0, 170.0, -135.0),
            (-150.0, -150.0, -125.0),
            (150.0, -150.0, -125.0)
        ], dtype="double")

        image_points = np.array([
            landmarks[1],
            landmarks[152],
            landmarks[33],
            landmarks[263],
            landmarks[61],
            landmarks[291]
        ], dtype="double")

        h, w = frame_size
        focal_length = w
        center = (w / 2, h / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype="double")
        dist_coeffs = np.zeros((4, 1))

        success, rvec, tvec = cv2.solvePnP(
            model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not success:
            return 0.0, 0.0, 0.0

        rmat, _ = cv2.Rodrigues(rvec)
        pose_mat = cv2.hconcat((rmat, tvec))
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)
        pitch, yaw, roll = [float(x) for x in euler_angles]
        return pitch, yaw, roll
    except:
        return 0.0, 0.0, 0.0

# === State variables ===
blink_counter = 0
ear_history = deque(maxlen=5)

look_away_start = None
look_away_alerted = False

last_drowsy_alert = 0.0
last_lookaway_alert = 0.0
last_object_alert = 0.0
last_phone_alert = 0.0
last_eating_alert = 0.0

mouth_heights = deque(maxlen=MOUTH_WINDOW)
phone_presence = deque(maxlen=MOUTH_WINDOW)
eating_frames_with_motion = 0

# === Video capture ===
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Can't receive frame.")
        break
    t_now = time.time()

    # --- FACE LANDMARKS ---
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    face_results = face_mesh.process(rgb)

    have_face = False
    yaw = 0.0
    mouth_moved_recently = False

    if face_results.multi_face_landmarks:
        have_face = True
        pts = np.array([(lm.x * w, lm.y * h) for lm in face_results.multi_face_landmarks[0].landmark],
                       dtype=np.float64)

        # EAR
        left_eye = pts[[33, 160, 158, 133, 153, 144]]
        right_eye = pts[[362, 385, 387, 263, 373, 380]]
        ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
        ear_history.append(ear)
        smooth_ear = float(np.mean(ear_history))
        cv2.putText(frame, f"EAR: {smooth_ear:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        if smooth_ear < EAR_THRESHOLD:
            blink_counter += 1
            if blink_counter >= EAR_CONSEC_FRAMES and (t_now - last_drowsy_alert) > COOLDOWN_DROWSY:
                cv2.putText(frame, "DROWSINESS ALERT!", (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                beep()
                last_drowsy_alert = t_now
        else:
            blink_counter = 0

        # Head pose
        _, yaw, _ = get_head_pose(pts, (h, w))
        cv2.putText(frame, f"Yaw: {yaw:.1f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        if abs(yaw) > HEAD_YAW_THRESHOLD:
            if look_away_start is None:
                look_away_start = t_now
                look_away_alerted = False
            elif not look_away_alerted and (t_now - look_away_start) >= LOOK_AWAY_TIME \
                 and (t_now - last_lookaway_alert) > COOLDOWN_LOOKAWAY:
                cv2.putText(frame, "LOOKING AWAY!", (50, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                beep()
                last_lookaway_alert = t_now
                look_away_alerted = True
        else:
            look_away_start = None
            look_away_alerted = False

        # Mouth height
        top_bottom = np.linalg.norm(pts[13] - pts[14])
        mouth_heights.append(top_bottom)
        std_mouth = float(np.std(mouth_heights))
        if len(mouth_heights) >= EATING_MOUTH_WINDOW and std_mouth > EATING_MOUTH_STD_THRESHOLD:
            mouth_moved_recently = True

    # --- YOLOv10 OBJECT DETECTION ---
    results = model.predict(frame, conf=YOLO_CONF, verbose=False)

    phone_detected = False
    bottle_detected = False
    other_object_detected = False

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Ignore humans (class 0)
            if cls == 0:
                continue

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

            if cls == 67 and conf > 0.6:
                phone_detected = True
                cv2.putText(frame, "MOBILE PHONE", (x1, max(y1 - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            elif cls == 39 and conf > 0.4:
                bottle_detected = True
                cv2.putText(frame, "DRINKING OBJECT", (x1, max(y1 - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            else:
                other_object_detected = True
                cv2.putText(frame, "OBJECT DETECTED", (x1, max(y1 - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    if phone_detected and bottle_detected:
        phone_detected = False

    if (phone_detected or bottle_detected or other_object_detected) and (t_now - last_object_alert) > COOLDOWN_OBJECT:
        beep()
        last_object_alert = t_now

    phone_presence.append(1 if phone_detected else 0)

    if have_face and sum(phone_presence) >= 10 and len(mouth_heights) >= MOUTH_WINDOW:
        std_mouth = float(np.std(mouth_heights))
        if std_mouth > MOUTH_STD_THRESHOLD and (t_now - last_phone_alert) > COOLDOWN_PHONE:
            cv2.putText(frame, "TALKING ON PHONE!", (50, 250),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            beep()
            last_phone_alert = t_now
            mouth_heights.clear()
            phone_presence.clear()

    if have_face and not phone_detected and not bottle_detected:
        if mouth_moved_recently:
            eating_frames_with_motion += 1
        else:
            eating_frames_with_motion = 0

        if eating_frames_with_motion >= EATING_MIN_FRAMES and (t_now - last_eating_alert) > COOLDOWN_EATING:
            cv2.putText(frame, "CONTINUOUS EATING!", (50, 350),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            beep()
            last_eating_alert = t_now
            mouth_heights.clear()

    if not have_face:
        cv2.putText(frame, "No face detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 255), 2)

    cv2.imshow("Driver Distraction Alert", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()