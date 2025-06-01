# Updated Driver Drowsiness Detection with Corrected LED Logic and Thresholds

import time
import numpy as np
import mediapipe as mp
from picamera2 import Picamera2
from gpiozero import LED
import signal

# Constants
EAR_THRESHOLD = 0.19
MAR_THRESHOLD = 1.50
YAWN_DURATION = 4.5
SLEEP_DURATION = 2.5
NOT_STRAIGHT_DURATION = 3.0
YELLOW_HOLD_TIME = 5.0
MIN_LED_ON_DURATION = 0.3  # seconds

# GPIO Pin Mapping
LED_GREEN = LED(17)
LED_YELLOW = LED(23)
LED_RED = LED(24)
LED_BLUE = LED(25)
LED_WHITE = LED(27)

# Mediapipe setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

# Eye and Mouth Landmarks
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
MOUTH_IDX = [13, 14, 269, 270, 267, 271]

# Timing trackers
last_report_time = 0
not_straight_start = None
last_face_detected = 0
white_led_blink = False

# Camera setup
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"format": 'RGB888', "size": (640, 480)}))
picam2.start()

# Graceful exit
running = True
def signal_handler(sig, frame):
    global running
    running = False
    LED_GREEN.off()
    LED_YELLOW.off()
    LED_RED.off()
    LED_BLUE.off()
    LED_WHITE.off()
    picam2.stop()
    print("\nSystem Stopped.")

signal.signal(signal.SIGINT, signal_handler)

# State trackers
eye_closed_start = None
mouth_open_start = None
yellow_active = False
yellow_timer_start = None
blue_active = False
not_straight_start = None
last_drowsy_time = 0
last_yawn_time = 0
last_led_on = {
    'green': 0,
    'yellow': 0,
    'red': 0,
    'blue': 0
}


def eye_aspect_ratio(landmarks, eye_indices):
    A = np.linalg.norm(landmarks[eye_indices[1]] - landmarks[eye_indices[5]])
    B = np.linalg.norm(landmarks[eye_indices[2]] - landmarks[eye_indices[4]])
    C = np.linalg.norm(landmarks[eye_indices[0]] - landmarks[eye_indices[3]])
    return (A + B) / (2.0 * C)


def mouth_aspect_ratio(landmarks):
    A = np.linalg.norm(landmarks[13] - landmarks[14])
    B = np.linalg.norm(landmarks[269] - landmarks[270])
    C = np.linalg.norm(landmarks[267] - landmarks[271])
    return (A + B) / (2.0 * C)


def get_direction(landmarks):
    left_eye = landmarks[33]
    right_eye = landmarks[263]
    nose_tip = landmarks[1]
    face_center_x = (left_eye[0] + right_eye[0]) / 2
    eye_dist = right_eye[0] - left_eye[0]
    yaw = (nose_tip[0] - face_center_x) / eye_dist * 60
    if abs(yaw) > 25:
        return "LEFT" if yaw < 0 else "RIGHT"
    return "STRAIGHT"


def detect_face_and_metrics(frame):
    h, w, _ = frame.shape
    results = face_mesh.process(frame)
    if not results.multi_face_landmarks:
        return None
    face_landmarks = results.multi_face_landmarks[0]
    landmarks = np.array([(int(p.x * w), int(p.y * h)) for p in face_landmarks.landmark])
    ear_left = eye_aspect_ratio(landmarks, LEFT_EYE_IDX)
    ear_right = eye_aspect_ratio(landmarks, RIGHT_EYE_IDX)
    ear = (ear_left + ear_right) / 2
    mar = mouth_aspect_ratio(landmarks)
    direction = get_direction(landmarks)
    return {
        'ear': ear,
        'mar': mar,
        'direction': direction,
        'face': True,
        'eyes_open': ear > EAR_THRESHOLD,
        'mouth_closed': mar < MAR_THRESHOLD
    }


def hold_led(led, name, now):
    if now - last_led_on[name] >= MIN_LED_ON_DURATION:
        led.off()
    else:
        led.on()

while running:
    frame = picam2.capture_array()
    rgb = frame[:, :, ::-1]
    now = time.time()

    metrics = detect_face_and_metrics(rgb)
    face_detected = bool(metrics)

    # === WHITE LED ===
    if face_detected and metrics['eyes_open'] and metrics['mouth_closed']:
        LED_WHITE.on()
    else:
        LED_WHITE.blink(on_time=0.3, off_time=0.3)

    # === BLUE LED ===
    if face_detected:
        if metrics['direction'] != 'STRAIGHT':
            if not_straight_start is None:
                not_straight_start = now
            elif now - not_straight_start >= NOT_STRAIGHT_DURATION:
                LED_BLUE.on()
                last_led_on['blue'] = now
        else:
            not_straight_start = None
            hold_led(LED_BLUE, 'blue', now)
    else:
        not_straight_start = None
        LED_BLUE.off()

    # === DROWSINESS AND YAWNING DETECTION ===
    drowsy = False
    yawning = False

    if face_detected:
        if not metrics['eyes_open']:
            if eye_closed_start is None:
                eye_closed_start = now
            elif now - eye_closed_start >= SLEEP_DURATION:
                drowsy = True
        else:
            eye_closed_start = None

        if not metrics['mouth_closed']:
            if mouth_open_start is None:
                mouth_open_start = now
            elif now - mouth_open_start >= YAWN_DURATION:
                yawning = True
        else:
            mouth_open_start = None

    # === LED LOGIC ===
    if face_detected:
        if (drowsy and now - last_drowsy_time <= YELLOW_HOLD_TIME) or (yawning and now - last_yawn_time <= YELLOW_HOLD_TIME):
            LED_RED.on()
            last_led_on['red'] = now
            LED_YELLOW.off()
            LED_GREEN.off()
        elif drowsy or yawning:
            LED_YELLOW.on()
            last_led_on['yellow'] = now
            LED_GREEN.off()
            LED_RED.off()
            if drowsy:
                last_drowsy_time = now
            if yawning:
                last_yawn_time = now
        else:
            hold_led(LED_YELLOW, 'yellow', now)
            hold_led(LED_RED, 'red', now)
            LED_GREEN.on()
            last_led_on['green'] = now
    else:
        hold_led(LED_YELLOW, 'yellow', now)
        hold_led(LED_RED, 'red', now)
        hold_led(LED_GREEN, 'green', now)

    # === LOGGING ===
    if now - last_report_time >= 1.0:
        print(f"[{time.strftime('%H:%M:%S')}] FACE: {face_detected} | DIR: {metrics['direction'] if metrics else 'NA'} | EAR: {metrics['ear']:.2f}" if metrics else "EAR: 0.00" + f" | MAR: {metrics['mar']:.2f}" if metrics else "MAR: 0.00" + f" | SLEEP: {drowsy} | YAWN: {yawning}")
        last_report_time = now

    time.sleep(0.05)
