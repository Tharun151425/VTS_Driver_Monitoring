import time
import dlib
import cv2
import numpy as np
import threading
from picamera2 import Picamera2
from gpiozero import LED

# Initialize the LED on GPIO 17
led = LED(17)

# Initialize the camera using picamera2
picam2 = Picamera2()
picam2.preview_configuration.main.size = (640, 480)
picam2.preview_configuration.main.format = "RGB888"
picam2.configure("preview")
picam2.start()

# Load dlib face detector and shape predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

EYE_ASPECT_RATIO_THRESHOLD = 0.25
EYE_CONSECUTIVE_FRAMES = 10
MOUTH_THRESHOLD = 0.5

frame_counter = 0
drowsy_counter = 0
yawn_counter = 0

def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    A = np.linalg.norm(mouth[2] - mouth[10])
    B = np.linalg.norm(mouth[4] - mouth[8])
    return (A + B) / 2.0

def process_frame(frame):
    global drowsy_counter, yawn_counter

    alert_triggered = False  # Track if LED should be on

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)

    for face in faces:
        landmarks = predictor(gray, face)

        left_eye = np.array([(landmarks.part(i).x, landmarks.part(i).y) for i in range(36, 42)])
        right_eye = np.array([(landmarks.part(i).x, landmarks.part(i).y) for i in range(42, 48)])
        mouth = np.array([(landmarks.part(i).x, landmarks.part(i).y) for i in range(48, 60)])

        ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
        mar = mouth_aspect_ratio(mouth)

        # Drowsiness detection
        if ear < EYE_ASPECT_RATIO_THRESHOLD:
            drowsy_counter += 1
            if drowsy_counter >= EYE_CONSECUTIVE_FRAMES:
                cv2.putText(frame, "Drowsiness Detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                alert_triggered = True
        else:
            drowsy_counter = 0

        # Yawning detection
        if mar > MOUTH_THRESHOLD:
            yawn_counter += 1
            if yawn_counter >= EYE_CONSECUTIVE_FRAMES:
                cv2.putText(frame, "Yawning Detected", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                alert_triggered = True
        else:
            yawn_counter = 0

        # Draw landmarks
        for i in range(36, 48):
            cv2.circle(frame, (landmarks.part(i).x, landmarks.part(i).y), 2, (255, 0, 0), -1)
        for i in range(48, 60):
            cv2.circle(frame, (landmarks.part(i).x, landmarks.part(i).y), 2, (0, 255, 0), -1)

        cv2.rectangle(frame, (face.left(), face.top()), (face.right(), face.bottom()), (0, 255, 0), 2)

    # Control the LED based on alert condition
    if alert_triggered:
        led.on()
    else:
        led.off()

    cv2.imshow("Frame", frame)
    cv2.waitKey(1)

def capture_frames():
    global frame_counter
    while True:
        frame_counter += 1
        frame = picam2.capture_array()
        if frame_counter % 2 == 0:
            continue
        process_frame(frame)

# Start capture thread
capture_thread = threading.Thread(target=capture_frames)
capture_thread.daemon = True
capture_thread.start()

# Keep main thread alive
try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    led.off()
    print("Exiting...")
