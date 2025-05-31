from picamera2 import Picamera2
import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist
from gpiozero import LED
import time
import os

# Initialize LED on GPIO 17
led = LED(17)

# Initialize PiCamera2
picam2 = Picamera2()
picam2.preview_configuration.main.size = (640, 480)
picam2.preview_configuration.main.format = "BGR888"
picam2.configure("preview")
picam2.start()
time.sleep(1)

# Load dlib models
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# EAR / MAR calculations
def eye_aspect_ratio(eye):
    return (dist.euclidean(eye[1], eye[5]) + dist.euclidean(eye[2], eye[4])) / (2.0 * dist.euclidean(eye[0], eye[3]))

def mouth_aspect_ratio(mouth):
    return (dist.euclidean(mouth[2], mouth[10]) + dist.euclidean(mouth[4], mouth[8])) / (2.0 * dist.euclidean(mouth[0], mouth[6]))

# Head pose helpers
def get_head_pose(shape):
    model_points = np.array([
        (0.0, 0.0, 0.0), (0.0, -330.0, -65.0), (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0), (-150.0, -150.0, -125.0), (150.0, -150.0, -125.0)
    ])
    image_points = np.array([
        shape[30], shape[8], shape[36], shape[45], shape[48], shape[54]
    ], dtype="double")
    camera_matrix = np.array([[640, 0, 320], [0, 640, 240], [0, 0, 1]], dtype="double")
    dist_coeffs = np.zeros((4, 1))
    success, rotation_vector, _ = cv2.solvePnP(model_points, image_points, camera_matrix, dist_coeffs)
    return rotation_vector

def get_head_pose_angles(rotation_vector):
    rot_mat, _ = cv2.Rodrigues(rotation_vector)
    pitch = np.arctan2(rot_mat[2, 1], rot_mat[2, 2])
    yaw = np.arctan2(-rot_mat[2, 0], np.sqrt(rot_mat[2, 1]**2 + rot_mat[2, 2]**2))
    roll = np.arctan2(rot_mat[1, 0], rot_mat[0, 0])
    return np.degrees(yaw), np.degrees(pitch), np.degrees(roll)

# Alert state flags
drowsy_alerted = False
yawn_alerted = False
head_alerted = False

try:
    while True:
        frame = picam2.capture_array()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray)

        alert = False
        looking = False

        for face in faces:
            shape = predictor(gray, face)
            shape_np = np.array([[p.x, p.y] for p in shape.parts()])

            # EAR check
            left_eye = shape_np[36:42]
            right_eye = shape_np[42:48]
            ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
            if ear < 0.2:
                alert = True
                if not drowsy_alerted:
                    print("Eyes close")
                    os.system('espeak "Wake up! Wake up!" &')
                    drowsy_alerted = True
            else:
                drowsy_alerted = False

            # MAR check
            mouth = shape_np[48:60]
            mar = mouth_aspect_ratio(mouth)
            if mar > 0.7:
                alert = True
                if not yawn_alerted:
                    print("Yawning")
                    os.system('espeak "Stop yawning!" &')
                    yawn_alerted = True
            else:
                yawn_alerted = False

            # Head pose
            rotation_vector = get_head_pose(shape_np)
            yaw, pitch, roll = get_head_pose_angles(rotation_vector)
            if abs(yaw) > 15:
                looking = True
                if not head_alerted:
                    print("Not looking forward")
                    os.system('espeak "Look forward!" &')
                    head_alerted = True
            else:
                head_alerted = False

        # LED control
        if alert:
            led.on()
        else:
            led.off()

except KeyboardInterrupt:
    print("Exiting...")

finally:
    led.off()
