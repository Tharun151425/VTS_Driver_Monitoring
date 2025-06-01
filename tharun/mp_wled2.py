import mediapipe as mp
import numpy as np
import time
from picamera2 import Picamera2
from gpiozero import LED
import threading
import signal
import sys

# GPIO LED setup
green_led = LED(17)
white_led = LED(27)
blue_led = LED(25)
yellow_led = LED(23)
red_led = LED(24)

# Constants
EAR_THRESHOLD = 0.19
MAR_THRESHOLD = 1.50
YAWN_DURATION = 4.5
SLEEP_DURATION = 2.5
NOT_STRAIGHT_DURATION = 3.0
YELLOW_HOLD_TIME = 5.0
MIN_LED_ON_DURATION = 0.3  # seconds

class FaceAnalyzer:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def calculate_ear(self, landmarks):
        left = [362, 385, 387, 263, 373, 380]
        right = [33, 160, 158, 133, 153, 144]
        def ear(points):
            A = np.linalg.norm(landmarks[points[1]] - landmarks[points[5]])
            B = np.linalg.norm(landmarks[2] - landmarks[4])
            C = np.linalg.norm(landmarks[0] - landmarks[3])
            return (A + B) / (2.0 * C)
        return (ear(left) + ear(right)) / 2.0

    def calculate_mar(self, landmarks):
        A = np.linalg.norm(landmarks[13] - landmarks[14])
        B = np.linalg.norm(landmarks[269] - landmarks[270])
        C = np.linalg.norm(landmarks[267] - landmarks[271])
        return (A + B) / (2.0 * C)

    def get_head_pose(self, landmarks):
        face_center = (landmarks[33][0] + landmarks[263][0]) / 2
        nose_x_offset = landmarks[1][0] - face_center
        eye_distance = abs(landmarks[263][0] - landmarks[33][0])
        yaw = (nose_x_offset / eye_distance) * 60
        return yaw

    def get_direction(self, yaw):
        if abs(yaw) > 25:
            return 'LEFT' if yaw < 0 else 'RIGHT'
        return 'STRAIGHT'

    def process_frame(self, frame):
        rgb = frame[:, :, ::-1]
        results = self.face_mesh.process(rgb)
        h, w, _ = frame.shape
        info = {'face_detected': False, 'ear': 0, 'mar': 0, 'direction': 'NO FACE', 'sleeping': False, 'yawning': False}
        if results.multi_face_landmarks:
            landmarks = np.array([(int(p.x * w), int(p.y * h)) for p in results.multi_face_landmarks[0].landmark])
            ear = self.calculate_ear(landmarks)
            mar = self.calculate_mar(landmarks)
            yaw = self.get_head_pose(landmarks)
            direction = self.get_direction(yaw)
            info.update({
                'face_detected': True,
                'ear': ear,
                'mar': mar,
                'direction': direction,
                'sleeping': ear < EAR_THRESHOLD,
                'yawning': mar > MAR_THRESHOLD
            })
        return info

class DrowsinessMonitor:
    def __init__(self):
        self.analyzer = FaceAnalyzer()
        self.picam2 = Picamera2()
        config = self.picam2.create_preview_configuration(
            main={"format": 'RGB888', "size": (640, 480)},
            controls={"FrameRate": 30}
        )
        self.picam2.configure(config)
        self.picam2.start()
        self.running = True
        self.last_log_time = time.time()
        self.last_face_detected_time = 0
        self.not_straight_start = None
        self.yellow_start = None
        self.red_start = None

    def update_leds(self, info):
        now = time.time()
        # White LED: blink or solid
        if info['face_detected']:
            white_led.on()
            self.last_face_detected_time = now
        elif int(now * 2) % 2 == 0:
            white_led.off()
        else:
            white_led.on()

        # Blue LED: not looking straight for > 3s, only if face detected
        if info['face_detected'] and info['direction'] != 'STRAIGHT':
            if self.not_straight_start is None:
                self.not_straight_start = now
            elif now - self.not_straight_start >= NOT_STRAIGHT_DURATION:
                blue_led.on()
        else:
            self.not_straight_start = None
            blue_led.off()

        # Yellow and Red logic
        sleep = info['sleeping']
        yawn = info['yawning']
        yellow_triggered = False

        if sleep or yawn:
            if self.yellow_start is None:
                self.yellow_start = now
                yellow_led.on()
                yellow_triggered = True
            elif now - self.yellow_start < YELLOW_HOLD_TIME:
                yellow_led.on()
                yellow_triggered = True
                if self.red_start is None and (sleep or yawn):
                    self.red_start = now
        else:
            if self.yellow_start and now - self.yellow_start < YELLOW_HOLD_TIME:
                yellow_led.on()
                yellow_triggered = True
            else:
                yellow_led.off()
                self.yellow_start = None

        # Red light control
        if self.red_start and now - self.red_start < MIN_LED_ON_DURATION:
            red_led.on()
            green_led.off()
        elif self.yellow_start and self.red_start and now - self.red_start < YELLOW_HOLD_TIME:
            red_led.on()
            green_led.off()
        else:
            red_led.off()
            self.red_start = None
            if not yellow_triggered:
                green_led.on()
            else:
                green_led.off()

    def log_status(self, info):
        print(f"[{time.strftime('%H:%M:%S')}] FACE: {'YES' if info['face_detected'] else 'NO'} | "
              f"DIR: {info['direction']} | EAR: {info['ear']:.2f} | MAR: {info['mar']:.2f} | "
              f"SLEEP: {info['sleeping']} | YAWN: {info['yawning']}")

    def run(self):
        try:
            while self.running:
                frame = self.picam2.capture_array()
                info = self.analyzer.process_frame(frame)
                self.update_leds(info)
                now = time.time()
                if now - self.last_log_time >= 1:
                    self.log_status(info)
                    self.last_log_time = now
        finally:
            self.cleanup()

    def cleanup(self):
        self.running = False
        self.picam2.stop()
        for led in [green_led, white_led, blue_led, yellow_led, red_led]:
            led.off()


def signal_handler(sig, frame):
    print("\nExiting safely...")
    monitor.cleanup()
    sys.exit(0)

if __name__ == '__main__':
    signal.signal(signal.SIGINT, signal_handler)
    monitor = DrowsinessMonitor()
    monitor.run()