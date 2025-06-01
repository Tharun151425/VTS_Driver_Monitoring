import mediapipe as mp
import numpy as np
import time
from picamera2 import Picamera2
from PIL import Image, ImageDraw, ImageFont, ImageTk
from gpiozero import LED
import threading
import tkinter as tk

# Initialize LED on GPIO 17
led = LED(17)

class FaceAnalyzer:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        self.RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        self.MOUTH = [61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318]
        self.EAR_THRESHOLD = 0.21
        self.MAR_THRESHOLD = 0.6
        self.CONSECUTIVE_FRAMES = 20
        self.ear_counter = 0
        self.mar_counter = 0

    def calculate_ear(self, landmarks):
        def eye_aspect_ratio(eye_points):
            A = np.linalg.norm(landmarks[eye_points[1]] - landmarks[eye_points[5]])
            B = np.linalg.norm(landmarks[eye_points[2]] - landmarks[eye_points[4]])
            C = np.linalg.norm(landmarks[eye_points[0]] - landmarks[eye_points[3]])
            return (A + B) / (2.0 * C)
        left_eye_points = [362, 385, 387, 263, 373, 380]
        right_eye_points = [33, 160, 158, 133, 153, 144]
        left_ear = eye_aspect_ratio(left_eye_points)
        right_ear = eye_aspect_ratio(right_eye_points)
        return (left_ear + right_ear) / 2.0

    def calculate_mar(self, landmarks):
        mouth_points = [13, 14, 269, 270, 267, 271]
        A = np.linalg.norm(landmarks[13] - landmarks[14])
        B = np.linalg.norm(landmarks[269] - landmarks[270])
        C = np.linalg.norm(landmarks[267] - landmarks[271])
        return (A + B) / (2.0 * C)

    def get_head_pose(self, landmarks, img_w, img_h):
        nose_tip = landmarks[1]
        chin = landmarks[152]
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        left_mouth = landmarks[61]
        right_mouth = landmarks[291]
        forehead = landmarks[10]
        face_center_x = (left_eye[0] + right_eye[0]) // 2
        face_center_y = (left_eye[1] + right_eye[1]) // 2
        eye_distance = abs(right_eye[0] - left_eye[0])
        if eye_distance == 0:
            return 0, 0, 0
        nose_x_offset = nose_tip[0] - face_center_x
        yaw = (nose_x_offset / eye_distance) * 60
        nose_y_offset = nose_tip[1] - face_center_y
        pitch_from_nose = -(nose_y_offset / eye_distance) * 45
        chin_eye_distance = chin[1] - face_center_y
        normal_chin_eye_ratio = 1.0
        current_ratio = chin_eye_distance / eye_distance if eye_distance > 0 else 1.0
        pitch_from_ratio = (current_ratio - normal_chin_eye_ratio) * 30
        forehead_eye_distance = face_center_y - forehead[1]
        forehead_ratio = forehead_eye_distance / eye_distance if eye_distance > 0 else 0.5
        pitch = (pitch_from_nose * 0.6 + pitch_from_ratio * 0.4)
        if forehead_ratio > 0.8:
            pitch -= 10
        elif forehead_ratio < 0.3:
            pitch += 10
        return pitch, yaw, 0

    def get_direction(self, pitch, yaw, roll):
        pitch_up_threshold = -1.5
        pitch_down_threshold = -11
        yaw_threshold = 25
        if pitch < pitch_down_threshold:
            return "DOWN"
        elif pitch > pitch_up_threshold:
            return "UP"
        elif abs(yaw) > yaw_threshold:
            if yaw > yaw_threshold:
                return "RIGHT"
            elif yaw < -yaw_threshold:
                return "LEFT"
        return "STRAIGHT"

    def process_frame(self, frame):
        rgb_frame = frame[:, :, ::-1]
        results = self.face_mesh.process(rgb_frame)
        h, w, _ = frame.shape
        info = {
            'direction': 'NO FACE',
            'yaw': 0,
            'pitch': 0,
            'ear': 0,
            'mar': 0,
            'sleeping': False,
            'yawning': False
        }
        # --- MULTI-FACE: select rightmost face (driver) ---
        best_face = None
        best_x = -1
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                landmarks = np.array([(int(point.x * w), int(point.y * h)) 
                                    for point in face_landmarks.landmark])
                # Use center x of face (nose tip)
                face_x = landmarks[1][0]
                if face_x > best_x:
                    best_x = face_x
                    best_face = landmarks
        if best_face is not None:
            landmarks = best_face
            ear = self.calculate_ear(landmarks)
            mar = self.calculate_mar(landmarks)
            pitch, yaw, roll = self.get_head_pose(landmarks, w, h)
            direction = self.get_direction(pitch, yaw, roll)
            # --- EYES CLOSED DETECTION ---
            sleeping = False
            if ear < self.EAR_THRESHOLD:
                self.ear_counter += 1
                if self.ear_counter >= self.CONSECUTIVE_FRAMES:
                    sleeping = True
            else:
                self.ear_counter = 0
            # --- YAWNING: require mouth wide open AND eyes closed or nearly closed ---
            yawning = False
            MAR_STRONG_THRESHOLD = 0.8  # Only wide open mouth
            EAR_YAWN_THRESHOLD = 0.23   # Eyes must be closed or nearly closed
            if mar > MAR_STRONG_THRESHOLD and ear < EAR_YAWN_THRESHOLD:
                self.mar_counter += 1
                if self.mar_counter >= 3:  # Short burst for yawn
                    yawning = True
            else:
                self.mar_counter = 0
            info = {
                'direction': direction,
                'yaw': yaw,
                'pitch': pitch,
                'ear': ear,
                'mar': mar,
                'sleeping': sleeping,
                'yawning': yawning
            }
        return info

def draw_overlay(frame, info, fps):
    pil_image = Image.fromarray(frame[:, :, ::-1])
    draw = ImageDraw.Draw(pil_image)
    try:
        font_large = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        font_medium = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 10)
    except:
        font_large = ImageFont.load_default()
        font_medium = ImageFont.load_default()
        font_small = ImageFont.load_default()
    draw.text((10, 30), f"Direction: {info['direction']}", fill=(0, 255, 0), font=font_large)
    if info['pitch'] < -11:
        pitch_color = (0, 0, 255)
        pitch_status = "DOWN"
    elif info['pitch'] > -1.5:
        pitch_color = (255, 0, 0)
        pitch_status = "UP"
    else:
        pitch_color = (0, 255, 0)
        pitch_status = "STRAIGHT"
    yaw_color = (0, 255, 0) if abs(info['yaw']) <= 25 else (0, 0, 255)
    yaw_status = "LEFT" if info['yaw'] < -25 else "RIGHT" if info['yaw'] > 25 else "STRAIGHT"
    draw.text((10, 60), f"Yaw: {info['yaw']:.1f}° ({yaw_status})", fill=yaw_color, font=font_medium)
    draw.text((10, 85), f"Pitch: {info['pitch']:.1f}° ({pitch_status})", fill=pitch_color, font=font_medium)
    draw.text((10, 110), "Pitch: UP>-1.5, STRAIGHT(-11 to -1.5), DOWN<-11", fill=(255, 255, 255), font=font_small)
    draw.text((10, 135), f"EAR: {info['ear']:.2f}", fill=(255, 0, 0), font=font_medium)
    draw.text((10, 160), f"MAR: {info['mar']:.2f}", fill=(255, 0, 0), font=font_medium)
    if info['sleeping']:
        draw.text((10, 190), "SLEEPING!", fill=(0, 0, 255), font=font_large)
        print("SLEEPING!")
    if info['yawning']:
        draw.text((10, 220), "YAWNING!", fill=(0, 165, 255), font=font_large)
        print("YAWNING!")
    # FPS on top right
    w, h = pil_image.size
    draw.text((w - 120, 10), f"FPS: {fps:.1f}", fill=(255, 255, 0), font=font_large)
    return np.array(pil_image)[:, :, ::-1]

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Direction & Drowsiness Detection (Raspberry Pi 5)")
        self.label = tk.Label(root)
        self.label.pack()
        self.analyzer = FaceAnalyzer()
        self.picam2 = Picamera2()
        config = self.picam2.create_preview_configuration(
            main={"format": 'RGB888', "size": (640, 480)},
            controls={"FrameRate": 30}
        )
        self.picam2.configure(config)
        self.picam2.start()
        self.running = True
        self.last_frame_time = time.time()
        self.fps = 0
        self.info = {
            'direction': 'NO FACE',
            'yaw': 0,
            'pitch': 0,
            'ear': 0,
            'mar': 0,
            'sleeping': False,
            'yawning': False
        }
        self.update_thread = threading.Thread(target=self.update_loop, daemon=True)
        self.update_thread.start()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def update_loop(self):
        while self.running:
            frame = self.picam2.capture_array()
            frame = frame[:, :, ::-1]
            start = time.time()
            info = self.analyzer.process_frame(frame)
            # LED control (non-blocking)
            if info['sleeping'] or info['yawning']:
                led.on()
            else:
                led.off()
            end = time.time()
            self.fps = 1.0 / (end - self.last_frame_time) if self.last_frame_time != 0 else 0
            self.last_frame_time = end
            overlay = draw_overlay(frame, info, self.fps)
            self.info = info
            # Convert for Tkinter
            img = Image.fromarray(overlay[:, :, ::-1])
            imgtk = ImageTk.PhotoImage(image=img)
            # UI update must be in main thread
            self.root.after(0, self.update_gui, imgtk)

    def update_gui(self, imgtk):
        self.label.imgtk = imgtk
        self.label.configure(image=imgtk)

    def on_close(self):
        self.running = False
        self.picam2.stop()
        led.off()
        self.root.destroy()

def main():
    root = tk.Tk()
    app = App(root)
    root.mainloop()

if __name__ == "__main__":
    main()
