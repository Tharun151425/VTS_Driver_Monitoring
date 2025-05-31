import mediapipe as mp
import numpy as np
import time
from picamera2 import Picamera2
from PIL import Image, ImageDraw, ImageFont
from gpiozero import LED

# Initialize LED on GPIO 17
led = LED(17)

class FaceAnalyzer:
    def __init__(self):
        # Initialize MediaPipe Face Mesh - EXACT SAME AS ORIGINAL
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Eye landmarks for EAR calculation - EXACT SAME AS ORIGINAL
        self.LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        self.RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        
        # Mouth landmarks for MAR calculation - EXACT SAME AS ORIGINAL
        self.MOUTH = [61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318]
        
        # Thresholds - EXACT SAME AS ORIGINAL
        self.EAR_THRESHOLD = 0.21
        self.MAR_THRESHOLD = 0.6
        self.CONSECUTIVE_FRAMES = 20
        
        # Counters - EXACT SAME AS ORIGINAL
        self.ear_counter = 0
        self.mar_counter = 0
        
    def calculate_ear(self, landmarks):
        """Calculate Eye Aspect Ratio - EXACT SAME AS ORIGINAL"""
        def eye_aspect_ratio(eye_points):
            # Vertical distances
            A = np.linalg.norm(landmarks[eye_points[1]] - landmarks[eye_points[5]])
            B = np.linalg.norm(landmarks[eye_points[2]] - landmarks[eye_points[4]])
            # Horizontal distance
            C = np.linalg.norm(landmarks[eye_points[0]] - landmarks[eye_points[3]])
            return (A + B) / (2.0 * C)
        
        # Simplified eye points (6 key points per eye)
        left_eye_points = [362, 385, 387, 263, 373, 380]
        right_eye_points = [33, 160, 158, 133, 153, 144]
        
        left_ear = eye_aspect_ratio(left_eye_points)
        right_ear = eye_aspect_ratio(right_eye_points)
        
        return (left_ear + right_ear) / 2.0
    
    def calculate_mar(self, landmarks):
        """Calculate Mouth Aspect Ratio - EXACT SAME AS ORIGINAL"""
        # Key mouth points for yawn detection
        mouth_points = [13, 14, 269, 270, 267, 271]  # Top, bottom, left, right mouth points
        
        # Vertical distances
        A = np.linalg.norm(landmarks[13] - landmarks[14])  # Top to bottom
        B = np.linalg.norm(landmarks[269] - landmarks[270])  # Inner mouth height
        # Horizontal distance
        C = np.linalg.norm(landmarks[267] - landmarks[271])  # Left to right
        
        return (A + B) / (2.0 * C)
    
    def get_head_pose(self, landmarks, img_w, img_h):
        """Estimate head pose using camera as reference point - EXACT SAME AS ORIGINAL"""
        # Key facial landmarks
        nose_tip = landmarks[1]
        chin = landmarks[152]
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        left_mouth = landmarks[61]
        right_mouth = landmarks[291]
        forehead = landmarks[10]  # Forehead point
        
        # Calculate face center (eye line)
        face_center_x = (left_eye[0] + right_eye[0]) // 2
        face_center_y = (left_eye[1] + right_eye[1]) // 2
        
        # Eye distance for normalization
        eye_distance = abs(right_eye[0] - left_eye[0])
        if eye_distance == 0:
            return 0, 0, 0
        
        # YAW calculation (left/right from camera perspective)
        # When face turns left, nose moves left relative to eye center
        # When face turns right, nose moves right relative to eye center
        nose_x_offset = nose_tip[0] - face_center_x
        yaw = (nose_x_offset / eye_distance) * 60  # Scale to degrees
        
        # PITCH calculation (up/down from camera perspective)
        # When looking up: nose moves up relative to eye line, chin-to-eye distance increases
        # When looking down: nose moves down, chin gets closer to eye line
        
        # Method 1: Nose position relative to eye line
        nose_y_offset = nose_tip[1] - face_center_y
        pitch_from_nose = -(nose_y_offset / eye_distance) * 45  # Negative because Y increases downward
        
        # Method 2: Face proportions (chin to eye distance)
        chin_eye_distance = chin[1] - face_center_y
        normal_chin_eye_ratio = 1.0  # Baseline ratio when looking straight
        current_ratio = chin_eye_distance / eye_distance if eye_distance > 0 else 1.0
        
        # When looking down, chin appears closer to eyes (smaller ratio)
        # When looking up, chin appears farther from eyes (larger ratio)
        pitch_from_ratio = (current_ratio - normal_chin_eye_ratio) * 30
        
        # Method 3: Forehead visibility
        forehead_eye_distance = face_center_y - forehead[1]
        forehead_ratio = forehead_eye_distance / eye_distance if eye_distance > 0 else 0.5
        
        # Combine methods for robust pitch estimation
        pitch = (pitch_from_nose * 0.6 + pitch_from_ratio * 0.4)
        
        # Additional calibration: if forehead is very visible, likely looking down
        if forehead_ratio > 0.8:
            pitch -= 10
        elif forehead_ratio < 0.3:
            pitch += 10
        
        return pitch, yaw, 0
    
    def get_direction(self, pitch, yaw, roll):
        """Determine face direction using tested pitch thresholds - EXACT SAME AS ORIGINAL"""
        # Use your tested pitch values
        pitch_up_threshold = -1.5    # Greater than -1.5 = looking UP
        pitch_down_threshold = -11   # Less than -11 = looking DOWN
        
        # Yaw threshold for left/right (keeping original logic)
        yaw_threshold = 25
        
        # Check pitch first (up/down) using your tested values
        if pitch < pitch_down_threshold:  # Less than -11
            return "DOWN"
        elif pitch > pitch_up_threshold:  # Greater than -1.5
            return "UP"
        
        # Check yaw (left/right) only if not looking up/down
        elif abs(yaw) > yaw_threshold:
            if yaw > yaw_threshold:
                return "RIGHT"
            elif yaw < -yaw_threshold:
                return "LEFT"
        
        # If within all thresholds, looking straight
        return "STRAIGHT"
    
    def process_frame(self, frame):
        """Process single frame - MODIFIED FOR PIL DISPLAY"""
        # Convert BGR to RGB for MediaPipe
        rgb_frame = frame[:, :, ::-1]  # BGR to RGB conversion
        results = self.face_mesh.process(rgb_frame)
        
        h, w, _ = frame.shape
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Convert landmarks to numpy array - EXACT SAME AS ORIGINAL
                landmarks = np.array([(int(point.x * w), int(point.y * h)) 
                                    for point in face_landmarks.landmark])
                
                # Calculate EAR and MAR - EXACT SAME AS ORIGINAL
                ear = self.calculate_ear(landmarks)
                mar = self.calculate_mar(landmarks)
                
                # Get head pose - EXACT SAME AS ORIGINAL
                pitch, yaw, roll = self.get_head_pose(landmarks, w, h)
                direction = self.get_direction(pitch, yaw, roll)
                
                # Check for drowsiness - EXACT SAME AS ORIGINAL
                sleeping = False
                yawning = False
                
                if ear < self.EAR_THRESHOLD:
                    self.ear_counter += 1
                    if self.ear_counter >= self.CONSECUTIVE_FRAMES:
                        sleeping = True
                else:
                    self.ear_counter = 0
                
                if mar > self.MAR_THRESHOLD:
                    self.mar_counter += 1
                    if self.mar_counter >= 5:  # Shorter threshold for yawning
                        yawning = True
                else:
                    self.mar_counter = 0
                
                # ONLY CHANGE: Use PIL for drawing instead of cv2.putText
                frame = self.draw_info_with_pil(frame, direction, yaw, pitch, ear, mar, sleeping, yawning)
        
        return frame
    
    def draw_info_with_pil(self, frame, direction, yaw, pitch, ear, mar, sleeping, yawning):
        """Draw information using PIL instead of cv2.putText"""
        # Convert BGR frame to PIL Image (RGB)
        pil_image = Image.fromarray(frame[:, :, ::-1])
        draw = ImageDraw.Draw(pil_image)
        
        # Try to load fonts, fallback to default
        try:
            font_large = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
            font_medium = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
            font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 10)
        except:
            font_large = ImageFont.load_default()
            font_medium = ImageFont.load_default()
            font_small = ImageFont.load_default()
        
        # Draw info with your tested thresholds - EXACT SAME CONTENT AS ORIGINAL
        draw.text((10, 30), f"Direction: {direction}", fill=(0, 255, 0), font=font_large)
        if direction != 'STRAIGHT':
            print(f"Looking : {direction}")
        
        # Color code based on your tested ranges - EXACT SAME LOGIC AS ORIGINAL
        # Pitch: UP if > -1.5, DOWN if < -11, STRAIGHT if between -11 and -1.5
        if pitch < -11:
            pitch_color = (0, 0, 255)  # Red for DOWN
            pitch_status = "DOWN"
        elif pitch > -1.5:
            pitch_color = (255, 0, 0)  # Blue for UP  
            pitch_status = "UP"
        else:
            pitch_color = (0, 255, 0)  # Green for STRAIGHT
            pitch_status = "STRAIGHT"
        
        # Yaw: LEFT/RIGHT if > 25, STRAIGHT otherwise - EXACT SAME LOGIC AS ORIGINAL
        yaw_color = (0, 255, 0) if abs(yaw) <= 25 else (0, 0, 255)
        yaw_status = "LEFT" if yaw < -25 else "RIGHT" if yaw > 25 else "STRAIGHT"
        
        draw.text((10, 60), f"Yaw: {yaw:.1f}° ({yaw_status})", fill=yaw_color, font=font_medium)
        draw.text((10, 85), f"Pitch: {pitch:.1f}° ({pitch_status})", fill=pitch_color, font=font_medium)
        
        # Show your tested thresholds - EXACT SAME AS ORIGINAL
        draw.text((10, 110), "Pitch: UP>-1.5, STRAIGHT(-11 to -1.5), DOWN<-11", fill=(255, 255, 255), font=font_small)
        
        draw.text((10, 135), f"EAR: {ear:.2f}", fill=(255, 0, 0), font=font_medium)
        draw.text((10, 160), f"MAR: {mar:.2f}", fill=(255, 0, 0), font=font_medium)
        
        if sleeping:
            draw.text((10, 190), "SLEEPING!", fill=(0, 0, 255), font=font_large)
            led.on()
            time.sleep(0.2)
        
        if yawning:
            led.on()
            time.sleep(0.2)
            draw.text((10, 220), "YAWNING!", fill=(0, 165, 255), font=font_large)
        led.off()
        # Convert back to BGR numpy array
        return np.array(pil_image)[:, :, ::-1]

def main():
    # Initialize face analyzer - EXACT SAME AS ORIGINAL
    analyzer = FaceAnalyzer()
    
    # Initialize PiCamera2 (ONLY CHANGE FROM ORIGINAL)
    picam2 = Picamera2()
    
    # Configure camera for 640x480 resolution - SAME RESOLUTION AS ORIGINAL
    config = picam2.create_preview_configuration(
        main={"format": 'RGB888', "size": (640, 480)},
        controls={"FrameRate": 30}
    )
    picam2.configure(config)
    
    # Start camera
    picam2.start()
    
    # For FPS calculation - EXACT SAME AS ORIGINAL
    prev_time = 0
    
    print("Face Direction and Drowsiness Detection Started on Raspberry Pi 5")
    print("Press Ctrl+C to quit")
    
    try:
        while True:
            # Capture frame from PiCamera2 (ONLY CHANGE)
            frame = picam2.capture_array()
            
            # Convert RGB to BGR for consistency with original OpenCV format
            frame = frame[:, :, ::-1]  # RGB to BGR
            
            # Process frame - EXACT SAME AS ORIGINAL
            frame = analyzer.process_frame(frame)
            
            # Calculate and display FPS - EXACT SAME AS ORIGINAL
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
            prev_time = curr_time
            
            # Add FPS to frame using PIL
            pil_image = Image.fromarray(frame[:, :, ::-1])
            draw = ImageDraw.Draw(pil_image)
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
            except:
                font = ImageFont.load_default()
            draw.text((10, frame.shape[0] - 30), f"FPS: {fps:.1f}", fill=(255, 255, 255), font=font)
            frame = np.array(pil_image)[:, :, ::-1]
            
            # OPTIONAL: Save frame for debugging or remote viewing
            # Image.fromarray(frame[:, :, ::-1]).save(f"frame_{int(time.time())}.jpg")
            
            # Print status every 30 frames for monitoring
            if int(curr_time) % 2 == 0 and int(curr_time * 10) % 10 == 0:  # Every 2 seconds
                print(f"FPS: {fps:.1f} | Running normally...")
    
    except KeyboardInterrupt:
        print("\nStopping face analysis...")
    
    finally:
        # Cleanup
        picam2.stop()
        print("Cleanup completed")

if __name__ == "__main__":
    main()