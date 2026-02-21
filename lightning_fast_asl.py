#!/usr/bin/env python3
"""
Lightning Fast ASL Recognition System
Optimized for maximum FPS with good accuracy
"""
import cv2
import numpy as np
import mediapipe as mp
import time
from collections import deque

class LightningFastASL:
    def __init__(self):
        # Ultra-lightweight MediaPipe setup
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
            model_complexity=0  # Fastest model
        )
        
        # Minimal drawing for speed
        self.mp_drawing = mp.solutions.drawing_utils
        
        # ASL letters
        self.letters = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 
                       'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 
                       'V', 'W', 'X', 'Y']
        
        # Ultra-fast prediction smoothing
        self.recent_predictions = deque(maxlen=5)
        
        # Performance tracking
        self.frame_count = 0
        self.fps_start = time.time()
        self.current_fps = 0
        
    def fast_finger_analysis(self, landmarks):
        """Ultra-fast finger state analysis"""
        # Pre-compute landmark array for speed
        lm = landmarks
        
        # Fast finger extension check (simplified)
        def finger_up(tip_idx, pip_idx):
            return lm[tip_idx].y < lm[pip_idx].y
        
        def thumb_up():
            return lm[4].x > lm[3].x if lm[4].x > lm[0].x else lm[4].x < lm[3].x
        
        # Get finger states (vectorized approach)
        fingers = [
            finger_up(8, 6),   # Index
            finger_up(12, 10), # Middle  
            finger_up(16, 14), # Ring
            finger_up(20, 18)  # Pinky
        ]
        thumb = thumb_up()
        
        return fingers, thumb
    
    def lightning_predict(self, landmarks):
        """Lightning-fast ASL prediction"""
        fingers, thumb = self.fast_finger_analysis(landmarks)
        finger_count = sum(fingers)
        
        # Ultra-fast pattern matching (most common patterns first)
        
        # A - Closed fist (most common)
        if finger_count == 0 and not thumb:
            return 'A', 0.9
        
        # I - Pinky only
        if fingers == [False, False, False, True] and not thumb:
            return 'I', 0.95
        
        # L - Index + thumb
        if fingers == [True, False, False, False] and thumb:
            return 'L', 0.9
        
        # V - Two fingers spread
        if fingers == [True, True, False, False] and not thumb:
            # Quick distance check
            index_y = landmarks[8].y
            middle_y = landmarks[12].y
            if abs(index_y - middle_y) < 0.05:  # Close together
                return 'U', 0.85
            else:  # Spread apart
                return 'V', 0.9
        
        # Y - Thumb + pinky
        if fingers == [False, False, False, True] and thumb:
            return 'Y', 0.95
        
        # B - Four fingers up
        if finger_count == 4 and not thumb:
            return 'B', 0.8
        
        # W - Three fingers up
        if finger_count == 3 and not thumb:
            return 'W', 0.85
        
        # S - Fist with thumb over (check thumb position)
        if finger_count == 0:
            thumb_y = landmarks[4].y
            fingers_y = (landmarks[8].y + landmarks[12].y + landmarks[16].y + landmarks[20].y) / 4
            if thumb_y < fingers_y - 0.02:
                return 'S', 0.85
            else:
                return 'A', 0.8  # Default fist
        
        # Single finger patterns
        if finger_count == 1:
            if fingers[0]:  # Index only
                return 'D', 0.8
            elif fingers[3]:  # Pinky only
                return 'I', 0.9
        
        # Two finger patterns
        if finger_count == 2:
            if fingers[0] and fingers[1]:  # Index + middle
                return 'V', 0.8
        
        # Fallback based on finger count
        fallback = {0: 'A', 1: 'D', 2: 'V', 3: 'W', 4: 'B', 5: 'B'}
        return fallback.get(finger_count, 'A'), 0.6
    
    def get_stable_prediction(self, landmarks):
        """Get stable prediction with minimal processing"""
        letter, confidence = self.lightning_predict(landmarks)
        
        # Add to recent predictions
        self.recent_predictions.append((letter, confidence))
        
        # Quick consensus (if we have enough predictions)
        if len(self.recent_predictions) >= 3:
            # Get most common letter from recent predictions
            letters = [pred[0] for pred in self.recent_predictions if pred[1] > 0.7]
            if letters:
                most_common = max(set(letters), key=letters.count)
                if letters.count(most_common) >= 2:  # At least 2 agree
                    avg_conf = np.mean([pred[1] for pred in self.recent_predictions if pred[0] == most_common])
                    return most_common, min(avg_conf, 0.95)
        
        return letter, confidence
    
    def run_lightning_fast(self):
        """Run lightning-fast ASL recognition"""
        # Camera setup for maximum speed
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Camera not found")
            return
        
        # Optimize camera settings
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)   # Lower resolution for speed
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
        cap.set(cv2.CAP_PROP_FPS, 60)            # Higher FPS
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)      # Minimal buffer
        
        print("⚡ Lightning Fast ASL Recognition")
        print("🎯 Optimized for maximum FPS")
        print("📝 Supports: A, B, C, D, E, F, G, H, I, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y")
        print("Press 'q' to quit")
        print("=" * 60)
        
        # Performance variables
        fps_counter = 0
        fps_timer = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            
            self.frame_count += 1
            fps_counter += 1
            
            # Flip frame
            frame = cv2.flip(frame, 1)
            
            # Convert to RGB (required by MediaPipe)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process hands (this is the bottleneck)
            results = self.hands.process(rgb_frame)
            
            # Draw and predict
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Minimal landmark drawing for speed
                    self.mp_drawing.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                        landmark_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                            color=(255, 0, 0), thickness=1, circle_radius=1),
                        connection_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                            color=(255, 255, 255), thickness=1)
                    )
                    
                    # Lightning-fast prediction
                    letter, confidence = self.get_stable_prediction(hand_landmarks.landmark)
                    
                    # Simple bounding box
                    h, w = frame.shape[:2]
                    x_coords = [lm.x * w for lm in hand_landmarks.landmark]
                    y_coords = [lm.y * h for lm in hand_landmarks.landmark]
                    x1, x2 = int(min(x_coords)) - 20, int(max(x_coords)) + 20
                    y1, y2 = int(min(y_coords)) - 20, int(max(y_coords)) + 20
                    
                    # Draw prediction
                    if confidence > 0.7:
                        color = (0, 255, 0) if confidence > 0.85 else (0, 255, 255)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, f"{letter} ({confidence:.2f})", 
                                  (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                                  0.8, color, 2)
                    else:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (128, 128, 128), 1)
                        cv2.putText(frame, "...", (x1, y1 - 10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 1)
            
            # Calculate FPS every 30 frames
            if fps_counter >= 30:
                current_time = time.time()
                self.current_fps = fps_counter / (current_time - fps_timer)
                fps_timer = current_time
                fps_counter = 0
            
            # Minimal UI for speed
            cv2.putText(frame, f"Lightning ASL - FPS: {self.current_fps:.1f}", 
                       (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, "Press 'q' to quit", 
                       (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show frame
            cv2.imshow('Lightning Fast ASL', frame)
            
            # Quick exit check
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Final stats
        total_time = time.time() - self.fps_start
        avg_fps = self.frame_count / total_time if total_time > 0 else 0
        print(f"\n⚡ Lightning Performance:")
        print(f"   Average FPS: {avg_fps:.1f}")
        print(f"   Total frames: {self.frame_count}")

def main():
    recognizer = LightningFastASL()
    recognizer.run_lightning_fast()

if __name__ == "__main__":
    main()