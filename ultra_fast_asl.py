#!/usr/bin/env python3
"""
Ultra Fast ASL Recognition System
Maximum FPS with no TensorFlow overhead
"""
import cv2
import numpy as np
import mediapipe as mp
import time
from collections import deque

class UltraFastASL:
    def __init__(self):
        # Minimal MediaPipe setup
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.6,  # Lower for speed
            min_tracking_confidence=0.4,   # Lower for speed
            model_complexity=0  # Fastest model
        )
        
        # Skip drawing for maximum speed
        self.draw_landmarks = False
        
        # Minimal prediction history
        self.predictions = deque(maxlen=3)
        
        # Performance tracking
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()
        
    def ultra_fast_predict(self, landmarks):
        """Ultra-fast prediction using minimal calculations"""
        if not landmarks:
            return 'Unknown', 0.0
            
        # Convert to simple list for speed
        lm = landmarks
        
        # Super fast finger detection (just Y coordinates)
        fingers = [
            lm[8].y < lm[6].y,   # Index
            lm[12].y < lm[10].y, # Middle
            lm[16].y < lm[14].y, # Ring
            lm[20].y < lm[18].y  # Pinky
        ]
        
        # Simple thumb detection
        thumb = lm[4].x > lm[3].x if lm[4].x > lm[0].x else lm[4].x < lm[3].x
        
        # Count extended fingers
        finger_count = sum(fingers)
        
        # Ultra-fast pattern matching (most common first)
        if finger_count == 0:
            if not thumb:
                # Check if S (thumb over) or A (thumb side)
                if lm[4].y < (lm[8].y + lm[12].y + lm[16].y + lm[20].y) / 4 - 0.02:
                    return 'S', 0.85
                else:
                    return 'A', 0.9
            else:
                return 'O', 0.8  # Thumb out, fingers closed
        
        elif finger_count == 1:
            if fingers[0]:  # Index only
                if thumb:
                    return 'L', 0.9  # L shape
                else:
                    return 'D', 0.85
            elif fingers[3]:  # Pinky only
                if thumb:
                    return 'Y', 0.95  # Shaka
                else:
                    return 'I', 0.95
        
        elif finger_count == 2:
            if fingers[0] and fingers[1]:  # Index + middle
                # Quick check if spread apart (V) or together (U)
                if abs(lm[8].x - lm[12].x) > 0.04:
                    return 'V', 0.9
                else:
                    return 'U', 0.85
            else:
                return 'U', 0.7  # Default for 2 fingers
        
        elif finger_count == 3:
            return 'W', 0.85
        
        elif finger_count == 4:
            return 'B', 0.8
        
        else:
            return 'B', 0.6  # Default for many fingers
        
        # Fallback
        return 'A', 0.5
    
    def get_prediction(self, landmarks):
        """Get prediction with minimal smoothing"""
        letter, confidence = self.ultra_fast_predict(landmarks)
        
        # Add to history
        self.predictions.append((letter, confidence))
        
        # Simple majority vote if we have enough predictions
        if len(self.predictions) >= 2:
            recent_letters = [p[0] for p in self.predictions if p[1] > 0.7]
            if recent_letters:
                # Return most common letter
                most_common = max(set(recent_letters), key=recent_letters.count)
                if recent_letters.count(most_common) >= 1:
                    return most_common, 0.9
        
        return letter, confidence
    
    def run_ultra_fast(self):
        """Run ultra-fast ASL recognition"""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Camera error")
            return
        
        # Maximum speed camera settings
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)   # Very low resolution
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        print("🚀 ULTRA FAST ASL Recognition")
        print("⚡ Maximum FPS Mode")
        print("Press 'q' to quit")
        
        fps_counter = 0
        fps_start = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            
            self.frame_count += 1
            fps_counter += 1
            
            # Flip frame
            frame = cv2.flip(frame, 1)
            
            # Process hands
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            
            # Predict and display
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Skip drawing landmarks for speed
                    
                    # Ultra-fast prediction
                    letter, confidence = self.get_prediction(hand_landmarks.landmark)
                    
                    # Minimal bounding box calculation
                    h, w = frame.shape[:2]
                    x_coords = [lm.x * w for lm in hand_landmarks.landmark]
                    y_coords = [lm.y * h for lm in hand_landmarks.landmark]
                    x1, x2 = int(min(x_coords)) - 15, int(max(x_coords)) + 15
                    y1, y2 = int(min(y_coords)) - 15, int(max(y_coords)) + 15
                    
                    # Simple display
                    if confidence > 0.7:
                        color = (0, 255, 0)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, letter, (x1, y1 - 10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
                    else:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (128, 128, 128), 1)
            
            # Calculate FPS
            if fps_counter >= 20:
                current_time = time.time()
                self.fps = fps_counter / (current_time - fps_start)
                fps_start = current_time
                fps_counter = 0
            
            # Minimal UI
            cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Show frame
            cv2.imshow('Ultra Fast ASL', frame)
            
            # Exit check
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Stats
        total_time = time.time() - self.start_time
        avg_fps = self.frame_count / total_time
        print(f"\n🚀 Ultra Performance: {avg_fps:.1f} FPS")

def main():
    asl = UltraFastASL()
    asl.run_ultra_fast()

if __name__ == "__main__":
    main()