#!/usr/bin/env python3
"""
Optimized Complete ASL Recognition System
High FPS performance with accurate recognition for all 24 letters
"""
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import mediapipe as mp
import os
import json
from collections import deque
import time

class OptimizedCompleteASLSystem:
    def __init__(self):
        # Initialize MediaPipe hands with optimized settings for speed
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.8,  # Slightly lower for speed
            min_tracking_confidence=0.7,   # Slightly lower for speed
            model_complexity=0  # Use lighter model for speed
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # ASL class names (24 letters, excluding J and Z which require motion)
        self.class_names = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 
                           'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 
                           'V', 'W', 'X', 'Y']
        
        # Load trained model if available
        self.model = None
        self.model_accuracy = 0.0
        self.load_trained_model()
        
        # Optimized temporal smoothing
        self.prediction_history = deque(maxlen=8)  # Reduced for speed
        self.confidence_threshold = 0.65
        
        # Performance optimization
        self.frame_skip = 2  # Process every 2nd frame for speed
        self.frame_count = 0
        self.start_time = time.time()
        
        # Complete ASL patterns for all 24 letters
        self.create_complete_asl_patterns()
        
    def create_complete_asl_patterns(self):
        """Create comprehensive patterns for all 24 ASL letters"""
        self.asl_patterns = {
            'A': {'fingers': [0, 0, 0, 0], 'thumb': 0, 'special': 'fist_thumb_side'},
            'B': {'fingers': [1, 1, 1, 1], 'thumb': 0, 'special': 'four_straight_together'},
            'C': {'fingers': [0, 0, 0, 0], 'thumb': 1, 'special': 'curved_shape'},
            'D': {'fingers': [1, 0, 0, 0], 'thumb': 0, 'special': 'index_up_thumb_touch'},
            'E': {'fingers': [0, 0, 0, 0], 'thumb': 0, 'special': 'fingers_folded_flat'},
            'F': {'fingers': [0, 1, 1, 1], 'thumb': 1, 'special': 'thumb_index_circle'},
            'G': {'fingers': [1, 0, 0, 0], 'thumb': 1, 'special': 'pointing_horizontal'},
            'H': {'fingers': [1, 1, 0, 0], 'thumb': 0, 'special': 'two_horizontal'},
            'I': {'fingers': [0, 0, 0, 1], 'thumb': 0, 'special': 'pinky_only'},
            'K': {'fingers': [1, 1, 0, 0], 'thumb': 1, 'special': 'v_with_thumb'},
            'L': {'fingers': [1, 0, 0, 0], 'thumb': 1, 'special': 'l_shape'},
            'M': {'fingers': [0, 0, 0, 0], 'thumb': 0, 'special': 'thumb_under_three'},
            'N': {'fingers': [0, 0, 0, 0], 'thumb': 0, 'special': 'thumb_under_two'},
            'O': {'fingers': [0, 0, 0, 0], 'thumb': 1, 'special': 'circle_all_fingers'},
            'P': {'fingers': [1, 1, 0, 0], 'thumb': 0, 'special': 'k_pointing_down'},
            'Q': {'fingers': [1, 0, 0, 0], 'thumb': 1, 'special': 'g_pointing_down'},
            'R': {'fingers': [1, 1, 0, 0], 'thumb': 0, 'special': 'fingers_crossed'},
            'S': {'fingers': [0, 0, 0, 0], 'thumb': 0, 'special': 'fist_thumb_over'},
            'T': {'fingers': [0, 0, 0, 0], 'thumb': 1, 'special': 'thumb_between_fingers'},
            'U': {'fingers': [1, 1, 0, 0], 'thumb': 0, 'special': 'two_together_up'},
            'V': {'fingers': [1, 1, 0, 0], 'thumb': 0, 'special': 'two_spread_up'},
            'W': {'fingers': [1, 1, 1, 0], 'thumb': 0, 'special': 'three_spread_up'},
            'X': {'fingers': [1, 0, 0, 0], 'thumb': 0, 'special': 'index_hooked'},
            'Y': {'fingers': [0, 0, 0, 1], 'thumb': 1, 'special': 'thumb_pinky_out'}
        }
    
    def load_trained_model(self):
        """Load the trained deep learning model with optimization"""
        model_files = ['sign_language_model.h5', 'best_asl_model.h5']
        
        for model_file in model_files:
            if os.path.exists(model_file):
                try:
                    print(f"Loading model: {model_file}")
                    self.model = keras.models.load_model(model_file)
                    
                    # Optimize model for inference
                    if hasattr(self.model, 'predict'):
                        # Warm up the model
                        dummy_input = np.zeros((1, 28, 28, 1), dtype=np.float32)
                        _ = self.model.predict(dummy_input, verbose=0)
                    
                    # Load model info
                    if os.path.exists('model_info.json'):
                        with open('model_info.json', 'r') as f:
                            model_info = json.load(f)
                            self.model_accuracy = model_info.get('accuracy', 0.0)
                    
                    print(f"✅ Model loaded! Accuracy: {self.model_accuracy*100:.1f}%")
                    return
                    
                except Exception as e:
                    print(f"❌ Error loading {model_file}: {e}")
                    continue
        
        print("⚠️  No trained model found. Using optimized landmark analysis.")
    
    def extract_hand_region_fast(self, image, hand_landmarks):
        """Fast hand region extraction"""
        h, w = image.shape[:2]
        
        # Get bounding box coordinates (vectorized)
        landmarks_array = np.array([[lm.x * w, lm.y * h] for lm in hand_landmarks.landmark])
        x_min, y_min = landmarks_array.min(axis=0).astype(int)
        x_max, y_max = landmarks_array.max(axis=0).astype(int)
        
        # Add padding
        padding = 25
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(w, x_max + padding)
        y_max = min(h, y_max + padding)
        
        # Extract hand region
        hand_region = image[y_min:y_max, x_min:x_max]
        
        return hand_region, (x_min, y_min, x_max, y_max)
    
    def predict_with_model_fast(self, hand_region):
        """Fast model prediction"""
        if self.model is None:
            return None, 0.0
            
        try:
            # Fast preprocessing
            hand_region = cv2.resize(hand_region, (28, 28))
            if len(hand_region.shape) == 3:
                hand_region = cv2.cvtColor(hand_region, cv2.COLOR_BGR2GRAY)
            
            hand_region = hand_region.astype('float32') / 255.0
            hand_region = hand_region.reshape(1, 28, 28, 1)
            
            # Fast prediction
            prediction = self.model.predict(hand_region, verbose=0)
            predicted_class_idx = np.argmax(prediction[0])
            confidence = float(prediction[0][predicted_class_idx])
            
            return self.class_names[predicted_class_idx], confidence
            
        except Exception:
            return None, 0.0
    
    def analyze_landmarks_complete(self, hand_landmarks):
        """Complete landmark analysis for all 24 letters - optimized for speed"""
        # Convert landmarks to numpy array (faster)
        landmarks = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
        
        # Fast distance calculation
        def fast_distance(p1, p2):
            if isinstance(p2, np.ndarray):
                return np.linalg.norm(landmarks[p1] - p2)
            return np.linalg.norm(landmarks[p1] - landmarks[p2])
        
        # Fast finger extension detection
        def is_finger_extended_fast(tip, pip, mcp):
            tip_to_wrist = fast_distance(tip, 0)
            pip_to_wrist = fast_distance(pip, 0)
            return tip_to_wrist > pip_to_wrist * 1.08
        
        def is_thumb_extended_fast():
            palm_center = (landmarks[5] + landmarks[17]) / 2
            thumb_dist = np.linalg.norm(landmarks[4] - palm_center)
            thumb_base_dist = np.linalg.norm(landmarks[2] - palm_center)
            return thumb_dist > thumb_base_dist * 1.25
        
        # Analyze finger states (vectorized)
        finger_tips = [8, 12, 16, 20]
        finger_pips = [6, 10, 14, 18]
        finger_mcps = [5, 9, 13, 17]
        
        finger_states = [
            is_finger_extended_fast(tip, pip, mcp) 
            for tip, pip, mcp in zip(finger_tips, finger_pips, finger_mcps)
        ]
        thumb_extended = is_thumb_extended_fast()
        
        # Fast pattern matching for all 24 letters
        palm_center = (landmarks[5] + landmarks[17]) / 2
        
        # A - Closed fist with thumb alongside
        if finger_states == [0, 0, 0, 0] and not thumb_extended:
            fingertip_distances = [np.linalg.norm(landmarks[tip] - palm_center) for tip in finger_tips]
            if max(fingertip_distances) < 0.08:
                return 'A', 0.92
        
        # B - Four fingers straight and together
        if finger_states == [1, 1, 1, 1] and not thumb_extended:
            finger_distances = [fast_distance(8, 12), fast_distance(12, 16), fast_distance(16, 20)]
            if np.mean(finger_distances) < 0.04:
                return 'B', 0.88
        
        # C - Curved hand shape
        if finger_states == [0, 0, 0, 0] and thumb_extended:
            # Check if fingers form a curve
            finger_curls = [np.linalg.norm(landmarks[tip] - palm_center) for tip in finger_tips]
            if 0.04 < np.mean(finger_curls) < 0.08:
                return 'C', 0.85
        
        # D - Index finger up, thumb touching middle finger
        if finger_states == [1, 0, 0, 0] and not thumb_extended:
            if fast_distance(4, 12) < 0.04:  # Thumb touches middle finger
                return 'D', 0.90
        
        # E - All fingers folded down flat
        if finger_states == [0, 0, 0, 0] and not thumb_extended:
            # Check if fingertips are below MCPs (folded down)
            folded_down = all(landmarks[tip][1] > landmarks[mcp][1] 
                            for tip, mcp in zip(finger_tips, finger_mcps))
            if folded_down:
                return 'E', 0.87
        
        # F - Thumb and index touching, other fingers extended
        if finger_states == [0, 1, 1, 1] and thumb_extended:
            if fast_distance(4, 8) < 0.03:  # Thumb touches index
                return 'F', 0.89
        
        # G - Index finger pointing horizontally
        if finger_states == [1, 0, 0, 0] and thumb_extended:
            # Check horizontal orientation
            index_horizontal = abs(landmarks[8][0] - landmarks[5][0]) > 0.05
            if index_horizontal:
                return 'G', 0.83
        
        # H - Index and middle fingers horizontal and together
        if finger_states == [1, 1, 0, 0] and not thumb_extended:
            if fast_distance(8, 12) < 0.03:
                return 'H', 0.86
        
        # I - Only pinky extended
        if finger_states == [0, 0, 0, 1] and not thumb_extended:
            return 'I', 0.95
        
        # K - Index and middle up with thumb between
        if finger_states == [1, 1, 0, 0] and thumb_extended:
            thumb_y = landmarks[4][1]
            index_y = landmarks[8][1]
            middle_y = landmarks[12][1]
            if min(index_y, middle_y) < thumb_y < max(index_y, middle_y):
                return 'K', 0.82
        
        # L - Thumb and index forming L shape
        if finger_states == [1, 0, 0, 0] and thumb_extended:
            thumb_vec = landmarks[4] - landmarks[2]
            index_vec = landmarks[8] - landmarks[5]
            dot_product = np.dot(thumb_vec[:2], index_vec[:2])
            if abs(dot_product) < 0.03:
                return 'L', 0.93
        
        # M - Thumb under three fingers
        if finger_states == [0, 0, 0, 0] and not thumb_extended:
            thumb_y = landmarks[4][1]
            three_fingers_y = np.mean([landmarks[i][1] for i in [8, 12, 16]])
            if thumb_y > three_fingers_y + 0.01:
                return 'M', 0.80
        
        # N - Thumb under two fingers
        if finger_states == [0, 0, 0, 0] and not thumb_extended:
            thumb_y = landmarks[4][1]
            two_fingers_y = np.mean([landmarks[i][1] for i in [8, 12]])
            if thumb_y > two_fingers_y + 0.01:
                return 'N', 0.78
        
        # O - All fingers forming circle
        if finger_states == [0, 0, 0, 0] and thumb_extended:
            # Check if all fingertips are close to thumb
            distances_to_thumb = [fast_distance(4, tip) for tip in finger_tips]
            if min(distances_to_thumb) < 0.04:
                return 'O', 0.88
        
        # P - K pointing downward
        if finger_states == [1, 1, 0, 0] and not thumb_extended:
            # Check if fingers point down
            if landmarks[8][1] > landmarks[5][1] and landmarks[12][1] > landmarks[9][1]:
                return 'P', 0.81
        
        # Q - G pointing downward
        if finger_states == [1, 0, 0, 0] and thumb_extended:
            if landmarks[8][1] > landmarks[5][1]:
                return 'Q', 0.79
        
        # R - Index and middle fingers crossed
        if finger_states == [1, 1, 0, 0] and not thumb_extended:
            # Check if index crosses over middle
            index_x = landmarks[8][0]
            middle_x = landmarks[12][0]
            if abs(index_x - middle_x) < 0.02:
                return 'R', 0.84
        
        # S - Closed fist with thumb over fingers
        if finger_states == [0, 0, 0, 0] and not thumb_extended:
            thumb_y = landmarks[4][1]
            fingers_y = np.mean([landmarks[i][1] for i in finger_tips])
            if thumb_y < fingers_y - 0.02:
                return 'S', 0.89
        
        # T - Thumb between index and middle finger
        if finger_states == [0, 0, 0, 0] and thumb_extended:
            thumb_x = landmarks[4][0]
            index_x = landmarks[8][0]
            middle_x = landmarks[12][0]
            if min(index_x, middle_x) < thumb_x < max(index_x, middle_x):
                return 'T', 0.83
        
        # U - Index and middle fingers together pointing up
        if finger_states == [1, 1, 0, 0] and not thumb_extended:
            if fast_distance(8, 12) < 0.03 and landmarks[8][1] < landmarks[0][1]:
                return 'U', 0.87
        
        # V - Index and middle fingers spread apart pointing up
        if finger_states == [1, 1, 0, 0] and not thumb_extended:
            if fast_distance(8, 12) > 0.06 and landmarks[8][1] < landmarks[0][1]:
                return 'V', 0.92
        
        # W - Three fingers spread up
        if finger_states == [1, 1, 1, 0] and not thumb_extended:
            return 'W', 0.88
        
        # X - Index finger hooked/bent
        if finger_states == [1, 0, 0, 0] and not thumb_extended:
            # Check if index is bent (tip closer to pip than expected)
            if fast_distance(8, 6) < fast_distance(6, 5) * 0.8:
                return 'X', 0.81
        
        # Y - Thumb and pinky extended (shaka sign)
        if finger_states == [0, 0, 0, 1] and thumb_extended:
            return 'Y', 0.94
        
        # Fallback logic based on finger count
        extended_count = sum(finger_states) + (1 if thumb_extended else 0)
        fallback_map = {
            0: ('A', 0.6), 1: ('D', 0.5), 2: ('V', 0.5), 
            3: ('W', 0.5), 4: ('B', 0.4), 5: ('B', 0.3)
        }
        return fallback_map.get(extended_count, ('Unknown', 0.2))
    
    def get_optimized_prediction(self, hand_landmarks, hand_region):
        """Get optimized prediction with both methods"""
        predictions = []
        
        # Model prediction (if available)
        if self.model is not None:
            model_letter, model_confidence = self.predict_with_model_fast(hand_region)
            if model_letter and model_confidence > 0.4:
                predictions.append((model_letter, model_confidence, 'Model'))
        
        # Landmark prediction (always)
        landmark_letter, landmark_confidence = self.analyze_landmarks_complete(hand_landmarks)
        predictions.append((landmark_letter, landmark_confidence, 'Landmarks'))
        
        # Choose best prediction
        if predictions:
            predictions.sort(key=lambda x: x[1], reverse=True)
            best_letter, best_confidence, best_method = predictions[0]
            
            # Add to history (optimized)
            current_time = time.time()
            self.prediction_history.append((best_letter, best_confidence, best_method, current_time))
            
            # Get recent high-confidence predictions
            recent_predictions = [
                (l, c, m) for l, c, m, t in self.prediction_history 
                if current_time - t < 0.4 and c > self.confidence_threshold
            ]
            
            if len(recent_predictions) >= 3:  # Need at least 3 consistent predictions
                # Find most common prediction
                letter_counts = {}
                confidence_sums = {}
                
                for l, c, m in recent_predictions:
                    letter_counts[l] = letter_counts.get(l, 0) + 1
                    confidence_sums[l] = confidence_sums.get(l, 0) + c
                
                if letter_counts:
                    most_frequent = max(letter_counts.keys(), key=lambda x: letter_counts[x])
                    if letter_counts[most_frequent] >= 2:  # At least 2 consistent predictions
                        avg_confidence = confidence_sums[most_frequent] / letter_counts[most_frequent]
                        primary_method = predictions[0][2]  # Use method from best single prediction
                        return most_frequent, min(avg_confidence, 0.97), primary_method
        
        return best_letter, best_confidence, best_method
    
    def run_optimized_recognition(self):
        """Run optimized real-time ASL recognition"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Error: Could not open camera")
            return
        
        # Optimize camera settings for speed
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("🚀 Optimized Complete ASL Recognition System")
        print("=" * 50)
        print(f"✅ Recognizes all 24 letters: {', '.join(self.class_names)}")
        if self.model is not None:
            print(f"✅ Using trained model (accuracy: {self.model_accuracy*100:.1f}%)")
        else:
            print("⚠️  Using optimized landmark analysis")
        print("🎯 Optimized for high FPS performance")
        print("Press 'q' to quit, 'r' to reset")
        print("=" * 50)
        
        fps_counter = 0
        fps_start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            self.frame_count += 1
            fps_counter += 1
            
            # Skip frames for performance (process every nth frame)
            if self.frame_count % self.frame_skip != 0:
                cv2.imshow('Optimized ASL Recognition', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            
            # Flip frame horizontally
            frame = cv2.flip(frame, 1)
            
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process the frame
            results = self.hands.process(rgb_frame)
            
            # Draw hand landmarks and predict sign
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw landmarks (simplified for speed)
                    self.mp_drawing.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                        landmark_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                            color=(0, 0, 255), thickness=2, circle_radius=2),
                        connection_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                            color=(255, 255, 255), thickness=1)
                    )
                    
                    # Extract hand region (fast)
                    hand_region, bbox = self.extract_hand_region_fast(frame, hand_landmarks)
                    
                    if hand_region.size > 0:
                        # Get optimized prediction
                        letter, confidence, method = self.get_optimized_prediction(hand_landmarks, hand_region)
                        
                        # Draw bounding box
                        x_min, y_min, x_max, y_max = bbox
                        
                        # Color based on method and confidence
                        if method == 'Model':
                            color = (0, 255, 0)  # Green
                        else:
                            color = (0, 255, 255)  # Yellow
                        
                        thickness = 3 if confidence > 0.8 else 2
                        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, thickness)
                        
                        # Display prediction
                        if confidence > 0.6:
                            text = f"{letter} ({confidence:.2f})"
                            font_scale = 1.0 if confidence > 0.85 else 0.8
                            cv2.putText(frame, text, (x_min, y_min - 10), 
                                      cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 2)
                        else:
                            cv2.putText(frame, "Learning...", (x_min, y_min - 10), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2)
            
            # Calculate and display FPS
            if fps_counter >= 30:  # Update FPS every 30 frames
                current_time = time.time()
                fps = fps_counter / (current_time - fps_start_time)
                fps_start_time = current_time
                fps_counter = 0
            else:
                fps = 0
            
            # Display info (minimal for speed)
            cv2.putText(frame, f"ASL Recognition - All 24 Letters", (10, 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if fps > 0:
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, frame.shape[0] - 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.putText(frame, "Green=Model, Yellow=Landmarks | 'q'=quit, 'r'=reset", 
                       (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Show frame
            cv2.imshow('Optimized ASL Recognition', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.prediction_history.clear()
                print("History reset")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Final stats
        total_time = time.time() - self.start_time
        avg_fps = self.frame_count / total_time
        print(f"\n📊 Performance Stats:")
        print(f"   Total frames: {self.frame_count}")
        print(f"   Total time: {total_time:.1f}s")
        print(f"   Average FPS: {avg_fps:.1f}")
        print(f"   Letters supported: {len(self.class_names)}")

def main():
    system = OptimizedCompleteASLSystem()
    system.run_optimized_recognition()

if __name__ == "__main__":
    main()