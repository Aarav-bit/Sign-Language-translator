#!/usr/bin/env python3
"""
Final Ultra-Accurate ASL Recognition System
Combines trained deep learning model with advanced landmark analysis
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

class FinalASLSystem:
    def __init__(self):
        # Initialize MediaPipe hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.9,
            min_tracking_confidence=0.8
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # ASL class names
        self.class_names = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 
                           'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 
                           'V', 'W', 'X', 'Y']
        
        # Load trained model if available
        self.model = None
        self.model_accuracy = 0.0
        self.load_trained_model()
        
        # Temporal smoothing
        self.prediction_history = deque(maxlen=15)
        self.confidence_threshold = 0.7
        
        # Performance tracking
        self.frame_count = 0
        self.start_time = time.time()
        
    def load_trained_model(self):
        """Load the trained deep learning model"""
        model_files = ['sign_language_model.h5', 'best_asl_model.h5']
        
        for model_file in model_files:
            if os.path.exists(model_file):
                try:
                    print(f"Loading trained model: {model_file}")
                    self.model = keras.models.load_model(model_file)
                    
                    # Try to load model info
                    if os.path.exists('model_info.json'):
                        with open('model_info.json', 'r') as f:
                            model_info = json.load(f)
                            self.model_accuracy = model_info.get('accuracy', 0.0)
                    
                    print(f"✅ Model loaded successfully!")
                    if self.model_accuracy > 0:
                        print(f"   Model accuracy: {self.model_accuracy:.4f} ({self.model_accuracy*100:.2f}%)")
                    return
                    
                except Exception as e:
                    print(f"❌ Error loading model {model_file}: {e}")
                    continue
        
        print("⚠️  No trained model found. Using landmark analysis only.")
        print("   Train a model using 'python train_ultra_accurate_model.py' for best accuracy.")
    
    def preprocess_hand_region(self, hand_region):
        """Preprocess hand region for model prediction"""
        # Resize to 28x28
        hand_region = cv2.resize(hand_region, (28, 28))
        
        # Convert to grayscale if needed
        if len(hand_region.shape) == 3:
            hand_region = cv2.cvtColor(hand_region, cv2.COLOR_BGR2GRAY)
        
        # Normalize pixel values
        hand_region = hand_region.astype('float32') / 255.0
        
        # Reshape for model input
        hand_region = hand_region.reshape(1, 28, 28, 1)
        
        return hand_region
    
    def extract_hand_region(self, image, hand_landmarks):
        """Extract hand region from image using landmarks"""
        h, w, _ = image.shape
        
        # Get bounding box coordinates
        x_coords = [landmark.x * w for landmark in hand_landmarks.landmark]
        y_coords = [landmark.y * h for landmark in hand_landmarks.landmark]
        
        x_min, x_max = int(min(x_coords)), int(max(x_coords))
        y_min, y_max = int(min(y_coords)), int(max(y_coords))
        
        # Add padding
        padding = 30
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(w, x_max + padding)
        y_max = min(h, y_max + padding)
        
        # Extract hand region
        hand_region = image[y_min:y_max, x_min:x_max]
        
        return hand_region, (x_min, y_min, x_max, y_max)
    
    def predict_with_model(self, hand_region):
        """Predict using the trained deep learning model"""
        if self.model is None:
            return None, 0.0
            
        try:
            # Preprocess the hand region
            processed_region = self.preprocess_hand_region(hand_region)
            
            # Make prediction
            prediction = self.model.predict(processed_region, verbose=0)
            
            # Get the predicted class and confidence
            predicted_class_idx = np.argmax(prediction[0])
            confidence = prediction[0][predicted_class_idx]
            
            # Map to letter
            predicted_letter = self.class_names[predicted_class_idx]
            
            return predicted_letter, float(confidence)
            
        except Exception as e:
            print(f"Model prediction error: {e}")
            return None, 0.0
    
    def analyze_landmarks_advanced(self, hand_landmarks):
        """Advanced landmark analysis for ASL recognition"""
        # Get landmark positions
        landmarks = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
        
        # Finger joint indices
        fingers = {
            'thumb': [1, 2, 3, 4],
            'index': [5, 6, 7, 8],
            'middle': [9, 10, 11, 12],
            'ring': [13, 14, 15, 16],
            'pinky': [17, 18, 19, 20]
        }
        
        def distance_3d(p1, p2):
            return np.linalg.norm(landmarks[p1] - landmarks[p2])
        
        def is_finger_extended(finger_joints):
            mcp, pip, dip, tip = finger_joints
            # Multiple criteria for finger extension
            tip_to_wrist = distance_3d(tip, 0)
            pip_to_wrist = distance_3d(pip, 0)
            mcp_to_tip = distance_3d(mcp, tip)
            mcp_to_pip = distance_3d(mcp, pip)
            pip_to_tip = distance_3d(pip, tip)
            
            # Finger is extended if tip is farther from wrist than pip
            # and the finger is relatively straight
            distance_extended = tip_to_wrist > pip_to_wrist * 1.1
            straight_extended = mcp_to_tip > (mcp_to_pip + pip_to_tip) * 0.85
            
            return distance_extended and straight_extended
        
        def is_thumb_extended():
            palm_center = (landmarks[5] + landmarks[17]) / 2
            thumb_dist = np.linalg.norm(landmarks[4] - palm_center)
            thumb_base_dist = np.linalg.norm(landmarks[2] - palm_center)
            return thumb_dist > thumb_base_dist * 1.4
        
        # Analyze finger states
        finger_states = []
        for finger_name in ['index', 'middle', 'ring', 'pinky']:
            extended = is_finger_extended(fingers[finger_name])
            finger_states.append(extended)
        
        thumb_extended = is_thumb_extended()
        
        # Advanced pattern recognition
        palm_center = (landmarks[5] + landmarks[17]) / 2
        
        # A - Closed fist with thumb alongside
        if not any(finger_states) and not thumb_extended:
            fingertip_distances = [np.linalg.norm(landmarks[i] - palm_center) for i in [8, 12, 16, 20]]
            if max(fingertip_distances) < 0.08:
                return 'A', 0.9
        
        # S - Closed fist with thumb over fingers
        if not any(finger_states):
            thumb_y = landmarks[4][1]
            fingers_y = np.mean([landmarks[i][1] for i in [8, 12, 16, 20]])
            if thumb_y < fingers_y - 0.02:
                return 'S', 0.85
        
        # I - Only pinky extended
        if finger_states == [False, False, False, True] and not thumb_extended:
            return 'I', 0.95
        
        # L - Thumb and index forming L shape
        if finger_states == [True, False, False, False] and thumb_extended:
            thumb_vec = landmarks[4] - landmarks[2]
            index_vec = landmarks[8] - landmarks[5]
            dot_product = np.dot(thumb_vec[:2], index_vec[:2])
            if abs(dot_product) < 0.03:
                return 'L', 0.9
        
        # V - Two fingers spread apart
        if finger_states == [True, True, False, False] and not thumb_extended:
            finger_distance = np.linalg.norm(landmarks[8] - landmarks[12])
            if finger_distance > 0.06:
                return 'V', 0.9
            else:
                return 'U', 0.85
        
        # Y - Thumb and pinky extended
        if finger_states == [False, False, False, True] and thumb_extended:
            return 'Y', 0.95
        
        # W - Three fingers up
        if finger_states == [True, True, True, False] and not thumb_extended:
            return 'W', 0.85
        
        # B - Four fingers extended together
        if finger_states == [True, True, True, True] and not thumb_extended:
            return 'B', 0.8
        
        # Fallback based on finger count
        extended_count = sum(finger_states) + (1 if thumb_extended else 0)
        fallback_map = {
            0: ('A', 0.6), 1: ('D', 0.5), 2: ('V', 0.5), 
            3: ('W', 0.5), 4: ('B', 0.4), 5: ('B', 0.3)
        }
        return fallback_map.get(extended_count, ('Unknown', 0.2))
    
    def get_stable_prediction(self, hand_landmarks, hand_region):
        """Get stable prediction using both model and landmarks"""
        predictions = []
        
        # Try model prediction first
        if self.model is not None:
            model_letter, model_confidence = self.predict_with_model(hand_region)
            if model_letter and model_confidence > 0.3:
                predictions.append((model_letter, model_confidence, 'Model'))
        
        # Always get landmark prediction
        landmark_letter, landmark_confidence = self.analyze_landmarks_advanced(hand_landmarks)
        predictions.append((landmark_letter, landmark_confidence, 'Landmarks'))
        
        # Choose best prediction
        if predictions:
            # Sort by confidence
            predictions.sort(key=lambda x: x[1], reverse=True)
            best_letter, best_confidence, best_method = predictions[0]
            
            # Add to history
            self.prediction_history.append((best_letter, best_confidence, best_method, time.time()))
            
            # Get recent predictions (last 0.5 seconds)
            current_time = time.time()
            recent_predictions = [
                (l, c, m) for l, c, m, t in self.prediction_history 
                if current_time - t < 0.5 and c > self.confidence_threshold
            ]
            
            if recent_predictions:
                # Find most common high-confidence prediction
                letter_counts = {}
                confidence_sums = {}
                method_counts = {}
                
                for l, c, m in recent_predictions:
                    letter_counts[l] = letter_counts.get(l, 0) + 1
                    confidence_sums[l] = confidence_sums.get(l, 0) + c
                    method_counts[l] = method_counts.get(l, [])
                    method_counts[l].append(m)
                
                # Get most frequent letter
                most_frequent = max(letter_counts.keys(), key=lambda x: letter_counts[x])
                avg_confidence = confidence_sums[most_frequent] / letter_counts[most_frequent]
                primary_method = max(set(method_counts[most_frequent]), 
                                   key=method_counts[most_frequent].count)
                
                return most_frequent, min(avg_confidence, 0.98), primary_method
        
        return best_letter, best_confidence, best_method
    
    def run_recognition(self):
        """Run the real-time ASL recognition system"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Error: Could not open camera")
            return
        
        print("🚀 Final ASL Recognition System Started!")
        print("=" * 50)
        if self.model is not None:
            print(f"✅ Using trained model (accuracy: {self.model_accuracy*100:.1f}%)")
        else:
            print("⚠️  Using landmark analysis only")
        print("Press 'q' to quit, 'r' to reset history")
        print("=" * 50)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            self.frame_count += 1
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process the frame
            results = self.hands.process(rgb_frame)
            
            # Draw hand landmarks and predict sign
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw landmarks
                    self.mp_drawing.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                    
                    # Extract hand region
                    hand_region, bbox = self.extract_hand_region(frame, hand_landmarks)
                    
                    if hand_region.size > 0:
                        # Get stable prediction
                        letter, confidence, method = self.get_stable_prediction(hand_landmarks, hand_region)
                        
                        # Draw bounding box with method-specific color
                        x_min, y_min, x_max, y_max = bbox
                        
                        if method == 'Model':
                            color = (0, 255, 0)  # Green for model
                        else:
                            color = (0, 255, 255)  # Yellow for landmarks
                        
                        # Adjust color based on confidence
                        if confidence > 0.9:
                            thickness = 4
                        elif confidence > 0.8:
                            thickness = 3
                        else:
                            thickness = 2
                        
                        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, thickness)
                        
                        # Display prediction
                        if confidence > 0.6:
                            text = f"{letter} ({confidence:.2f})"
                            font_scale = 1.2 if confidence > 0.9 else 1.0
                            cv2.putText(frame, text, (x_min, y_min - 15), 
                                      cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 3)
                            
                            # Show method
                            cv2.putText(frame, method, (x_min, y_max + 25), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                        else:
                            cv2.putText(frame, "Analyzing...", (x_min, y_min - 15), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128, 128, 128), 2)
            
            # Display system info
            cv2.putText(frame, "Final ASL Recognition System", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            status_text = f"Model: {'Available' if self.model else 'Not Available'}"
            cv2.putText(frame, status_text, (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Performance info
            if self.frame_count % 30 == 0:  # Update every 30 frames
                fps = self.frame_count / (time.time() - self.start_time)
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, frame.shape[0] - 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Instructions
            cv2.putText(frame, "Green=Model, Yellow=Landmarks | Press 'q' to quit, 'r' to reset", 
                       (10, frame.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show frame
            cv2.imshow('Final ASL Recognition System', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.prediction_history.clear()
                print("Prediction history reset")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Final stats
        total_time = time.time() - self.start_time
        avg_fps = self.frame_count / total_time
        print(f"\n📊 Session Stats:")
        print(f"   Total frames: {self.frame_count}")
        print(f"   Total time: {total_time:.1f}s")
        print(f"   Average FPS: {avg_fps:.1f}")

def main():
    system = FinalASLSystem()
    system.run_recognition()

if __name__ == "__main__":
    main()