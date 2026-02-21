#!/usr/bin/env python3
"""
Personalized ASL Recognition System
Uses your trained personalized model for maximum accuracy
"""
import cv2
import numpy as np
import mediapipe as mp
import joblib
import json
import os
from collections import deque
import time

class PersonalizedASLRecognition:
    def __init__(self):
        print("🎯 Initializing Personalized ASL Recognition System...")
        
        # Initialize MediaPipe with same settings as data collection
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,  # Lowered from 0.9 for better detection
            min_tracking_confidence=0.5,   # Lowered from 0.8 for better tracking
            model_complexity=1
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Load personalized model
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.model_info = None
        self.load_personalized_model()
        
        # Prediction smoothing
        self.predictions = deque(maxlen=10)
        self.confidence_threshold = 0.5  # Lowered from 0.7 for more predictions
        
        # Performance tracking
        self.frame_count = 0
        self.start_time = time.time()
    
    def load_personalized_model(self):
        """Load the personalized trained model"""
        print("📂 Loading personalized model...")
        
        # Try to load standard named files first
        standard_files = [
            'personalized_asl_model.pkl',
            'personalized_asl_scaler.pkl', 
            'personalized_asl_encoder.pkl',
            'personalized_asl_info.json'
        ]
        
        if all(os.path.exists(f) for f in standard_files):
            try:
                self.model = joblib.load('personalized_asl_model.pkl')
                self.scaler = joblib.load('personalized_asl_scaler.pkl')
                self.label_encoder = joblib.load('personalized_asl_encoder.pkl')
                
                with open('personalized_asl_info.json', 'r') as f:
                    self.model_info = json.load(f)
                
                print("✅ Personalized model loaded successfully!")
                print(f"   Model: {self.model_info['model_name']}")
                print(f"   Accuracy: {self.model_info['accuracy']:.4f} ({self.model_info['accuracy']*100:.2f}%)")
                print(f"   Letters: {len(self.model_info['letters'])}")
                return
                
            except Exception as e:
                print(f"❌ Error loading standard model files: {e}")
        
        # Try to find timestamped files
        model_files = [f for f in os.listdir('.') if f.startswith('personalized_asl_model_') and f.endswith('.pkl')]
        if model_files:
            # Get the most recent model
            latest_model = max(model_files)
            timestamp = latest_model.split('_')[-1].split('.')[0]
            
            try:
                self.model = joblib.load(latest_model)
                self.scaler = joblib.load(f'personalized_asl_scaler_{timestamp}.pkl')
                self.label_encoder = joblib.load(f'personalized_asl_encoder_{timestamp}.pkl')
                
                with open(f'personalized_asl_info_{timestamp}.json', 'r') as f:
                    self.model_info = json.load(f)
                
                print("✅ Personalized model loaded successfully!")
                print(f"   Model: {self.model_info['model_name']}")
                print(f"   Accuracy: {self.model_info['accuracy']:.4f} ({self.model_info['accuracy']*100:.2f}%)")
                return
                
            except Exception as e:
                print(f"❌ Error loading timestamped model files: {e}")
        
        print("❌ No personalized model found!")
        print("Please run the following steps:")
        print("1. python collect_real_asl_data.py  # Collect your sign data")
        print("2. python train_personalized_asl.py  # Train your model")
        print("3. python personalized_asl_recognition.py  # Use your model")
    
    def extract_features(self, landmarks):
        """Extract features (same as in data collection)"""
        if not landmarks:
            return None
            
        # Convert landmarks to numpy array
        points = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
        
        features = []
        
        # 1. Raw landmark positions (63 features)
        features.extend(points.flatten())
        
        # 2. Distances between all fingertips and palm center (5 features)
        palm_center = np.mean([points[i] for i in [0, 5, 9, 13, 17]], axis=0)
        fingertips = [4, 8, 12, 16, 20]
        for tip in fingertips:
            dist = np.linalg.norm(points[tip] - palm_center)
            features.append(dist)
        
        # 3. Distances between consecutive fingertips (4 features)
        for i in range(len(fingertips)-1):
            dist = np.linalg.norm(points[fingertips[i]] - points[fingertips[i+1]])
            features.append(dist)
        
        # 4. Finger extension ratios (4 features)
        finger_joints = [(5,6,7,8), (9,10,11,12), (13,14,15,16), (17,18,19,20)]
        for joints in finger_joints:
            mcp, pip, dip, tip = joints
            tip_dist = np.linalg.norm(points[tip] - points[mcp])
            pip_dist = np.linalg.norm(points[pip] - points[mcp])
            ratio = tip_dist / (pip_dist + 1e-8)
            features.append(ratio)
        
        # 5. Thumb-to-finger distances (4 features)
        thumb_tip = points[4]
        for finger_tip in [8, 12, 16, 20]:
            dist = np.linalg.norm(thumb_tip - points[finger_tip])
            features.append(dist)
        
        # 6. Hand orientation features (3 features)
        wrist_to_middle = points[9] - points[0]
        features.extend(wrist_to_middle)
        
        # 7. Finger angles (8 features)
        for joints in finger_joints:
            mcp, pip, dip, tip = joints
            # Angle at PIP joint
            v1 = points[mcp] - points[pip]
            v2 = points[dip] - points[pip]
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
            angle = np.arccos(np.clip(cos_angle, -1, 1))
            features.append(angle)
            
            # Angle at DIP joint
            v1 = points[pip] - points[dip]
            v2 = points[tip] - points[dip]
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
            angle = np.arccos(np.clip(cos_angle, -1, 1))
            features.append(angle)
        
        return np.array(features)
    
    def predict_letter(self, landmarks):
        """Predict ASL letter using personalized model"""
        if self.model is None:
            return 'No Model', 0.0
        
        # Extract features
        features = self.extract_features(landmarks)
        if features is None:
            return 'No Hand', 0.0
        
        try:
            # Scale features
            features_scaled = self.scaler.transform([features])
            
            # Predict
            prediction = self.model.predict(features_scaled)[0]
            probabilities = self.model.predict_proba(features_scaled)[0]
            
            # Get letter and confidence
            letter = self.label_encoder.inverse_transform([prediction])[0]
            confidence = probabilities[prediction]
            
            return letter, confidence
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return 'Error', 0.0
    
    def get_stable_prediction(self, landmarks):
        """Get stable prediction with temporal smoothing"""
        letter, confidence = self.predict_letter(landmarks)
        
        # Add to prediction history
        current_time = time.time()
        self.predictions.append((letter, confidence, current_time))
        
        # Get recent high-confidence predictions
        recent_predictions = [
            (l, c) for l, c, t in self.predictions 
            if current_time - t < 0.5 and c > self.confidence_threshold
        ]
        
        if len(recent_predictions) >= 2:  # Lowered from 3 to 2 for faster response
            # Find most common high-confidence prediction
            letters = [l for l, c in recent_predictions]
            most_common = max(set(letters), key=letters.count)
            
            if letters.count(most_common) >= 1:  # Lowered from 2 to 1
                # Calculate average confidence
                confidences = [c for l, c in recent_predictions if l == most_common]
                avg_confidence = np.mean(confidences)
                return most_common, min(avg_confidence, 0.99)
        
        return letter, confidence
    
    def run_recognition(self):
        """Run the personalized ASL recognition system"""
        if self.model is None:
            print("❌ Cannot run without a trained model!")
            return
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Cannot open camera")
            return
        
        # High quality settings (same as data collection)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("\n🎯 Personalized ASL Recognition System")
        print("=" * 60)
        print(f"✅ Using your personalized {self.model_info['model_name']} model")
        print(f"🎯 Model accuracy: {self.model_info['accuracy']*100:.2f}%")
        print(f"📝 Recognizes: {', '.join(self.model_info['letters'])}")
        print("Press 'q' to quit, 'r' to reset predictions")
        print("=" * 60)
        
        fps_counter = 0
        fps_start = time.time()
        current_fps = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            
            self.frame_count += 1
            fps_counter += 1
            
            # Flip frame
            frame = cv2.flip(frame, 1)
            
            # Process with MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw landmarks
                    self.mp_drawing.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                        landmark_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                            color=(255, 0, 0), thickness=2, circle_radius=3),
                        connection_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                            color=(255, 255, 255), thickness=2)
                    )
                    
                    # Get prediction
                    letter, confidence = self.get_stable_prediction(hand_landmarks.landmark)
                    
                    # Draw bounding box
                    h, w, _ = frame.shape
                    x_coords = [lm.x * w for lm in hand_landmarks.landmark]
                    y_coords = [lm.y * h for lm in hand_landmarks.landmark]
                    
                    x_min, x_max = int(min(x_coords)) - 40, int(max(x_coords)) + 40
                    y_min, y_max = int(min(y_coords)) - 40, int(max(y_coords)) + 40
                    
                    # Color based on confidence
                    if confidence > 0.9:
                        color = (0, 255, 0)  # Bright green - very confident
                        thickness = 4
                    elif confidence > 0.8:
                        color = (0, 200, 0)  # Green - confident
                        thickness = 3
                    elif confidence > 0.7:
                        color = (0, 255, 255)  # Yellow - moderate
                        thickness = 2
                    else:
                        color = (128, 128, 128)  # Gray - low confidence
                        thickness = 1
                    
                    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, thickness)
                    
                    # Display prediction (lowered threshold from 0.6 to 0.4)
                    if confidence > 0.4:
                        text = f"{letter} ({confidence:.3f})"
                        font_scale = 1.5 if confidence > 0.9 else 1.2 if confidence > 0.8 else 1.0
                        cv2.putText(frame, text, (x_min, y_min - 15), 
                                  cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 3)
                    else:
                        cv2.putText(frame, "Uncertain", (x_min, y_min - 15), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            
            # Calculate FPS
            if fps_counter >= 30:
                current_time = time.time()
                current_fps = fps_counter / (current_time - fps_start)
                fps_start = current_time
                fps_counter = 0
            
            # Display system info
            cv2.putText(frame, "Personalized ASL Recognition", (20, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(frame, f"Model: {self.model_info['model_name']} ({self.model_info['accuracy']*100:.1f}%)", 
                       (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"FPS: {current_fps:.1f}", (20, 120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Instructions
            cv2.putText(frame, "Green=Very Confident, Yellow=Moderate, Gray=Uncertain", 
                       (20, frame.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(frame, "Press 'q'=quit, 'r'=reset predictions", 
                       (20, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            cv2.imshow('Personalized ASL Recognition', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.predictions.clear()
                print("Predictions reset")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Final stats
        total_time = time.time() - self.start_time
        avg_fps = self.frame_count / total_time
        print(f"\n🎯 Session Complete:")
        print(f"   Average FPS: {avg_fps:.1f}")
        print(f"   Total frames: {self.frame_count}")
        print(f"   Model accuracy: {self.model_info['accuracy']*100:.2f}%")

def main():
    system = PersonalizedASLRecognition()
    system.run_recognition()

if __name__ == "__main__":
    main()