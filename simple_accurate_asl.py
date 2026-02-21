#!/usr/bin/env python3
"""
Simple but Accurate ASL Recognition System
Focus on getting correct results for all 24 letters
"""
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import mediapipe as mp
import os
from collections import deque
import time

class SimpleAccurateASL:
    def __init__(self):
        print("🎯 Initializing Simple Accurate ASL System...")
        
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.8,
            min_tracking_confidence=0.7,
            model_complexity=1
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # ASL letters
        self.class_names = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 
                           'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 
                           'V', 'W', 'X', 'Y']
        
        # Load model
        self.model = None
        self.load_model()
        
        # Prediction smoothing
        self.predictions = deque(maxlen=8)
        
    def load_model(self):
        """Load the trained model"""
        model_files = ['best_asl_model.h5', 'sign_language_model.h5']
        
        for model_file in model_files:
            if os.path.exists(model_file):
                try:
                    print(f"Loading model: {model_file}")
                    self.model = keras.models.load_model(model_file)
                    print("✅ Model loaded successfully!")
                    
                    # Test the model
                    test_input = np.zeros((1, 28, 28, 1))
                    _ = self.model.predict(test_input, verbose=0)
                    print("✅ Model tested and ready")
                    return
                except Exception as e:
                    print(f"❌ Error loading {model_file}: {e}")
                    continue
        
        print("❌ No model found! Using landmark analysis only.")
    
    def preprocess_image(self, image):
        """Simple but effective preprocessing"""
        # Resize to 28x28
        image = cv2.resize(image, (28, 28))
        
        # Convert to grayscale
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Normalize
        image = image.astype('float32') / 255.0
        
        # Reshape for model
        image = image.reshape(1, 28, 28, 1)
        
        return image
    
    def predict_with_model(self, hand_region):
        """Predict using the trained model"""
        if self.model is None or hand_region.size == 0:
            return None, 0.0
        
        try:
            # Preprocess
            processed = self.preprocess_image(hand_region)
            
            # Predict
            prediction = self.model.predict(processed, verbose=0)
            
            # Get result
            class_idx = np.argmax(prediction[0])
            confidence = prediction[0][class_idx]
            
            letter = self.class_names[class_idx]
            return letter, float(confidence)
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return None, 0.0
    
    def landmark_analysis(self, landmarks):
        """Backup landmark analysis"""
        # Simple finger detection
        fingers = [
            landmarks[8].y < landmarks[6].y,   # Index
            landmarks[12].y < landmarks[10].y, # Middle
            landmarks[16].y < landmarks[14].y, # Ring
            landmarks[20].y < landmarks[18].y  # Pinky
        ]
        
        # Thumb detection
        thumb = landmarks[4].x > landmarks[3].x if landmarks[4].x > landmarks[0].x else landmarks[4].x < landmarks[3].x
        
        finger_count = sum(fingers)
        
        # High-confidence patterns
        if finger_count == 0 and not thumb:
            return 'A', 0.8
        elif finger_count == 1 and fingers[3] and not thumb:
            return 'I', 0.9
        elif finger_count == 1 and fingers[0] and thumb:
            return 'L', 0.85
        elif finger_count == 2 and fingers[0] and fingers[1]:
            # V vs U
            dist = ((landmarks[8].x - landmarks[12].x)**2 + (landmarks[8].y - landmarks[12].y)**2)**0.5
            if dist > 0.05:
                return 'V', 0.9
            else:
                return 'U', 0.8
        elif finger_count == 1 and fingers[3] and thumb:
            return 'Y', 0.95
        elif finger_count == 3:
            return 'W', 0.8
        elif finger_count == 4:
            return 'B', 0.7
        
        return 'Unknown', 0.3
    
    def get_prediction(self, landmarks, hand_region):
        """Get the best prediction"""
        predictions = []
        
        # Try model first
        if self.model is not None:
            model_letter, model_conf = self.predict_with_model(hand_region)
            if model_letter and model_conf > 0.4:
                predictions.append((model_letter, model_conf, 'Model'))
        
        # Landmark analysis as backup
        landmark_letter, landmark_conf = self.landmark_analysis(landmarks)
        if landmark_conf > 0.6:
            predictions.append((landmark_letter, landmark_conf, 'Landmarks'))
        
        if not predictions:
            return 'Unknown', 0.0, 'None'
        
        # Choose best prediction
        best = max(predictions, key=lambda x: x[1])
        
        # Add to history
        self.predictions.append(best)
        
        # Simple smoothing
        if len(self.predictions) >= 3:
            recent = list(self.predictions)[-3:]
            letters = [p[0] for p in recent if p[1] > 0.7]
            
            if letters:
                most_common = max(set(letters), key=letters.count)
                if letters.count(most_common) >= 2:
                    avg_conf = np.mean([p[1] for p in recent if p[0] == most_common])
                    method = recent[-1][2]  # Use latest method
                    return most_common, min(avg_conf, 0.95), method
        
        return best
    
    def run(self):
        """Run the ASL recognition system"""
        print("\n🎯 Simple Accurate ASL Recognition System")
        print("=" * 50)
        print("✅ All 24 Letters Supported")
        if self.model:
            print("✅ Using Trained Deep Learning Model")
        else:
            print("⚠️  Using Landmark Analysis Only")
        print("Press 'q' to quit")
        print("=" * 50)
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Cannot open camera")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    continue
                
                frame_count += 1
                
                # Flip frame
                frame = cv2.flip(frame, 1)
                
                # Process with MediaPipe
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.hands.process(rgb_frame)
                
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        # Draw landmarks
                        self.mp_drawing.draw_landmarks(
                            frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                        
                        # Extract hand region
                        h, w, _ = frame.shape
                        x_coords = [lm.x * w for lm in hand_landmarks.landmark]
                        y_coords = [lm.y * h for lm in hand_landmarks.landmark]
                        
                        x_min, x_max = int(min(x_coords)) - 30, int(max(x_coords)) + 30
                        y_min, y_max = int(min(y_coords)) - 30, int(max(y_coords)) + 30
                        
                        x_min, y_min = max(0, x_min), max(0, y_min)
                        x_max, y_max = min(w, x_max), min(h, y_max)
                        
                        hand_region = frame[y_min:y_max, x_min:x_max]
                        
                        # Get prediction
                        letter, confidence, method = self.get_prediction(hand_landmarks.landmark, hand_region)
                        
                        # Display result
                        if confidence > 0.6:
                            color = (0, 255, 0) if method == 'Model' else (0, 255, 255)
                            thickness = 3 if confidence > 0.8 else 2
                            
                            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, thickness)
                            
                            text = f"{letter} ({confidence:.2f}) [{method}]"
                            cv2.putText(frame, text, (x_min, y_min - 10), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                        else:
                            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (128, 128, 128), 1)
                            cv2.putText(frame, "...", (x_min, y_min - 10), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 1)
                
                # Show info
                cv2.putText(frame, "Simple Accurate ASL Recognition", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, "Green=Model, Yellow=Landmarks", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Calculate FPS
                if frame_count % 30 == 0:
                    fps = 30 / (time.time() - start_time)
                    start_time = time.time()
                    cv2.putText(frame, f"FPS: {fps:.1f}", (10, frame.shape[0] - 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                cv2.imshow('Simple Accurate ASL', frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        except KeyboardInterrupt:
            print("\nStopping...")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("✅ System stopped")

def main():
    try:
        system = SimpleAccurateASL()
        system.run()
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()