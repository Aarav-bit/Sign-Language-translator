#!/usr/bin/env python3
"""
Most Accurate ASL Recognition System
Uses trained deep learning model with advanced preprocessing and ensemble methods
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
from sklearn.preprocessing import StandardScaler

class AccurateASLSystem:
    def __init__(self):
        # Initialize MediaPipe with high precision
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.9,  # High precision
            min_tracking_confidence=0.8,   # High precision
            model_complexity=1  # More accurate model
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # ASL class names
        self.class_names = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 
                           'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 
                           'V', 'W', 'X', 'Y']
        
        # Load the best available model
        self.model = None
        self.model_accuracy = 0.0
        self.load_best_model()
        
        # Advanced prediction smoothing
        self.prediction_history = deque(maxlen=12)
        self.confidence_threshold = 0.8
        
        # Feature scaler for landmark features
        self.scaler = StandardScaler()
        
        # Performance tracking
        self.frame_count = 0
        self.start_time = time.time()
        
    def load_best_model(self):
        """Load the best available trained model"""
        model_files = [
            ('best_asl_model.h5', 'Best trained model'),
            ('sign_language_model.h5', 'Standard trained model')
        ]
        
        for model_file, description in model_files:
            if os.path.exists(model_file):
                try:
                    print(f"Loading {description}: {model_file}")
                    self.model = keras.models.load_model(model_file)
                    
                    # Load model info if available
                    if os.path.exists('model_info.json'):
                        with open('model_info.json', 'r') as f:
                            model_info = json.load(f)
                            self.model_accuracy = model_info.get('accuracy', 0.0)
                    
                    print(f"✅ Model loaded successfully!")
                    if self.model_accuracy > 0:
                        print(f"   Model accuracy: {self.model_accuracy:.4f} ({self.model_accuracy*100:.2f}%)")
                    
                    # Warm up the model for faster inference
                    dummy_input = np.zeros((1, 28, 28, 1), dtype=np.float32)
                    _ = self.model.predict(dummy_input, verbose=0)
                    print("   Model warmed up for fast inference")
                    return
                    
                except Exception as e:
                    print(f"❌ Error loading {model_file}: {e}")
                    continue
        
        print("❌ No trained model found!")
        print("Please run 'python train_ultra_accurate_model.py' first")
        return
    
    def advanced_preprocessing(self, hand_region):
        """Advanced preprocessing for maximum accuracy"""
        if hand_region.size == 0:
            return None
        
        # Multiple preprocessing techniques
        processed_images = []
        
        # Method 1: Standard preprocessing
        img1 = cv2.resize(hand_region, (28, 28))
        if len(img1.shape) == 3:
            img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        img1 = img1.astype('float32') / 255.0
        processed_images.append(img1)
        
        # Method 2: Histogram equalization
        img2 = cv2.resize(hand_region, (28, 28))
        if len(img2.shape) == 3:
            img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        img2 = cv2.equalizeHist(img2.astype('uint8'))
        img2 = img2.astype('float32') / 255.0
        processed_images.append(img2)
        
        # Method 3: Gaussian blur + sharpen
        img3 = cv2.resize(hand_region, (28, 28))
        if len(img3.shape) == 3:
            img3 = cv2.cvtColor(img3, cv2.COLOR_BGR2GRAY)
        img3 = cv2.GaussianBlur(img3, (3, 3), 0)
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        img3 = cv2.filter2D(img3, -1, kernel)
        img3 = np.clip(img3, 0, 255).astype('float32') / 255.0
        processed_images.append(img3)
        
        # Method 4: Edge enhancement
        img4 = cv2.resize(hand_region, (28, 28))
        if len(img4.shape) == 3:
            img4 = cv2.cvtColor(img4, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(img4, 50, 150)
        img4 = img4.astype('float32') / 255.0
        edges = edges.astype('float32') / 255.0
        img4 = np.maximum(img4, edges * 0.3)  # Combine original with edges
        processed_images.append(img4)
        
        return processed_images
    
    def extract_hand_region_precise(self, image, hand_landmarks):
        """Precise hand region extraction with multiple scales"""
        h, w, _ = image.shape
        
        # Get landmark coordinates
        x_coords = [landmark.x * w for landmark in hand_landmarks.landmark]
        y_coords = [landmark.y * h for landmark in hand_landmarks.landmark]
        
        x_min, x_max = int(min(x_coords)), int(max(x_coords))
        y_min, y_max = int(min(y_coords)), int(max(y_coords))
        
        # Calculate hand size for adaptive padding
        hand_width = x_max - x_min
        hand_height = y_max - y_min
        hand_size = max(hand_width, hand_height)
        
        # Adaptive padding based on hand size
        padding = max(20, int(hand_size * 0.2))
        
        # Extract multiple regions with different paddings
        regions = []
        paddings = [padding, int(padding * 0.8), int(padding * 1.2)]
        
        for p in paddings:
            x1 = max(0, x_min - p)
            y1 = max(0, y_min - p)
            x2 = min(w, x_max + p)
            y2 = min(h, y_max + p)
            
            region = image[y1:y2, x1:x2]
            if region.size > 0:
                regions.append(region)
        
        # Return the best region (middle padding)
        best_region = regions[0] if regions else image[y_min:y_max, x_min:x_max]
        bbox = (max(0, x_min - padding), max(0, y_min - padding), 
                min(w, x_max + padding), min(h, y_max + padding))
        
        return best_region, bbox
    
    def ensemble_prediction(self, hand_region):
        """Ensemble prediction using multiple preprocessing methods"""
        if self.model is None:
            return None, 0.0
        
        try:
            # Get multiple preprocessed versions
            processed_images = self.advanced_preprocessing(hand_region)
            if not processed_images:
                return None, 0.0
            
            # Make predictions on all versions
            predictions = []
            confidences = []
            
            for img in processed_images:
                img_input = img.reshape(1, 28, 28, 1)
                pred = self.model.predict(img_input, verbose=0)
                
                predicted_class_idx = np.argmax(pred[0])
                confidence = pred[0][predicted_class_idx]
                
                predictions.append(predicted_class_idx)
                confidences.append(confidence)
            
            # Ensemble voting
            if predictions:
                # Weighted voting based on confidence
                class_votes = {}
                for pred, conf in zip(predictions, confidences):
                    if pred not in class_votes:
                        class_votes[pred] = 0
                    class_votes[pred] += conf
                
                # Get the class with highest weighted vote
                best_class = max(class_votes.keys(), key=lambda x: class_votes[x])
                ensemble_confidence = class_votes[best_class] / len(predictions)
                
                predicted_letter = self.class_names[best_class]
                return predicted_letter, float(ensemble_confidence)
            
            return None, 0.0
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return None, 0.0
    
    def extract_landmark_features(self, hand_landmarks):
        """Extract advanced features from hand landmarks"""
        landmarks = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
        
        features = []
        
        # Basic landmark positions (normalized)
        features.extend(landmarks.flatten())
        
        # Distances between key points
        key_points = [0, 4, 8, 12, 16, 20]  # Wrist, thumb, fingers
        for i in range(len(key_points)):
            for j in range(i+1, len(key_points)):
                dist = np.linalg.norm(landmarks[key_points[i]] - landmarks[key_points[j]])
                features.append(dist)
        
        # Angles between finger segments
        finger_joints = [(5,6,7,8), (9,10,11,12), (13,14,15,16), (17,18,19,20)]
        for joints in finger_joints:
            for i in range(len(joints)-2):
                v1 = landmarks[joints[i+1]] - landmarks[joints[i]]
                v2 = landmarks[joints[i+2]] - landmarks[joints[i+1]]
                
                cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
                angle = np.arccos(np.clip(cos_angle, -1, 1))
                features.append(angle)
        
        # Hand orientation and palm normal
        palm_points = [landmarks[i] for i in [0, 5, 9, 13, 17]]
        palm_center = np.mean(palm_points, axis=0)
        
        # Distances from palm center
        for i in [4, 8, 12, 16, 20]:  # Fingertips
            dist = np.linalg.norm(landmarks[i] - palm_center)
            features.append(dist)
        
        return np.array(features)
    
    def get_ultra_accurate_prediction(self, hand_landmarks, hand_region):
        """Get ultra-accurate prediction using ensemble methods"""
        predictions = []
        
        # Method 1: Deep learning model ensemble
        if self.model is not None:
            model_letter, model_confidence = self.ensemble_prediction(hand_region)
            if model_letter and model_confidence > 0.3:
                predictions.append((model_letter, model_confidence, 'Deep Learning'))
        
        # Method 2: Advanced landmark analysis (as backup)
        try:
            landmark_features = self.extract_landmark_features(hand_landmarks)
            # Simple landmark-based prediction as fallback
            landmark_letter, landmark_confidence = self.advanced_landmark_analysis(hand_landmarks)
            if landmark_confidence > 0.6:
                predictions.append((landmark_letter, landmark_confidence, 'Landmarks'))
        except:
            pass
        
        if not predictions:
            return 'Unknown', 0.0, 'None'
        
        # Choose best prediction
        predictions.sort(key=lambda x: x[1], reverse=True)
        best_letter, best_confidence, best_method = predictions[0]
        
        # Add to history for temporal smoothing
        current_time = time.time()
        self.prediction_history.append((best_letter, best_confidence, best_method, current_time))
        
        # Advanced temporal smoothing
        recent_predictions = [
            (l, c, m) for l, c, m, t in self.prediction_history 
            if current_time - t < 0.6 and c > self.confidence_threshold
        ]
        
        if len(recent_predictions) >= 3:
            # Weighted consensus
            letter_weights = {}
            for l, c, m in recent_predictions:
                if l not in letter_weights:
                    letter_weights[l] = 0
                # Weight by confidence and method
                weight = c * (1.5 if m == 'Deep Learning' else 1.0)
                letter_weights[l] += weight
            
            if letter_weights:
                consensus_letter = max(letter_weights.keys(), key=lambda x: letter_weights[x])
                consensus_confidence = min(letter_weights[consensus_letter] / len(recent_predictions), 0.99)
                
                # Determine primary method
                consensus_methods = [m for l, c, m in recent_predictions if l == consensus_letter]
                primary_method = max(set(consensus_methods), key=consensus_methods.count)
                
                return consensus_letter, consensus_confidence, primary_method
        
        return best_letter, best_confidence, best_method
    
    def advanced_landmark_analysis(self, hand_landmarks):
        """Advanced landmark analysis as fallback"""
        landmarks = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
        
        # Simple but effective finger detection
        def is_finger_up(tip, pip, mcp):
            return landmarks[tip][1] < landmarks[pip][1] and landmarks[pip][1] < landmarks[mcp][1]
        
        fingers = [
            is_finger_up(8, 6, 5),   # Index
            is_finger_up(12, 10, 9), # Middle
            is_finger_up(16, 14, 13), # Ring
            is_finger_up(20, 18, 17)  # Pinky
        ]
        
        # Thumb detection
        thumb_up = landmarks[4][0] > landmarks[3][0] if landmarks[4][0] > landmarks[0][0] else landmarks[4][0] < landmarks[3][0]
        
        finger_count = sum(fingers)
        
        # High-confidence patterns only
        if finger_count == 0 and not thumb_up:
            return 'A', 0.8
        elif finger_count == 1 and fingers[3] and not thumb_up:
            return 'I', 0.9
        elif finger_count == 1 and fingers[0] and thumb_up:
            return 'L', 0.85
        elif finger_count == 2 and fingers[0] and fingers[1] and not thumb_up:
            # Check if spread apart
            dist = np.linalg.norm(landmarks[8] - landmarks[12])
            if dist > 0.05:
                return 'V', 0.9
            else:
                return 'U', 0.8
        elif finger_count == 1 and fingers[3] and thumb_up:
            return 'Y', 0.95
        
        return 'Unknown', 0.3
    
    def run_accurate_system(self):
        """Run the most accurate ASL recognition system"""
        if self.model is None:
            print("❌ No trained model available!")
            print("Please run 'python train_ultra_accurate_model.py' first")
            return
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Camera not available")
            return
        
        # High quality camera settings
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("🎯 Most Accurate ASL Recognition System")
        print("=" * 60)
        print(f"✅ Using trained model (accuracy: {self.model_accuracy*100:.1f}%)")
        print("✅ Ensemble prediction with multiple preprocessing")
        print("✅ Advanced temporal smoothing")
        print("✅ High-precision MediaPipe settings")
        print("🎯 All 24 Letters: A B C D E F G H I K L M N O P Q R S T U V W X Y")
        print("Press 'q' to quit, 'r' to reset")
        print("=" * 60)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            self.frame_count += 1
            
            # Flip frame horizontally
            frame = cv2.flip(frame, 1)
            
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process the frame with high precision
            results = self.hands.process(rgb_frame)
            
            # Draw hand landmarks and predict sign
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw detailed landmarks
                    self.mp_drawing.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                        landmark_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                            color=(255, 0, 0), thickness=2, circle_radius=2),
                        connection_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                            color=(255, 255, 255), thickness=2)
                    )
                    
                    # Extract hand region with precision
                    hand_region, bbox = self.extract_hand_region_precise(frame, hand_landmarks)
                    
                    if hand_region.size > 0:
                        # Get ultra-accurate prediction
                        letter, confidence, method = self.get_ultra_accurate_prediction(hand_landmarks, hand_region)
                        
                        # Draw bounding box with method-specific styling
                        x_min, y_min, x_max, y_max = bbox
                        
                        # Color and thickness based on confidence and method
                        if method == 'Deep Learning':
                            if confidence > 0.9:
                                color = (0, 255, 0)  # Bright green - very confident
                                thickness = 4
                            elif confidence > 0.8:
                                color = (0, 200, 0)  # Green - confident
                                thickness = 3
                            else:
                                color = (0, 150, 0)  # Dark green - moderate
                                thickness = 2
                        else:
                            color = (0, 255, 255)  # Yellow - landmark analysis
                            thickness = 2
                        
                        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, thickness)
                        
                        # Display prediction with detailed info
                        if confidence > 0.7:
                            text = f"{letter} ({confidence:.3f})"
                            font_scale = 1.2 if confidence > 0.9 else 1.0
                            cv2.putText(frame, text, (x_min, y_min - 15), 
                                      cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 3)
                            
                            # Show method
                            cv2.putText(frame, method, (x_min, y_max + 25), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                        else:
                            cv2.putText(frame, "Analyzing...", (x_min, y_min - 15), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128, 128, 128), 2)
            
            # Display system information
            cv2.putText(frame, "Most Accurate ASL Recognition", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(frame, f"Model Accuracy: {self.model_accuracy*100:.1f}%", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, "Green=Deep Learning, Yellow=Landmarks", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, "Press 'q'=quit, 'r'=reset", (10, frame.shape[0] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show frame
            cv2.imshow('Most Accurate ASL Recognition', frame)
            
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
        print(f"\n🎯 Accurate System Performance:")
        print(f"   Average FPS: {avg_fps:.1f}")
        print(f"   Total frames: {self.frame_count}")
        print(f"   Model accuracy: {self.model_accuracy*100:.1f}%")
        print(f"   Session time: {total_time:.1f}s")

def main():
    system = AccurateASLSystem()
    system.run_accurate_system()

if __name__ == "__main__":
    main()