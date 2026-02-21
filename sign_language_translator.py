import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import mediapipe as mp
from sklearn.preprocessing import LabelBinarizer
import matplotlib.pyplot as plt
import pandas as pd
import os

class SignLanguageTranslator:
    def __init__(self):
        # Initialize MediaPipe hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Initialize model variables
        self.model = None
        self.label_binarizer = LabelBinarizer()
        
        # Sign language alphabet mapping (excluding J and Z as they require motion)
        self.sign_labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 
                           'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 
                           'V', 'W', 'X', 'Y']
        
        # Initialize label binarizer with known classes
        self.label_binarizer.fit(self.sign_labels)
        
    def create_model(self):
        """Create and compile the CNN model for sign language recognition"""
        model = keras.Sequential([
            keras.layers.Conv2D(64, kernel_size=(3,3), activation='relu', input_shape=(28, 28, 1)),
            keras.layers.MaxPooling2D(pool_size=(2, 2)),
            
            keras.layers.Conv2D(64, kernel_size=(3, 3), activation='relu'),
            keras.layers.MaxPooling2D(pool_size=(2, 2)),
            
            keras.layers.Conv2D(64, kernel_size=(3, 3), activation='relu'),
            keras.layers.MaxPooling2D(pool_size=(2, 2)),
            
            keras.layers.Flatten(),
            keras.layers.Dense(128, activation='relu'),
            keras.layers.Dropout(0.20),
            
            keras.layers.Dense(24, activation='softmax')  # 24 classes (A-Y excluding J and Z)
        ])
        
        model.compile(
            loss=keras.losses.categorical_crossentropy,
            optimizer=keras.optimizers.Adam(),
            metrics=['accuracy']
        )
        
        return model
    
    def load_or_create_model(self):
        """Load existing model or create a new one"""
        model_path = 'sign_language_model.h5'
        
        if os.path.exists(model_path):
            print("Loading existing model...")
            try:
                self.model = keras.models.load_model(model_path)
                print("Model loaded successfully!")
                print("Note: If model was trained on sample data, accuracy will be poor.")
                print("For best results, train with real Sign Language MNIST dataset.")
            except Exception as e:
                print(f"Error loading model: {e}")
                print("Creating new model...")
                self.model = self.create_model()
        else:
            print("No trained model found. Using landmark analysis only.")
            print("Train a model using train_model.py for better accuracy.")
            self.model = None
            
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
        padding = 20
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(w, x_max + padding)
        y_max = min(h, y_max + padding)
        
        # Extract hand region
        hand_region = image[y_min:y_max, x_min:x_max]
        
        return hand_region, (x_min, y_min, x_max, y_max)
    
    def predict_sign(self, hand_region):
        """Predict sign language letter from hand region"""
        if self.model is None:
            return "Model not loaded", 0.0
            
        try:
            # Preprocess the hand region
            processed_region = self.preprocess_hand_region(hand_region)
            
            # Make prediction
            prediction = self.model.predict(processed_region, verbose=0)
            
            # Get the predicted class and confidence
            predicted_class_idx = np.argmax(prediction[0])
            confidence = prediction[0][predicted_class_idx]
            
            # Map to letter
            predicted_letter = self.sign_labels[predicted_class_idx]
            
            return predicted_letter, confidence
            
        except Exception as e:
            print(f"Error in prediction: {e}")
            return "Error", 0.0
    
    def analyze_hand_landmarks(self, hand_landmarks):
        """
        Improved hand landmark analysis for ASL recognition
        """
        # Get landmark positions
        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.append([lm.x, lm.y, lm.z])
        
        landmarks = np.array(landmarks)
        
        # MediaPipe hand landmark indices
        THUMB_TIP = 4
        THUMB_IP = 3
        THUMB_MCP = 2
        THUMB_CMC = 1
        INDEX_TIP = 8
        INDEX_DIP = 7
        INDEX_PIP = 6
        INDEX_MCP = 5
        MIDDLE_TIP = 12
        MIDDLE_DIP = 11
        MIDDLE_PIP = 10
        MIDDLE_MCP = 9
        RING_TIP = 16
        RING_DIP = 15
        RING_PIP = 14
        RING_MCP = 13
        PINKY_TIP = 20
        PINKY_DIP = 19
        PINKY_PIP = 18
        PINKY_MCP = 17
        WRIST = 0
        
        def distance_3d(p1, p2):
            return np.linalg.norm(landmarks[p1] - landmarks[p2])
        
        def distance_2d(p1, p2):
            return np.linalg.norm(landmarks[p1][:2] - landmarks[p2][:2])
        
        def is_finger_extended(tip, dip, pip, mcp):
            # More accurate finger extension detection using joint angles
            # Check if tip is farther from wrist than pip
            tip_dist = distance_3d(tip, WRIST)
            pip_dist = distance_3d(pip, WRIST)
            
            # Also check if the finger is straight (tip farther from mcp than pip)
            tip_to_mcp = distance_3d(tip, mcp)
            pip_to_mcp = distance_3d(pip, mcp)
            
            return tip_dist > pip_dist and tip_to_mcp > pip_to_mcp * 0.8
        
        def is_thumb_extended():
            # Thumb extension based on distance from palm center
            palm_center = (landmarks[INDEX_MCP] + landmarks[PINKY_MCP]) / 2
            thumb_dist = np.linalg.norm(landmarks[THUMB_TIP] - palm_center)
            thumb_base_dist = np.linalg.norm(landmarks[THUMB_CMC] - palm_center)
            return thumb_dist > thumb_base_dist * 1.3
        
        def fingers_touching(tip1, tip2, threshold=0.03):
            return distance_2d(tip1, tip2) < threshold
        
        def is_fist_closed():
            # Check if all fingertips are close to palm (for A and S)
            palm_center = (landmarks[INDEX_MCP] + landmarks[PINKY_MCP]) / 2
            fingertips = [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
            
            # More lenient threshold for fist detection
            for tip in fingertips:
                if np.linalg.norm(landmarks[tip] - palm_center) > 0.1:
                    return False
            return True
        
        def get_finger_curl_ratio(tip, pip, mcp):
            # Calculate how curled a finger is (0 = straight, 1 = fully curled)
            tip_to_mcp = distance_3d(tip, mcp)
            pip_to_mcp = distance_3d(pip, mcp)
            if pip_to_mcp == 0:
                return 0
            return 1 - (tip_to_mcp / (pip_to_mcp * 2))
        
        # Analyze finger states with improved detection
        thumb_extended = is_thumb_extended()
        index_extended = is_finger_extended(INDEX_TIP, INDEX_DIP, INDEX_PIP, INDEX_MCP)
        middle_extended = is_finger_extended(MIDDLE_TIP, MIDDLE_DIP, MIDDLE_PIP, MIDDLE_MCP)
        ring_extended = is_finger_extended(RING_TIP, RING_DIP, RING_PIP, RING_MCP)
        pinky_extended = is_finger_extended(PINKY_TIP, PINKY_DIP, PINKY_PIP, PINKY_MCP)
        
        # Get finger curl ratios for more nuanced detection
        index_curl = get_finger_curl_ratio(INDEX_TIP, INDEX_PIP, INDEX_MCP)
        middle_curl = get_finger_curl_ratio(MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP)
        ring_curl = get_finger_curl_ratio(RING_TIP, RING_PIP, RING_MCP)
        pinky_curl = get_finger_curl_ratio(PINKY_TIP, PINKY_PIP, PINKY_MCP)
        
        # Count extended fingers
        extended_fingers = sum([thumb_extended, index_extended, middle_extended, ring_extended, pinky_extended])
        
        # Improved ASL recognition patterns
        
        # Check for specific ASL patterns with better logic
        
        # A - Closed fist with thumb alongside (most important to get right)
        if (not index_extended and not middle_extended and not ring_extended and 
            not pinky_extended and not thumb_extended):
            # For A, fingers should be curled into palm, thumb alongside
            palm_center = (landmarks[INDEX_MCP] + landmarks[PINKY_MCP]) / 2
            
            # Check if fingertips are close to palm (fist)
            fingertip_distances = [
                np.linalg.norm(landmarks[INDEX_TIP] - palm_center),
                np.linalg.norm(landmarks[MIDDLE_TIP] - palm_center),
                np.linalg.norm(landmarks[RING_TIP] - palm_center),
                np.linalg.norm(landmarks[PINKY_TIP] - palm_center)
            ]
            
            # Check if thumb is alongside (not extended outward)
            thumb_distance = np.linalg.norm(landmarks[THUMB_TIP] - palm_center)
            
            # A: All fingertips close to palm, thumb not extended
            if max(fingertip_distances) < 0.08 and thumb_distance < 0.1:
                return 'A', 0.9
        
        # S - Similar to A but thumb is over the fingers
        if (not index_extended and not middle_extended and not ring_extended and 
            not pinky_extended):
            # Check if thumb is positioned over the fingers
            thumb_y = landmarks[THUMB_TIP][1]
            fingers_y = np.mean([landmarks[i][1] for i in [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]])
            if thumb_y < fingers_y - 0.02:  # Thumb clearly above fingers
                return 'S', 0.85
        
        # E - Fingers folded down flat (different from A)
        if (not index_extended and not middle_extended and not ring_extended and 
            not pinky_extended and not thumb_extended):
            # E has fingers folded flat, not curled into fist
            # Check if fingertips are below their MCPs (folded down)
            fingers_folded_down = (
                landmarks[INDEX_TIP][1] > landmarks[INDEX_MCP][1] and
                landmarks[MIDDLE_TIP][1] > landmarks[MIDDLE_MCP][1] and
                landmarks[RING_TIP][1] > landmarks[RING_MCP][1] and
                landmarks[PINKY_TIP][1] > landmarks[PINKY_MCP][1]
            )
            
            # Also check if fingers are more spread out than in A
            palm_center = (landmarks[INDEX_MCP] + landmarks[PINKY_MCP]) / 2
            fingertip_distances = [
                np.linalg.norm(landmarks[INDEX_TIP] - palm_center),
                np.linalg.norm(landmarks[MIDDLE_TIP] - palm_center),
                np.linalg.norm(landmarks[RING_TIP] - palm_center),
                np.linalg.norm(landmarks[PINKY_TIP] - palm_center)
            ]
            
            if fingers_folded_down and max(fingertip_distances) > 0.06:
                return 'E', 0.8
        
        # B - Four fingers extended and together, thumb folded
        if (index_extended and middle_extended and ring_extended and pinky_extended and 
            not thumb_extended):
            # Check if fingers are close together
            finger_spread = (distance_2d(INDEX_TIP, MIDDLE_TIP) + 
                           distance_2d(MIDDLE_TIP, RING_TIP) + 
                           distance_2d(RING_TIP, PINKY_TIP)) / 3
            if finger_spread < 0.04:
                return 'B', 0.85
        
        # C - Curved hand shape
        if (not index_extended and not middle_extended and not ring_extended and 
            not pinky_extended and thumb_extended):
            # Check if fingers form a curve
            avg_curl = (index_curl + middle_curl + ring_curl + pinky_curl) / 4
            if 0.3 < avg_curl < 0.7:
                return 'C', 0.8
        
        # D - Index finger up, others folded, thumb touching middle finger
        if (index_extended and not middle_extended and not ring_extended and 
            not pinky_extended):
            if fingers_touching(THUMB_TIP, MIDDLE_TIP, 0.04):
                return 'D', 0.85
        
        # F - Index and thumb touching, other fingers extended
        if (middle_extended and ring_extended and pinky_extended and
            fingers_touching(THUMB_TIP, INDEX_TIP, 0.03)):
            return 'F', 0.85
        
        # G - Index finger pointing sideways
        if (index_extended and not middle_extended and not ring_extended and 
            not pinky_extended and thumb_extended):
            # Check if index is pointing horizontally
            index_angle = landmarks[INDEX_TIP][0] - landmarks[INDEX_MCP][0]
            if abs(index_angle) > 0.05:
                return 'G', 0.8
        
        # H - Index and middle fingers extended sideways
        if (index_extended and middle_extended and not ring_extended and 
            not pinky_extended and not thumb_extended):
            # Check if fingers are horizontal and close
            if distance_2d(INDEX_TIP, MIDDLE_TIP) < 0.03:
                return 'H', 0.85
        
        # I - Pinky extended, others folded
        if (not index_extended and not middle_extended and not ring_extended and 
            pinky_extended and not thumb_extended):
            return 'I', 0.9
        
        # K - Index and middle up, thumb between them
        if (index_extended and middle_extended and not ring_extended and 
            not pinky_extended and thumb_extended):
            # Check thumb position between index and middle
            thumb_y = landmarks[THUMB_TIP][1]
            index_y = landmarks[INDEX_TIP][1]
            middle_y = landmarks[MIDDLE_TIP][1]
            if min(index_y, middle_y) < thumb_y < max(index_y, middle_y):
                return 'K', 0.8
        
        # L - Thumb and index forming L shape
        if (index_extended and not middle_extended and not ring_extended and 
            not pinky_extended and thumb_extended):
            # Check if thumb and index are perpendicular
            thumb_vec = landmarks[THUMB_TIP] - landmarks[THUMB_MCP]
            index_vec = landmarks[INDEX_TIP] - landmarks[INDEX_MCP]
            dot_product = np.dot(thumb_vec[:2], index_vec[:2])
            if abs(dot_product) < 0.02:  # Nearly perpendicular
                return 'L', 0.9
        
        # O - Thumb and index forming circle
        if fingers_touching(THUMB_TIP, INDEX_TIP, 0.025):
            return 'O', 0.85
        
        # S - Closed fist with thumb over fingers
        if is_fist_closed() and thumb_extended:
            # Check if thumb is over the fingers
            thumb_y = landmarks[THUMB_TIP][1]
            fingers_y = np.mean([landmarks[i][1] for i in [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]])
            if thumb_y < fingers_y:
                return 'S', 0.8
        
        # U - Index and middle up together
        if (index_extended and middle_extended and not ring_extended and 
            not pinky_extended and not thumb_extended):
            if distance_2d(INDEX_TIP, MIDDLE_TIP) < 0.03:
                return 'U', 0.85
        
        # V - Index and middle up, spread apart
        if (index_extended and middle_extended and not ring_extended and 
            not pinky_extended and not thumb_extended):
            if distance_2d(INDEX_TIP, MIDDLE_TIP) > 0.05:
                return 'V', 0.9
        
        # W - Index, middle, and ring up
        if (index_extended and middle_extended and ring_extended and 
            not pinky_extended and not thumb_extended):
            return 'W', 0.85
        
        # Y - Thumb and pinky extended
        if (not index_extended and not middle_extended and not ring_extended and 
            pinky_extended and thumb_extended):
            return 'Y', 0.9
        
        # Fallback based on extended finger count with better confidence
        if extended_fingers == 0:
            # When no fingers extended, default to A (most common fist)
            return 'A', 0.7
        elif extended_fingers == 1:
            if index_extended:
                return 'D', 0.6
            elif pinky_extended:
                return 'I', 0.6
            else:
                return 'A', 0.5
        elif extended_fingers == 2:
            if index_extended and middle_extended:
                # Check spread to distinguish V from U
                finger_distance = distance_2d(INDEX_TIP, MIDDLE_TIP)
                if finger_distance > 0.05:
                    return 'V', 0.7
                else:
                    return 'U', 0.7
            else:
                return 'U', 0.5
        elif extended_fingers == 3:
            return 'W', 0.6
        elif extended_fingers == 4:
            return 'B', 0.5
        elif extended_fingers == 5:
            return 'B', 0.4
        else:
            return 'Unknown', 0.3
    
    def start_translation(self):
        """Start real-time sign language translation"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
            
        print("Starting sign language translator...")
        print("Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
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
                        # Try model prediction first, fallback to landmark analysis
                        if self.model is not None:
                            model_letter, model_confidence = self.predict_sign(hand_region)
                            landmark_letter, landmark_confidence = self.analyze_hand_landmarks(hand_landmarks)
                            
                            # Use model if confidence is reasonable, otherwise use landmarks
                            if model_confidence > 0.3:
                                predicted_letter, confidence = model_letter, model_confidence
                                method = "Model"
                                color = (0, 255, 0)  # Green for model
                            else:
                                predicted_letter, confidence = landmark_letter, landmark_confidence
                                method = "Landmarks"
                                color = (0, 255, 255)  # Yellow for landmarks
                        else:
                            predicted_letter, confidence = self.analyze_hand_landmarks(hand_landmarks)
                            method = "Landmarks"
                            color = (0, 255, 255)  # Yellow for landmarks
                        
                        # Draw bounding box
                        x_min, y_min, x_max, y_max = bbox
                        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)
                        
                        # Display prediction
                        if confidence > 0.5:  # Only show if confidence is high enough
                            text = f"{predicted_letter} ({confidence:.2f}) [{method}]"
                            cv2.putText(frame, text, (x_min, y_min - 10), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                        else:
                            cv2.putText(frame, f"Uncertain [{method}]", (x_min, y_min - 10), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Display instructions and status
            cv2.putText(frame, "Show your hand sign to the camera", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, "Press 'q' to quit", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Show current method
            method_text = "Model Available" if self.model is not None else "Landmarks Only"
            method_color = (0, 255, 0) if self.model is not None else (0, 255, 255)
            cv2.putText(frame, f"Method: {method_text}", (10, frame.shape[0] - 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, method_color, 2)
            
            # Show color coding
            cv2.putText(frame, "Green=Model, Yellow=Landmarks", (10, frame.shape[0] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show frame
            cv2.imshow('Sign Language Translator', frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()

def main():
    # Create translator instance
    translator = SignLanguageTranslator()
    
    # Load or create model
    translator.load_or_create_model()
    
    # Start real-time translation
    translator.start_translation()

if __name__ == "__main__":
    main()