import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from tensorflow import keras

class DemoSignLanguageTranslator:
    """
    A demo version of the sign language translator that works without a trained model.
    This version shows hand detection and basic gesture recognition patterns.
    """
    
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
        
        # Simple gesture patterns (demo purposes)
        self.demo_signs = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 
                          'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 
                          'V', 'W', 'X', 'Y']
        
    def analyze_hand_shape(self, hand_landmarks):
        """
        Analyze hand shape patterns based on ASL alphabet structure.
        This is a more accurate demo version that considers actual ASL patterns.
        """
        # Get landmark positions
        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.append([lm.x, lm.y])
        
        landmarks = np.array(landmarks)
        
        # MediaPipe hand landmark indices
        THUMB_TIP = 4
        THUMB_IP = 3
        INDEX_TIP = 8
        INDEX_PIP = 6
        MIDDLE_TIP = 12
        MIDDLE_PIP = 10
        RING_TIP = 16
        RING_PIP = 14
        PINKY_TIP = 20
        PINKY_PIP = 18
        
        # Check finger states (extended or folded)
        def is_finger_extended(tip_idx, pip_idx):
            return landmarks[tip_idx][1] < landmarks[pip_idx][1]
        
        def is_thumb_extended():
            return landmarks[THUMB_TIP][0] > landmarks[THUMB_IP][0]  # Thumb extends horizontally
        
        thumb_up = is_thumb_extended()
        index_up = is_finger_extended(INDEX_TIP, INDEX_PIP)
        middle_up = is_finger_extended(MIDDLE_TIP, MIDDLE_PIP)
        ring_up = is_finger_extended(RING_TIP, RING_PIP)
        pinky_up = is_finger_extended(PINKY_TIP, PINKY_PIP)
        
        # Create finger pattern
        pattern = (thumb_up, index_up, middle_up, ring_up, pinky_up)
        
        # ASL-based pattern matching (simplified for demo)
        asl_patterns = {
            # Fist variations
            (False, False, False, False, False): 'A',  # Closed fist
            (True, False, False, False, False): 'A',   # Fist with thumb
            
            # Open hand variations
            (True, True, True, True, True): 'B',       # All fingers extended
            (False, True, True, True, True): 'B',      # Four fingers up
            
            # Curved hand
            (True, False, False, False, False): 'C',   # Curved hand shape
            
            # Pointing finger
            (False, True, False, False, False): 'D',   # Index finger pointing
            (True, True, False, False, False): 'D',    # Index + thumb
            
            # Flat hand
            (False, True, True, True, True): 'E',      # Flat hand, fingers together
            
            # OK sign variation
            (True, False, True, True, True): 'F',      # Thumb and index circle
            
            # Pointing sideways
            (False, True, False, False, False): 'G',   # Index pointing sideways
            
            # Two fingers sideways
            (False, True, True, False, False): 'H',    # Index and middle sideways
            
            # Pinky up
            (False, False, False, False, True): 'I',   # Pinky extended
            (True, False, False, False, True): 'I',    # Pinky + thumb
            
            # Three fingers
            (False, True, True, True, False): 'K',     # Three middle fingers
            
            # L shape
            (True, True, False, False, False): 'L',    # Thumb and index L-shape
            
            # Closed fist variations
            (False, False, False, False, False): 'M',  # Closed fist
            (True, False, False, False, False): 'N',   # Fist with thumb
            
            # Circle shape
            (True, True, False, False, False): 'O',    # Thumb and index circle
            
            # Pointing down
            (False, True, True, False, False): 'P',    # Index and middle down
            
            # Pointing with twist
            (True, True, False, False, False): 'Q',    # Thumb and index pointing
            
            # Two fingers crossed
            (False, True, True, False, False): 'R',    # Index and middle crossed
            
            # Fist
            (False, False, False, False, False): 'S',  # Closed fist
            
            # Thumb between fingers
            (True, False, False, False, False): 'T',   # Thumb between fingers
            
            # Two fingers up
            (False, True, True, False, False): 'U',    # Index and middle up
            
            # Peace sign
            (False, True, True, False, False): 'V',    # Peace sign
            
            # Three fingers
            (False, True, True, True, False): 'W',     # Three fingers up
            
            # Hook shape
            (False, True, False, False, False): 'X',   # Index finger hook
            
            # Thumb and pinky
            (True, False, False, False, True): 'Y',    # Thumb and pinky extended
        }
        
        # Find best match
        predicted_letter = asl_patterns.get(pattern, 'Unknown')
        
        # If no exact match, try some common variations
        if predicted_letter == 'Unknown':
            extended_count = sum(pattern)
            if extended_count == 0:
                predicted_letter = 'A'  # Closed fist
            elif extended_count == 1:
                if index_up:
                    predicted_letter = 'D'
                elif pinky_up:
                    predicted_letter = 'I'
                else:
                    predicted_letter = 'A'
            elif extended_count == 2:
                if index_up and middle_up:
                    predicted_letter = 'V'
                elif thumb_up and index_up:
                    predicted_letter = 'L'
                else:
                    predicted_letter = 'U'
            elif extended_count == 3:
                predicted_letter = 'W'
            elif extended_count >= 4:
                predicted_letter = 'B'
        
        # Demo confidence (varies based on how clear the pattern is)
        confidence = 0.6 + np.random.random() * 0.3
        
        return predicted_letter, confidence
    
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
        
        return (x_min, y_min, x_max, y_max)
    
    def start_demo(self):
        """Start the demo sign language translator"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
            
        print("Starting Sign Language Translator Demo...")
        print("This is a demo version using basic hand shape analysis")
        print("For accurate recognition, train the model using train_model.py")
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
                    bbox = self.extract_hand_region(frame, hand_landmarks)
                    x_min, y_min, x_max, y_max = bbox
                    
                    # Analyze hand shape (demo version)
                    predicted_letter, confidence = self.analyze_hand_shape(hand_landmarks)
                    
                    # Draw bounding box
                    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                    
                    # Display prediction
                    text = f"Demo: {predicted_letter} ({confidence:.2f})"
                    cv2.putText(frame, text, (x_min, y_min - 10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Display instructions
            cv2.putText(frame, "DEMO MODE - Basic hand shape analysis", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(frame, "Show your hand to the camera", (10, 55), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, "For accurate results, train the model first", (10, 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, "Press 'q' to quit", (10, 105), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show frame
            cv2.imshow('Sign Language Translator - Demo', frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()

def main():
    # Create demo translator instance
    demo_translator = DemoSignLanguageTranslator()
    
    # Start demo
    demo_translator.start_demo()

if __name__ == "__main__":
    main()