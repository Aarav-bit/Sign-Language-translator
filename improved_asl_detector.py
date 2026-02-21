import cv2
import numpy as np
import mediapipe as mp
import math

class ImprovedASLDetector:
    def __init__(self):
        # Initialize MediaPipe hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.8,
            min_tracking_confidence=0.7
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # ASL reference patterns (more precise)
        self.asl_patterns = self._create_asl_patterns()
        
    def _create_asl_patterns(self):
        """Create reference patterns for ASL letters"""
        return {
            'A': {
                'fingers_extended': [False, False, False, False],  # index, middle, ring, pinky
                'thumb_extended': False,
                'special_checks': 'fist_with_thumb_side'
            },
            'B': {
                'fingers_extended': [True, True, True, True],
                'thumb_extended': False,
                'special_checks': 'fingers_together'
            },
            'C': {
                'fingers_extended': [False, False, False, False],
                'thumb_extended': True,
                'special_checks': 'curved_shape'
            },
            'D': {
                'fingers_extended': [True, False, False, False],
                'thumb_extended': False,
                'special_checks': 'thumb_touches_middle'
            },
            'E': {
                'fingers_extended': [False, False, False, False],
                'thumb_extended': False,
                'special_checks': 'fingers_folded_flat'
            },
            'F': {
                'fingers_extended': [False, True, True, True],
                'thumb_extended': True,
                'special_checks': 'thumb_touches_index'
            },
            'G': {
                'fingers_extended': [True, False, False, False],
                'thumb_extended': True,
                'special_checks': 'pointing_sideways'
            },
            'H': {
                'fingers_extended': [True, True, False, False],
                'thumb_extended': False,
                'special_checks': 'fingers_horizontal'
            },
            'I': {
                'fingers_extended': [False, False, False, True],
                'thumb_extended': False,
                'special_checks': 'pinky_only'
            },
            'K': {
                'fingers_extended': [True, True, False, False],
                'thumb_extended': True,
                'special_checks': 'thumb_between_fingers'
            },
            'L': {
                'fingers_extended': [True, False, False, False],
                'thumb_extended': True,
                'special_checks': 'l_shape'
            },
            'M': {
                'fingers_extended': [False, False, False, False],
                'thumb_extended': False,
                'special_checks': 'thumb_under_fingers'
            },
            'N': {
                'fingers_extended': [False, False, False, False],
                'thumb_extended': False,
                'special_checks': 'thumb_under_two_fingers'
            },
            'O': {
                'fingers_extended': [False, False, False, False],
                'thumb_extended': True,
                'special_checks': 'circle_shape'
            },
            'P': {
                'fingers_extended': [True, True, False, False],
                'thumb_extended': False,
                'special_checks': 'fingers_pointing_down'
            },
            'Q': {
                'fingers_extended': [True, False, False, False],
                'thumb_extended': True,
                'special_checks': 'pointing_down'
            },
            'R': {
                'fingers_extended': [True, True, False, False],
                'thumb_extended': False,
                'special_checks': 'fingers_crossed'
            },
            'S': {
                'fingers_extended': [False, False, False, False],
                'thumb_extended': False,
                'special_checks': 'fist_with_thumb_over'
            },
            'T': {
                'fingers_extended': [False, False, False, False],
                'thumb_extended': True,
                'special_checks': 'thumb_between_index_middle'
            },
            'U': {
                'fingers_extended': [True, True, False, False],
                'thumb_extended': False,
                'special_checks': 'fingers_together_up'
            },
            'V': {
                'fingers_extended': [True, True, False, False],
                'thumb_extended': False,
                'special_checks': 'fingers_spread_up'
            },
            'W': {
                'fingers_extended': [True, True, True, False],
                'thumb_extended': False,
                'special_checks': 'three_fingers_up'
            },
            'X': {
                'fingers_extended': [True, False, False, False],
                'thumb_extended': False,
                'special_checks': 'index_hooked'
            },
            'Y': {
                'fingers_extended': [False, False, False, True],
                'thumb_extended': True,
                'special_checks': 'thumb_pinky_extended'
            }
        }
    
    def _get_landmark_positions(self, hand_landmarks):
        """Extract landmark positions as numpy array"""
        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.append([lm.x, lm.y, lm.z])
        return np.array(landmarks)
    
    def _calculate_distance(self, p1, p2, landmarks):
        """Calculate 3D distance between two landmarks"""
        return np.linalg.norm(landmarks[p1] - landmarks[p2])
    
    def _calculate_angle(self, p1, p2, p3, landmarks):
        """Calculate angle between three points"""
        v1 = landmarks[p1] - landmarks[p2]
        v2 = landmarks[p3] - landmarks[p2]
        
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = np.arccos(cos_angle)
        return np.degrees(angle)
    
    def _is_finger_extended(self, finger_landmarks, landmarks):
        """Check if a finger is extended using angle analysis"""
        tip, dip, pip, mcp = finger_landmarks
        
        # Calculate angles at joints
        pip_angle = self._calculate_angle(mcp, pip, dip, landmarks)
        dip_angle = self._calculate_angle(pip, dip, tip, landmarks)
        
        # Extended finger has larger angles (more straight)
        return pip_angle > 140 and dip_angle > 140
    
    def _is_thumb_extended(self, landmarks):
        """Check if thumb is extended"""
        # Thumb landmarks: CMC(1), MCP(2), IP(3), TIP(4)
        thumb_landmarks = [1, 2, 3, 4]
        
        # Calculate distance from thumb tip to palm center
        palm_center = (landmarks[5] + landmarks[17]) / 2  # INDEX_MCP + PINKY_MCP
        thumb_tip_dist = np.linalg.norm(landmarks[4] - palm_center)
        thumb_mcp_dist = np.linalg.norm(landmarks[2] - palm_center)
        
        return thumb_tip_dist > thumb_mcp_dist * 1.2
    
    def _analyze_hand_shape(self, landmarks):
        """Analyze hand shape and return finger states"""
        # Finger landmark indices: [MCP, PIP, DIP, TIP]
        finger_landmarks = {
            'index': [5, 6, 7, 8],
            'middle': [9, 10, 11, 12],
            'ring': [13, 14, 15, 16],
            'pinky': [17, 18, 19, 20]
        }
        
        # Check which fingers are extended
        fingers_extended = []
        for finger in ['index', 'middle', 'ring', 'pinky']:
            extended = self._is_finger_extended(finger_landmarks[finger], landmarks)
            fingers_extended.append(extended)
        
        thumb_extended = self._is_thumb_extended(landmarks)
        
        return fingers_extended, thumb_extended
    
    def _check_special_conditions(self, condition, landmarks, fingers_extended, thumb_extended):
        """Check special conditions for specific ASL letters"""
        if condition == 'fist_with_thumb_side':
            # A: Fist with thumb alongside
            palm_center = (landmarks[5] + landmarks[17]) / 2
            thumb_dist = np.linalg.norm(landmarks[4] - palm_center)
            fingertip_dists = [np.linalg.norm(landmarks[i] - palm_center) for i in [8, 12, 16, 20]]
            return max(fingertip_dists) < 0.08 and thumb_dist < 0.09 and not thumb_extended
            
        elif condition == 'fist_with_thumb_over':
            # S: Fist with thumb over fingers
            thumb_y = landmarks[4][1]
            fingers_y = np.mean([landmarks[i][1] for i in [8, 12, 16, 20]])
            return thumb_y < fingers_y - 0.015
            
        elif condition == 'fingers_folded_flat':
            # E: Fingers folded down flat
            folded_down = all(landmarks[tip][1] > landmarks[mcp][1] for tip, mcp in [(8,5), (12,9), (16,13), (20,17)])
            palm_center = (landmarks[5] + landmarks[17]) / 2
            fingertip_dists = [np.linalg.norm(landmarks[i] - palm_center) for i in [8, 12, 16, 20]]
            return folded_down and max(fingertip_dists) > 0.06
            
        elif condition == 'fingers_together':
            # B: Four fingers together
            if not all(fingers_extended):
                return False
            distances = [
                self._calculate_distance(8, 12, landmarks),   # index-middle
                self._calculate_distance(12, 16, landmarks),  # middle-ring
                self._calculate_distance(16, 20, landmarks)   # ring-pinky
            ]
            return np.mean(distances) < 0.04
            
        elif condition == 'l_shape':
            # L: Thumb and index perpendicular
            if not (fingers_extended[0] and thumb_extended):
                return False
            thumb_vec = landmarks[4] - landmarks[2]
            index_vec = landmarks[8] - landmarks[5]
            dot_product = np.dot(thumb_vec[:2], index_vec[:2])
            return abs(dot_product) < 0.02
            
        elif condition == 'fingers_spread_up':
            # V: Two fingers spread apart
            if not (fingers_extended[0] and fingers_extended[1]):
                return False
            distance = self._calculate_distance(8, 12, landmarks)
            return distance > 0.05
            
        elif condition == 'fingers_together_up':
            # U: Two fingers together
            if not (fingers_extended[0] and fingers_extended[1]):
                return False
            distance = self._calculate_distance(8, 12, landmarks)
            return distance < 0.03
            
        elif condition == 'thumb_pinky_extended':
            # Y: Thumb and pinky extended
            return thumb_extended and fingers_extended[3] and not any(fingers_extended[:3])
            
        elif condition == 'pinky_only':
            # I: Only pinky extended
            return fingers_extended[3] and not any(fingers_extended[:3]) and not thumb_extended
            
        elif condition == 'three_fingers_up':
            # W: Index, middle, ring up
            return fingers_extended[0] and fingers_extended[1] and fingers_extended[2] and not fingers_extended[3]
        
        return True  # Default case
    
    def recognize_asl_letter(self, hand_landmarks):
        """Recognize ASL letter from hand landmarks"""
        landmarks = self._get_landmark_positions(hand_landmarks)
        fingers_extended, thumb_extended = self._analyze_hand_shape(landmarks)
        
        best_match = None
        best_confidence = 0
        
        for letter, pattern in self.asl_patterns.items():
            # Check basic finger pattern
            finger_match = all(
                expected == actual 
                for expected, actual in zip(pattern['fingers_extended'], fingers_extended)
            )
            
            thumb_match = pattern['thumb_extended'] == thumb_extended
            
            if finger_match and thumb_match:
                # Check special conditions
                special_match = self._check_special_conditions(
                    pattern['special_checks'], landmarks, fingers_extended, thumb_extended
                )
                
                if special_match:
                    confidence = 0.9
                    if confidence > best_confidence:
                        best_match = letter
                        best_confidence = confidence
        
        # Fallback logic
        if best_match is None:
            extended_count = sum(fingers_extended) + (1 if thumb_extended else 0)
            fallback_map = {
                0: 'A', 1: 'D', 2: 'V', 3: 'W', 4: 'B', 5: 'B'
            }
            best_match = fallback_map.get(extended_count, 'Unknown')
            best_confidence = 0.5
        
        return best_match, best_confidence

def main():
    detector = ImprovedASLDetector()
    cap = cv2.VideoCapture(0)
    
    print("Improved ASL Detector - Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = detector.hands.process(rgb_frame)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw landmarks
                detector.mp_drawing.draw_landmarks(
                    frame, hand_landmarks, detector.mp_hands.HAND_CONNECTIONS)
                
                # Recognize letter
                letter, confidence = detector.recognize_asl_letter(hand_landmarks)
                
                # Get bounding box
                h, w, _ = frame.shape
                x_coords = [lm.x * w for lm in hand_landmarks.landmark]
                y_coords = [lm.y * h for lm in hand_landmarks.landmark]
                x_min, x_max = int(min(x_coords)) - 20, int(max(x_coords)) + 20
                y_min, y_max = int(min(y_coords)) - 20, int(max(y_coords)) + 20
                
                # Draw results
                color = (0, 255, 0) if confidence > 0.7 else (0, 255, 255)
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)
                
                if confidence > 0.5:
                    text = f"{letter} ({confidence:.2f})"
                    cv2.putText(frame, text, (x_min, y_min - 10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # Instructions
        cv2.putText(frame, "Improved ASL Recognition - Press 'q' to quit", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow('Improved ASL Detector', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()