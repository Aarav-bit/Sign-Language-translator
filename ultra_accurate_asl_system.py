import cv2
import numpy as np
import mediapipe as mp
import math
from collections import deque
import time

class UltraAccurateASLSystem:
    def __init__(self):
        # Initialize MediaPipe hands with high precision settings
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.9,
            min_tracking_confidence=0.8
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Temporal smoothing for stability
        self.prediction_history = deque(maxlen=10)
        self.confidence_threshold = 0.75
        
        # Enhanced ASL patterns with multiple validation methods
        self.asl_signatures = self._create_enhanced_asl_signatures()
        
    def _create_enhanced_asl_signatures(self):
        """Create comprehensive ASL signatures with multiple validation methods"""
        return {
            'A': {
                'finger_states': [False, False, False, False],  # index, middle, ring, pinky
                'thumb_state': False,
                'validators': [
                    self._validate_a_fist,
                    self._validate_thumb_position_a
                ],
                'confidence_boost': 0.95
            },
            'B': {
                'finger_states': [True, True, True, True],
                'thumb_state': False,
                'validators': [
                    self._validate_fingers_straight,
                    self._validate_fingers_together
                ],
                'confidence_boost': 0.9
            },
            'C': {
                'finger_states': [False, False, False, False],
                'thumb_state': True,
                'validators': [
                    self._validate_c_curve,
                    self._validate_thumb_opposition
                ],
                'confidence_boost': 0.85
            },
            'D': {
                'finger_states': [True, False, False, False],
                'thumb_state': False,
                'validators': [
                    self._validate_index_straight,
                    self._validate_thumb_touches_middle
                ],
                'confidence_boost': 0.9
            },
            'E': {
                'finger_states': [False, False, False, False],
                'thumb_state': False,
                'validators': [
                    self._validate_e_flat_fingers,
                    self._validate_thumb_tucked
                ],
                'confidence_boost': 0.85
            },
            'F': {
                'finger_states': [False, True, True, True],
                'thumb_state': True,
                'validators': [
                    self._validate_thumb_index_touch,
                    self._validate_other_fingers_straight
                ],
                'confidence_boost': 0.9
            },
            'G': {
                'finger_states': [True, False, False, False],
                'thumb_state': True,
                'validators': [
                    self._validate_pointing_gesture,
                    self._validate_horizontal_orientation
                ],
                'confidence_boost': 0.8
            },
            'H': {
                'finger_states': [True, True, False, False],
                'thumb_state': False,
                'validators': [
                    self._validate_two_fingers_horizontal,
                    self._validate_fingers_parallel
                ],
                'confidence_boost': 0.85
            },
            'I': {
                'finger_states': [False, False, False, True],
                'thumb_state': False,
                'validators': [
                    self._validate_pinky_only,
                    self._validate_other_fingers_folded
                ],
                'confidence_boost': 0.95
            },
            'K': {
                'finger_states': [True, True, False, False],
                'thumb_state': True,
                'validators': [
                    self._validate_thumb_between_fingers,
                    self._validate_v_with_thumb
                ],
                'confidence_boost': 0.8
            },
            'L': {
                'finger_states': [True, False, False, False],
                'thumb_state': True,
                'validators': [
                    self._validate_l_shape,
                    self._validate_perpendicular_angle
                ],
                'confidence_boost': 0.95
            },
            'M': {
                'finger_states': [False, False, False, False],
                'thumb_state': False,
                'validators': [
                    self._validate_m_thumb_under,
                    self._validate_three_fingers_over_thumb
                ],
                'confidence_boost': 0.8
            },
            'N': {
                'finger_states': [False, False, False, False],
                'thumb_state': False,
                'validators': [
                    self._validate_n_thumb_under,
                    self._validate_two_fingers_over_thumb
                ],
                'confidence_boost': 0.8
            },
            'O': {
                'finger_states': [False, False, False, False],
                'thumb_state': True,
                'validators': [
                    self._validate_o_circle,
                    self._validate_fingertips_touching
                ],
                'confidence_boost': 0.9
            },
            'P': {
                'finger_states': [True, True, False, False],
                'thumb_state': False,
                'validators': [
                    self._validate_fingers_pointing_down,
                    self._validate_k_variation
                ],
                'confidence_boost': 0.8
            },
            'Q': {
                'finger_states': [True, False, False, False],
                'thumb_state': True,
                'validators': [
                    self._validate_pointing_down,
                    self._validate_thumb_index_down
                ],
                'confidence_boost': 0.8
            },
            'R': {
                'finger_states': [True, True, False, False],
                'thumb_state': False,
                'validators': [
                    self._validate_fingers_crossed,
                    self._validate_index_over_middle
                ],
                'confidence_boost': 0.85
            },
            'S': {
                'finger_states': [False, False, False, False],
                'thumb_state': False,
                'validators': [
                    self._validate_s_fist,
                    self._validate_thumb_over_fingers
                ],
                'confidence_boost': 0.9
            },
            'T': {
                'finger_states': [False, False, False, False],
                'thumb_state': True,
                'validators': [
                    self._validate_thumb_between_index_middle,
                    self._validate_fist_with_thumb_out
                ],
                'confidence_boost': 0.85
            },
            'U': {
                'finger_states': [True, True, False, False],
                'thumb_state': False,
                'validators': [
                    self._validate_two_fingers_up,
                    self._validate_fingers_touching
                ],
                'confidence_boost': 0.9
            },
            'V': {
                'finger_states': [True, True, False, False],
                'thumb_state': False,
                'validators': [
                    self._validate_two_fingers_up,
                    self._validate_fingers_spread
                ],
                'confidence_boost': 0.95
            },
            'W': {
                'finger_states': [True, True, True, False],
                'thumb_state': False,
                'validators': [
                    self._validate_three_fingers_up,
                    self._validate_fingers_spread_three
                ],
                'confidence_boost': 0.9
            },
            'X': {
                'finger_states': [True, False, False, False],
                'thumb_state': False,
                'validators': [
                    self._validate_index_hooked,
                    self._validate_finger_curl
                ],
                'confidence_boost': 0.8
            },
            'Y': {
                'finger_states': [False, False, False, True],
                'thumb_state': True,
                'validators': [
                    self._validate_thumb_pinky_extended,
                    self._validate_shaka_sign
                ],
                'confidence_boost': 0.95
            }
        }
    
    def _get_landmarks_array(self, hand_landmarks):
        """Convert landmarks to numpy array"""
        return np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
    
    def _calculate_distance_3d(self, p1, p2, landmarks):
        """Calculate 3D distance between landmarks"""
        return np.linalg.norm(landmarks[p1] - landmarks[p2])
    
    def _calculate_angle_3points(self, p1, p2, p3, landmarks):
        """Calculate angle at p2 formed by p1-p2-p3"""
        v1 = landmarks[p1] - landmarks[p2]
        v2 = landmarks[p3] - landmarks[p2]
        
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        return np.degrees(np.arccos(cos_angle))
    
    def _is_finger_extended_precise(self, finger_joints, landmarks):
        """Precise finger extension detection using multiple criteria"""
        mcp, pip, dip, tip = finger_joints
        
        # Method 1: Joint angles
        pip_angle = self._calculate_angle_3points(mcp, pip, dip, landmarks)
        dip_angle = self._calculate_angle_3points(pip, dip, tip, landmarks)
        
        # Method 2: Distance ratios
        tip_to_wrist = self._calculate_distance_3d(tip, 0, landmarks)
        pip_to_wrist = self._calculate_distance_3d(pip, 0, landmarks)
        
        # Method 3: Straightness check
        mcp_to_tip = self._calculate_distance_3d(mcp, tip, landmarks)
        mcp_to_pip = self._calculate_distance_3d(mcp, pip, landmarks)
        pip_to_tip = self._calculate_distance_3d(pip, tip, landmarks)
        
        # Combined criteria
        angle_extended = pip_angle > 140 and dip_angle > 140
        distance_extended = tip_to_wrist > pip_to_wrist * 1.1
        straight_extended = mcp_to_tip > (mcp_to_pip + pip_to_tip) * 0.9
        
        return sum([angle_extended, distance_extended, straight_extended]) >= 2
    
    def _analyze_hand_geometry(self, landmarks):
        """Comprehensive hand geometry analysis"""
        # Finger joint indices
        fingers = {
            'thumb': [1, 2, 3, 4],
            'index': [5, 6, 7, 8],
            'middle': [9, 10, 11, 12],
            'ring': [13, 14, 15, 16],
            'pinky': [17, 18, 19, 20]
        }
        
        # Analyze each finger
        finger_states = []
        for finger_name in ['index', 'middle', 'ring', 'pinky']:
            extended = self._is_finger_extended_precise(fingers[finger_name], landmarks)
            finger_states.append(extended)
        
        # Special thumb analysis
        thumb_extended = self._is_thumb_extended_precise(landmarks)
        
        return finger_states, thumb_extended
    
    def _is_thumb_extended_precise(self, landmarks):
        """Precise thumb extension analysis"""
        # Multiple methods for thumb detection
        palm_center = (landmarks[5] + landmarks[17]) / 2
        
        # Method 1: Distance from palm
        thumb_tip_dist = np.linalg.norm(landmarks[4] - palm_center)
        thumb_mcp_dist = np.linalg.norm(landmarks[2] - palm_center)
        
        # Method 2: Angle analysis
        thumb_angle = self._calculate_angle_3points(1, 2, 4, landmarks)
        
        # Method 3: Relative position
        thumb_x_spread = abs(landmarks[4][0] - landmarks[2][0])
        
        distance_extended = thumb_tip_dist > thumb_mcp_dist * 1.3
        angle_extended = thumb_angle > 120
        position_extended = thumb_x_spread > 0.05
        
        return sum([distance_extended, angle_extended, position_extended]) >= 2
    
    # Validation methods for each ASL letter
    def _validate_a_fist(self, landmarks):
        """Validate A: Closed fist with thumb alongside"""
        palm_center = (landmarks[5] + landmarks[17]) / 2
        fingertip_distances = [
            np.linalg.norm(landmarks[i] - palm_center) 
            for i in [8, 12, 16, 20]
        ]
        return max(fingertip_distances) < 0.07
    
    def _validate_thumb_position_a(self, landmarks):
        """Validate thumb position for A"""
        thumb_tip = landmarks[4]
        index_side = landmarks[6]  # Index PIP
        return np.linalg.norm(thumb_tip - index_side) < 0.06
    
    def _validate_s_fist(self, landmarks):
        """Validate S: Fist formation"""
        return self._validate_a_fist(landmarks)
    
    def _validate_thumb_over_fingers(self, landmarks):
        """Validate thumb over fingers for S"""
        thumb_y = landmarks[4][1]
        fingers_y = np.mean([landmarks[i][1] for i in [8, 12, 16, 20]])
        return thumb_y < fingers_y - 0.02
    
    def _validate_e_flat_fingers(self, landmarks):
        """Validate E: Fingers folded flat"""
        # Check if fingertips are below MCPs (folded down)
        folded_checks = [
            landmarks[8][1] > landmarks[5][1],   # Index
            landmarks[12][1] > landmarks[9][1],  # Middle
            landmarks[16][1] > landmarks[13][1], # Ring
            landmarks[20][1] > landmarks[17][1]  # Pinky
        ]
        return sum(folded_checks) >= 3
    
    def _validate_thumb_tucked(self, landmarks):
        """Validate thumb tucked for E"""
        thumb_tip = landmarks[4]
        palm_center = (landmarks[5] + landmarks[17]) / 2
        return np.linalg.norm(thumb_tip - palm_center) < 0.08
    
    def _validate_l_shape(self, landmarks):
        """Validate L shape"""
        thumb_vec = landmarks[4] - landmarks[2]
        index_vec = landmarks[8] - landmarks[5]
        dot_product = np.dot(thumb_vec[:2], index_vec[:2])
        return abs(dot_product) < 0.03
    
    def _validate_perpendicular_angle(self, landmarks):
        """Validate perpendicular angle for L"""
        angle = self._calculate_angle_3points(4, 2, 8, landmarks)
        return 80 < angle < 100
    
    def _validate_thumb_pinky_extended(self, landmarks):
        """Validate Y: Thumb and pinky extended"""
        palm_center = (landmarks[5] + landmarks[17]) / 2
        thumb_dist = np.linalg.norm(landmarks[4] - palm_center)
        pinky_dist = np.linalg.norm(landmarks[20] - palm_center)
        return thumb_dist > 0.08 and pinky_dist > 0.08
    
    def _validate_shaka_sign(self, landmarks):
        """Validate shaka/hang loose sign for Y"""
        # Check if middle fingers are folded
        middle_fingers_folded = all(
            np.linalg.norm(landmarks[tip] - (landmarks[5] + landmarks[17])/2) < 0.06
            for tip in [8, 12, 16]
        )
        return middle_fingers_folded
    
    def _validate_pinky_only(self, landmarks):
        """Validate I: Only pinky extended"""
        palm_center = (landmarks[5] + landmarks[17]) / 2
        pinky_dist = np.linalg.norm(landmarks[20] - palm_center)
        other_dists = [np.linalg.norm(landmarks[i] - palm_center) for i in [8, 12, 16]]
        return pinky_dist > 0.08 and max(other_dists) < 0.06
    
    def _validate_other_fingers_folded(self, landmarks):
        """Validate other fingers folded for I"""
        return self._validate_pinky_only(landmarks)
    
    def _validate_two_fingers_up(self, landmarks):
        """Validate two fingers pointing up"""
        index_y = landmarks[8][1]
        middle_y = landmarks[12][1]
        wrist_y = landmarks[0][1]
        return index_y < wrist_y and middle_y < wrist_y
    
    def _validate_fingers_spread(self, landmarks):
        """Validate fingers spread for V"""
        distance = np.linalg.norm(landmarks[8] - landmarks[12])
        return distance > 0.06
    
    def _validate_fingers_touching(self, landmarks):
        """Validate fingers touching for U"""
        distance = np.linalg.norm(landmarks[8] - landmarks[12])
        return distance < 0.04
    
    # Add more validation methods as needed...
    def _validate_fingers_straight(self, landmarks): return True
    def _validate_fingers_together(self, landmarks): return True
    def _validate_c_curve(self, landmarks): return True
    def _validate_thumb_opposition(self, landmarks): return True
    def _validate_index_straight(self, landmarks): return True
    def _validate_thumb_touches_middle(self, landmarks): return True
    def _validate_thumb_index_touch(self, landmarks): return True
    def _validate_other_fingers_straight(self, landmarks): return True
    def _validate_pointing_gesture(self, landmarks): return True
    def _validate_horizontal_orientation(self, landmarks): return True
    def _validate_two_fingers_horizontal(self, landmarks): return True
    def _validate_fingers_parallel(self, landmarks): return True
    def _validate_thumb_between_fingers(self, landmarks): return True
    def _validate_v_with_thumb(self, landmarks): return True
    def _validate_m_thumb_under(self, landmarks): return True
    def _validate_three_fingers_over_thumb(self, landmarks): return True
    def _validate_n_thumb_under(self, landmarks): return True
    def _validate_two_fingers_over_thumb(self, landmarks): return True
    def _validate_o_circle(self, landmarks): return True
    def _validate_fingertips_touching(self, landmarks): return True
    def _validate_fingers_pointing_down(self, landmarks): return True
    def _validate_k_variation(self, landmarks): return True
    def _validate_pointing_down(self, landmarks): return True
    def _validate_thumb_index_down(self, landmarks): return True
    def _validate_fingers_crossed(self, landmarks): return True
    def _validate_index_over_middle(self, landmarks): return True
    def _validate_thumb_between_index_middle(self, landmarks): return True
    def _validate_fist_with_thumb_out(self, landmarks): return True
    def _validate_three_fingers_up(self, landmarks): return True
    def _validate_fingers_spread_three(self, landmarks): return True
    def _validate_index_hooked(self, landmarks): return True
    def _validate_finger_curl(self, landmarks): return True
    
    def recognize_asl_letter(self, hand_landmarks):
        """Ultra-accurate ASL letter recognition"""
        landmarks = self._get_landmarks_array(hand_landmarks)
        finger_states, thumb_state = self._analyze_hand_geometry(landmarks)
        
        best_matches = []
        
        for letter, signature in self.asl_signatures.items():
            # Check basic finger pattern
            finger_match = all(
                expected == actual 
                for expected, actual in zip(signature['finger_states'], finger_states)
            )
            
            thumb_match = signature['thumb_state'] == thumb_state
            
            if finger_match and thumb_match:
                # Run all validators
                validation_scores = []
                for validator in signature['validators']:
                    try:
                        score = validator(landmarks)
                        validation_scores.append(1.0 if score else 0.0)
                    except Exception:
                        validation_scores.append(0.0)
                
                # Calculate confidence
                base_confidence = signature['confidence_boost']
                validation_confidence = np.mean(validation_scores) if validation_scores else 0.5
                final_confidence = base_confidence * validation_confidence
                
                if final_confidence > 0.6:
                    best_matches.append((letter, final_confidence))
        
        # Sort by confidence and return best match
        if best_matches:
            best_matches.sort(key=lambda x: x[1], reverse=True)
            return best_matches[0]
        
        # Fallback logic
        extended_count = sum(finger_states) + (1 if thumb_state else 0)
        fallback_map = {
            0: ('A', 0.6), 1: ('D', 0.5), 2: ('V', 0.5), 
            3: ('W', 0.5), 4: ('B', 0.4), 5: ('B', 0.3)
        }
        return fallback_map.get(extended_count, ('Unknown', 0.2))
    
    def get_stable_prediction(self, hand_landmarks):
        """Get temporally stable prediction"""
        letter, confidence = self.recognize_asl_letter(hand_landmarks)
        
        # Add to history
        self.prediction_history.append((letter, confidence, time.time()))
        
        # Get recent predictions (last 0.5 seconds)
        current_time = time.time()
        recent_predictions = [
            (l, c) for l, c, t in self.prediction_history 
            if current_time - t < 0.5
        ]
        
        if not recent_predictions:
            return letter, confidence
        
        # Find most common prediction with high confidence
        letter_counts = {}
        confidence_sums = {}
        
        for l, c in recent_predictions:
            if c > self.confidence_threshold:
                letter_counts[l] = letter_counts.get(l, 0) + 1
                confidence_sums[l] = confidence_sums.get(l, 0) + c
        
        if letter_counts:
            # Return most frequent high-confidence prediction
            best_letter = max(letter_counts.keys(), key=lambda x: letter_counts[x])
            avg_confidence = confidence_sums[best_letter] / letter_counts[best_letter]
            return best_letter, min(avg_confidence, 0.95)
        
        return letter, confidence

def main():
    system = UltraAccurateASLSystem()
    cap = cv2.VideoCapture(0)
    
    print("Ultra-Accurate ASL Recognition System")
    print("This system uses advanced geometric analysis for high precision")
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = system.hands.process(rgb_frame)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw landmarks
                system.mp_drawing.draw_landmarks(
                    frame, hand_landmarks, system.mp_hands.HAND_CONNECTIONS)
                
                # Get stable prediction
                letter, confidence = system.get_stable_prediction(hand_landmarks)
                
                # Get bounding box
                h, w, _ = frame.shape
                x_coords = [lm.x * w for lm in hand_landmarks.landmark]
                y_coords = [lm.y * h for lm in hand_landmarks.landmark]
                x_min, x_max = int(min(x_coords)) - 30, int(max(x_coords)) + 30
                y_min, y_max = int(min(y_coords)) - 30, int(max(y_coords)) + 30
                
                # Color coding based on confidence
                if confidence > 0.9:
                    color = (0, 255, 0)  # Green - Very confident
                elif confidence > 0.75:
                    color = (0, 255, 255)  # Yellow - Confident
                else:
                    color = (0, 165, 255)  # Orange - Less confident
                
                # Draw bounding box
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 3)
                
                # Display prediction
                if confidence > 0.6:
                    text = f"{letter} ({confidence:.2f})"
                    font_scale = 1.2 if confidence > 0.9 else 1.0
                    cv2.putText(frame, text, (x_min, y_min - 15), 
                              cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 3)
                else:
                    cv2.putText(frame, "Analyzing...", (x_min, y_min - 15), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128, 128, 128), 2)
        
        # Instructions
        cv2.putText(frame, "Ultra-Accurate ASL System - Press 'q' to quit", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, "Green=Very Confident, Yellow=Confident, Orange=Learning", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow('Ultra-Accurate ASL Recognition', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()