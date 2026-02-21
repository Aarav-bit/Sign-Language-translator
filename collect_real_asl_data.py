#!/usr/bin/env python3
"""
Real ASL Data Collection System
Collect your actual hand signs for each letter to train a personalized model
"""
import cv2
import numpy as np
import mediapipe as mp
import json
import os
from datetime import datetime
import time

class RealASLDataCollector:
    def __init__(self):
        # Initialize MediaPipe with high precision
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.9,
            min_tracking_confidence=0.8,
            model_complexity=1  # High precision
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # ASL letters to collect
        self.letters = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 
                       'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 
                       'V', 'W', 'X', 'Y']
        
        # Data storage
        self.collected_data = {}
        self.current_letter_index = 0
        self.samples_per_letter = 20  # Collect 20 samples per letter
        self.current_samples = 0
        
        # Collection state
        self.collecting = False
        self.countdown = 0
        self.last_collection_time = 0
        
        # Create data directory
        os.makedirs('real_asl_data', exist_ok=True)
        
    def extract_features(self, landmarks):
        """Extract comprehensive features from hand landmarks"""
        if not landmarks:
            return None
            
        # Convert landmarks to numpy array
        points = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
        
        features = []
        
        # 1. Raw landmark positions (63 features: 21 points × 3 coordinates)
        features.extend(points.flatten())
        
        # 2. Distances between all fingertips and palm center (5 features)
        palm_center = np.mean([points[i] for i in [0, 5, 9, 13, 17]], axis=0)
        fingertips = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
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
            # Ratio of tip-to-mcp distance vs pip-to-mcp distance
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
        # Vector from wrist to middle finger MCP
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
    
    def save_data(self):
        """Save collected data to file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f'real_asl_data/collected_data_{timestamp}.json'
        
        # Convert numpy arrays to lists for JSON serialization
        json_data = {}
        for letter, samples in self.collected_data.items():
            json_data[letter] = [sample.tolist() for sample in samples]
        
        with open(filename, 'w') as f:
            json.dump(json_data, f, indent=2)
        
        print(f"✅ Data saved to {filename}")
        
        # Also save as numpy format for easy loading
        np_filename = f'real_asl_data/collected_data_{timestamp}.npz'
        np.savez(np_filename, **self.collected_data)
        print(f"✅ Data saved to {np_filename}")
    
    def load_existing_data(self):
        """Load any existing collected data"""
        data_files = [f for f in os.listdir('real_asl_data') if f.endswith('.json')]
        if data_files:
            latest_file = max(data_files)
            try:
                with open(f'real_asl_data/{latest_file}', 'r') as f:
                    json_data = json.load(f)
                
                # Convert back to numpy arrays
                for letter, samples in json_data.items():
                    self.collected_data[letter] = [np.array(sample) for sample in samples]
                
                print(f"✅ Loaded existing data from {latest_file}")
                return True
            except:
                pass
        return False
    
    def get_current_letter(self):
        """Get the current letter being collected"""
        if self.current_letter_index < len(self.letters):
            return self.letters[self.current_letter_index]
        return None
    
    def collect_sample(self, landmarks):
        """Collect a sample for the current letter"""
        features = self.extract_features(landmarks)
        if features is None:
            return False
        
        current_letter = self.get_current_letter()
        if current_letter is None:
            return False
        
        # Initialize letter data if needed
        if current_letter not in self.collected_data:
            self.collected_data[current_letter] = []
        
        # Add sample
        self.collected_data[current_letter].append(features)
        self.current_samples += 1
        
        print(f"✅ Collected sample {self.current_samples}/{self.samples_per_letter} for letter '{current_letter}'")
        
        # Check if we have enough samples for this letter
        if self.current_samples >= self.samples_per_letter:
            self.current_letter_index += 1
            self.current_samples = 0
            self.collecting = False
            
            if self.current_letter_index < len(self.letters):
                print(f"\n🎯 Ready for next letter: {self.letters[self.current_letter_index]}")
            else:
                print("\n🎉 All letters collected!")
                self.save_data()
        
        return True
    
    def run_collection(self):
        """Run the data collection system"""
        print("🎯 Real ASL Data Collection System")
        print("=" * 60)
        print("📝 Instructions:")
        print("1. Show the letter sign clearly to the camera")
        print("2. Press SPACE to start collecting samples for current letter")
        print("3. Hold the sign steady while samples are collected")
        print("4. Move to next letter when prompted")
        print("5. Press 'q' to quit and save data")
        print("6. Press 'r' to restart current letter")
        print("=" * 60)
        
        # Load existing data if available
        self.load_existing_data()
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Cannot open camera")
            return
        
        # High quality settings
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            
            # Flip frame
            frame = cv2.flip(frame, 1)
            
            # Process with MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            
            # Get current letter
            current_letter = self.get_current_letter()
            
            if current_letter is None:
                # All letters collected
                cv2.putText(frame, "🎉 ALL LETTERS COLLECTED!", (50, 100), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
                cv2.putText(frame, "Press 'q' to finish", (50, 150), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            else:
                # Show current collection status
                progress = f"{self.current_letter_index + 1}/{len(self.letters)}"
                cv2.putText(frame, f"Letter: {current_letter} ({progress})", (50, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
                
                samples_text = f"Samples: {self.current_samples}/{self.samples_per_letter}"
                cv2.putText(frame, samples_text, (50, 100), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
                if self.collecting:
                    if self.countdown > 0:
                        cv2.putText(frame, f"Starting in {self.countdown}...", (50, 150), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    else:
                        cv2.putText(frame, "COLLECTING - Hold steady!", (50, 150), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, "Press SPACE to start collecting", (50, 150), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Draw hand landmarks
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw detailed landmarks
                    self.mp_drawing.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                        landmark_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                            color=(255, 0, 0), thickness=2, circle_radius=3),
                        connection_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                            color=(255, 255, 255), thickness=2)
                    )
                    
                    # Collect sample if in collection mode
                    if self.collecting and self.countdown == 0:
                        current_time = time.time()
                        if current_time - self.last_collection_time > 0.2:  # Collect every 200ms
                            self.collect_sample(hand_landmarks.landmark)
                            self.last_collection_time = current_time
            
            # Show instructions
            cv2.putText(frame, "Instructions: SPACE=collect, R=restart letter, Q=quit", 
                       (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Handle countdown
            if self.collecting and self.countdown > 0:
                current_time = time.time()
                if current_time - self.countdown_start > 1.0:
                    self.countdown -= 1
                    self.countdown_start = current_time
            
            cv2.imshow('Real ASL Data Collection', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' ') and current_letter and not self.collecting:
                # Start collecting
                self.collecting = True
                self.countdown = 3
                self.countdown_start = time.time()
                print(f"\n🎯 Starting collection for letter '{current_letter}' in 3 seconds...")
            elif key == ord('r') and current_letter:
                # Restart current letter
                if current_letter in self.collected_data:
                    del self.collected_data[current_letter]
                self.current_samples = 0
                self.collecting = False
                print(f"\n🔄 Restarting collection for letter '{current_letter}'")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Save final data
        if self.collected_data:
            self.save_data()
            print(f"\n✅ Collection complete! Collected data for {len(self.collected_data)} letters")
            
            # Show summary
            for letter, samples in self.collected_data.items():
                print(f"   {letter}: {len(samples)} samples")

def main():
    collector = RealASLDataCollector()
    collector.run_collection()

if __name__ == "__main__":
    main()