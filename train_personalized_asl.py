#!/usr/bin/env python3
"""
Train Personalized ASL Model
Train a highly accurate model using your real hand sign data
"""
import numpy as np
import json
import os
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

class PersonalizedASLTrainer:
    def __init__(self):
        self.models = {
            'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42, max_depth=20),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'SVM': SVC(probability=True, random_state=42, kernel='rbf'),
            'Neural Network': MLPClassifier(hidden_layer_sizes=(200, 100, 50), random_state=42, max_iter=1000)
        }
        
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.best_model = None
        self.best_model_name = None
        self.best_accuracy = 0.0
        
        self.letters = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 
                       'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 
                       'V', 'W', 'X', 'Y']
    
    def load_collected_data(self):
        """Load the collected real ASL data"""
        print("🔍 Looking for collected data...")
        
        # Look for the most recent data file
        data_dir = 'real_asl_data'
        if not os.path.exists(data_dir):
            print("❌ No data directory found. Please run collect_real_asl_data.py first.")
            return None, None
        
        # Find the most recent JSON file
        json_files = [f for f in os.listdir(data_dir) if f.endswith('.json')]
        if not json_files:
            print("❌ No collected data found. Please run collect_real_asl_data.py first.")
            return None, None
        
        latest_file = max(json_files)
        file_path = os.path.join(data_dir, latest_file)
        
        print(f"📂 Loading data from: {latest_file}")
        
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            # Convert to numpy arrays and prepare for training
            X = []
            y = []
            
            for letter, samples in data.items():
                for sample in samples:
                    X.append(np.array(sample))
                    y.append(letter)
            
            X = np.array(X)
            y = np.array(y)
            
            print(f"✅ Loaded {len(X)} samples for {len(set(y))} letters")
            print(f"   Feature dimensions: {X.shape[1]}")
            
            # Show data distribution
            unique, counts = np.unique(y, return_counts=True)
            print("\n📊 Data distribution:")
            for letter, count in zip(unique, counts):
                print(f"   {letter}: {count} samples")
            
            return X, y
            
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return None, None
    
    def train_models(self, X, y):
        """Train multiple models and find the best one"""
        print("\n🎯 Training personalized ASL models...")
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        print(f"📊 Training set: {len(X_train)} samples")
        print(f"📊 Test set: {len(X_test)} samples")
        
        model_results = {}
        
        # Train each model
        for name, model in self.models.items():
            print(f"\n🔧 Training {name}...")
            
            try:
                # Train model
                model.fit(X_train, y_train)
                
                # Cross-validation score
                cv_scores = cross_val_score(model, X_train, y_train, cv=5)
                cv_mean = cv_scores.mean()
                cv_std = cv_scores.std()
                
                # Test accuracy
                test_pred = model.predict(X_test)
                test_accuracy = accuracy_score(y_test, test_pred)
                
                model_results[name] = {
                    'model': model,
                    'cv_mean': cv_mean,
                    'cv_std': cv_std,
                    'test_accuracy': test_accuracy,
                    'test_pred': test_pred
                }
                
                print(f"   Cross-validation: {cv_mean:.4f} (±{cv_std:.4f})")
                print(f"   Test accuracy: {test_accuracy:.4f}")
                
                # Update best model
                if test_accuracy > self.best_accuracy:
                    self.best_accuracy = test_accuracy
                    self.best_model = model
                    self.best_model_name = name
                
            except Exception as e:
                print(f"   ❌ Error training {name}: {e}")
        
        # Show results summary
        print(f"\n🏆 Best Model: {self.best_model_name}")
        print(f"🎯 Best Accuracy: {self.best_accuracy:.4f} ({self.best_accuracy*100:.2f}%)")
        
        # Detailed evaluation of best model
        if self.best_model_name in model_results:
            best_result = model_results[self.best_model_name]
            y_pred = best_result['test_pred']
            
            print(f"\n📊 Detailed Results for {self.best_model_name}:")
            
            # Classification report
            target_names = self.label_encoder.classes_
            report = classification_report(y_test, y_pred, target_names=target_names)
            print(report)
            
            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            
            plt.figure(figsize=(12, 10))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=target_names, yticklabels=target_names)
            plt.title(f'Confusion Matrix - {self.best_model_name}')
            plt.xlabel('Predicted')
            plt.ylabel('Actual')
            plt.tight_layout()
            
            # Save confusion matrix
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            plt.savefig(f'personalized_asl_confusion_matrix_{timestamp}.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        return X_test, y_test, model_results
    
    def save_model(self):
        """Save the best trained model"""
        if self.best_model is None:
            print("❌ No model to save")
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save model components
        model_filename = f'personalized_asl_model_{timestamp}.pkl'
        scaler_filename = f'personalized_asl_scaler_{timestamp}.pkl'
        encoder_filename = f'personalized_asl_encoder_{timestamp}.pkl'
        
        joblib.dump(self.best_model, model_filename)
        joblib.dump(self.scaler, scaler_filename)
        joblib.dump(self.label_encoder, encoder_filename)
        
        # Save model info
        model_info = {
            'model_name': self.best_model_name,
            'accuracy': self.best_accuracy,
            'timestamp': timestamp,
            'model_file': model_filename,
            'scaler_file': scaler_filename,
            'encoder_file': encoder_filename,
            'letters': self.letters
        }
        
        info_filename = f'personalized_asl_info_{timestamp}.json'
        with open(info_filename, 'w') as f:
            json.dump(model_info, f, indent=2)
        
        print(f"\n✅ Model saved successfully!")
        print(f"   Model: {model_filename}")
        print(f"   Scaler: {scaler_filename}")
        print(f"   Encoder: {encoder_filename}")
        print(f"   Info: {info_filename}")
        
        # Also save with standard names for easy loading
        joblib.dump(self.best_model, 'personalized_asl_model.pkl')
        joblib.dump(self.scaler, 'personalized_asl_scaler.pkl')
        joblib.dump(self.label_encoder, 'personalized_asl_encoder.pkl')
        
        with open('personalized_asl_info.json', 'w') as f:
            json.dump(model_info, f, indent=2)
        
        print(f"✅ Also saved with standard names for easy loading")
    
    def train(self):
        """Main training function"""
        print("🎯 Personalized ASL Model Training")
        print("=" * 60)
        
        # Load data
        X, y = self.load_collected_data()
        if X is None:
            return
        
        # Check if we have enough data
        unique_letters = len(set(y))
        min_samples = min([list(y).count(letter) for letter in set(y)])
        
        print(f"\n📊 Data Quality Check:")
        print(f"   Letters: {unique_letters}/24")
        print(f"   Minimum samples per letter: {min_samples}")
        
        if unique_letters < 10:
            print("⚠️  Warning: Less than 10 letters collected. Model may not be very accurate.")
        if min_samples < 5:
            print("⚠️  Warning: Some letters have very few samples. Consider collecting more data.")
        
        # Train models
        X_test, y_test, results = self.train_models(X, y)
        
        # Save best model
        self.save_model()
        
        print(f"\n🎉 Training Complete!")
        print(f"🏆 Best Model: {self.best_model_name} ({self.best_accuracy*100:.2f}% accuracy)")
        print(f"📁 Model files saved for use in recognition system")

def main():
    trainer = PersonalizedASLTrainer()
    trainer.train()

if __name__ == "__main__":
    main()