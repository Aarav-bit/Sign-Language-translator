#!/usr/bin/env python3
"""
Train an ultra-accurate Sign Language recognition model
This script creates a state-of-the-art CNN for ASL recognition
"""
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import LabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime

class UltraAccurateASLTrainer:
    def __init__(self):
        self.model = None
        self.label_binarizer = LabelBinarizer()
        self.class_names = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 
                           'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 
                           'V', 'W', 'X', 'Y']
        
    def load_and_preprocess_data(self):
        """Load and preprocess the Sign Language MNIST dataset"""
        print("Loading dataset...")
        
        # Try to load the dataset
        try:
            train_df = pd.read_csv('sign_mnist_train.csv')
            test_df = pd.read_csv('sign_mnist_test.csv')
            print(f"✅ Loaded {len(train_df)} training samples, {len(test_df)} test samples")
        except FileNotFoundError:
            print("❌ Dataset not found!")
            print("Please run 'python download_verified_dataset.py' first")
            return None, None, None, None
        
        # Separate features and labels
        X_train = train_df.drop('label', axis=1).values
        y_train = train_df['label'].values
        X_test = test_df.drop('label', axis=1).values
        y_test = test_df['label'].values
        
        # Reshape to image format (28x28x1)
        X_train = X_train.reshape(-1, 28, 28, 1)
        X_test = X_test.reshape(-1, 28, 28, 1)
        
        # Normalize pixel values to [0, 1]
        X_train = X_train.astype('float32') / 255.0
        X_test = X_test.astype('float32') / 255.0
        
        # Check label range and adjust if needed
        print(f"Label range: {y_train.min()} to {y_train.max()}")
        unique_labels = len(np.unique(y_train))
        print(f"Number of unique labels: {unique_labels}")
        
        # Determine number of classes
        if y_train.max() == 24:  # Labels 0-24 (25 classes)
            num_classes = 25
            # Remove class 24 if it exists (since ASL only has 24 letters)
            mask_train = y_train < 24
            mask_test = y_test < 24
            X_train = X_train[mask_train]
            y_train = y_train[mask_train]
            X_test = X_test[mask_test]
            y_test = y_test[mask_test]
            num_classes = 24
            print("Filtered out class 24, keeping 0-23")
        elif y_train.max() == 23:  # Labels 0-23 (24 classes)
            num_classes = 24
        else:
            num_classes = unique_labels
        
        print(f"Using {num_classes} classes")
        print(f"Final training samples: {len(X_train)}")
        print(f"Final test samples: {len(X_test)}")
        
        # Convert labels to categorical
        y_train = keras.utils.to_categorical(y_train, num_classes)
        y_test = keras.utils.to_categorical(y_test, num_classes)
        
        print(f"✅ Data preprocessed:")
        print(f"   Training shape: {X_train.shape}")
        print(f"   Test shape: {X_test.shape}")
        print(f"   Label shape: {y_train.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def create_ultra_accurate_model(self):
        """Create a state-of-the-art CNN model for maximum accuracy"""
        model = keras.Sequential([
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second Convolutional Block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third Convolutional Block
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.25),
            
            # Dense Layers
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            # Output Layer
            layers.Dense(24, activation='softmax')
        ])
        
        # Compile with advanced optimizer
        optimizer = keras.optimizers.Adam(
            learning_rate=0.001,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-07
        )
        
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
        )
        
        return model
    
    def create_data_augmentation(self):
        """Create data augmentation for better generalization"""
        return keras.Sequential([
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomTranslation(0.1, 0.1),
            layers.RandomContrast(0.1),
        ])
    
    def train_model(self, X_train, X_test, y_train, y_test):
        """Train the ultra-accurate model"""
        print("\n=== Creating Ultra-Accurate Model ===")
        
        # Create model
        self.model = self.create_ultra_accurate_model()
        
        print("Model Architecture:")
        self.model.summary()
        
        # Create data augmentation
        data_augmentation = self.create_data_augmentation()
        
        # Callbacks for better training
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=5,
                min_lr=0.0001
            ),
            keras.callbacks.ModelCheckpoint(
                'best_asl_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Training parameters
        batch_size = 32
        epochs = 100
        
        print(f"\n=== Starting Training ===")
        print(f"Batch size: {batch_size}")
        print(f"Max epochs: {epochs}")
        print(f"Using data augmentation: Yes")
        
        # Apply data augmentation to training data
        augmented_train_data = data_augmentation(X_train)
        
        # Train the model
        history = self.model.fit(
            augmented_train_data, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_test, y_test),
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def evaluate_model(self, X_test, y_test):
        """Comprehensive model evaluation"""
        print("\n=== Model Evaluation ===")
        
        # Basic evaluation
        results = self.model.evaluate(X_test, y_test, verbose=0)
        test_loss = results[0]
        test_accuracy = results[1]
        test_top3_accuracy = results[2] if len(results) > 2 else 0
        
        print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
        print(f"Test Top-3 Accuracy: {test_top3_accuracy:.4f} ({test_top3_accuracy*100:.2f}%)")
        print(f"Test Loss: {test_loss:.4f}")
        
        # Detailed predictions
        y_pred = self.model.predict(X_test, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(y_test, axis=1)
        
        # Classification report
        print("\n=== Classification Report ===")
        report = classification_report(
            y_true_classes, y_pred_classes,
            target_names=self.class_names,
            digits=4
        )
        print(report)
        
        # Confusion matrix
        cm = confusion_matrix(y_true_classes, y_pred_classes)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title('Confusion Matrix - ASL Recognition')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Per-class accuracy
        class_accuracies = cm.diagonal() / cm.sum(axis=1)
        print("\n=== Per-Class Accuracies ===")
        for i, (class_name, accuracy) in enumerate(zip(self.class_names, class_accuracies)):
            print(f"{class_name}: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        return test_accuracy, report
    
    def plot_training_history(self, history):
        """Plot training history"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(history.history['loss'], label='Training Loss')
        axes[0, 1].plot(history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Top-3 Accuracy
        axes[1, 0].plot(history.history['top_3_accuracy'], label='Training Top-3 Accuracy')
        axes[1, 0].plot(history.history['val_top_3_accuracy'], label='Validation Top-3 Accuracy')
        axes[1, 0].set_title('Model Top-3 Accuracy')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Top-3 Accuracy')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Learning Rate (if available)
        if 'lr' in history.history:
            axes[1, 1].plot(history.history['lr'])
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_yscale('log')
            axes[1, 1].grid(True)
        else:
            axes[1, 1].text(0.5, 0.5, 'Learning Rate\nNot Available', 
                           ha='center', va='center', transform=axes[1, 1].transAxes)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, accuracy):
        """Save the trained model with metadata"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f'ultra_accurate_asl_model_{accuracy:.4f}_{timestamp}.h5'
        
        self.model.save(model_name)
        self.model.save('sign_language_model.h5')  # Standard name for compatibility
        
        print(f"\n=== Model Saved ===")
        print(f"✅ Model saved as: {model_name}")
        print(f"✅ Model saved as: sign_language_model.h5 (for compatibility)")
        
        # Save model info
        model_info = {
            'accuracy': accuracy,
            'timestamp': timestamp,
            'model_file': model_name,
            'class_names': self.class_names
        }
        
        import json
        with open('model_info.json', 'w') as f:
            json.dump(model_info, f, indent=2)
        
        print(f"✅ Model info saved as: model_info.json")

def main():
    print("Ultra-Accurate ASL Model Training")
    print("=" * 40)
    
    # Create trainer
    trainer = UltraAccurateASLTrainer()
    
    # Load and preprocess data
    X_train, X_test, y_train, y_test = trainer.load_and_preprocess_data()
    
    if X_train is None:
        return
    
    # Train model
    history = trainer.train_model(X_train, X_test, y_train, y_test)
    
    # Evaluate model
    accuracy, report = trainer.evaluate_model(X_test, y_test)
    
    # Plot training history
    trainer.plot_training_history(history)
    
    # Save model
    trainer.save_model(accuracy)
    
    print(f"\n=== Training Complete ===")
    print(f"Final Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    if accuracy > 0.95:
        print("🎉 Excellent! Model achieved >95% accuracy!")
    elif accuracy > 0.90:
        print("✅ Great! Model achieved >90% accuracy!")
    elif accuracy > 0.80:
        print("👍 Good! Model achieved >80% accuracy!")
    else:
        print("⚠️  Model accuracy is below 80%. Consider:")
        print("   - Using the real Sign Language MNIST dataset")
        print("   - Increasing training epochs")
        print("   - Adjusting model architecture")

if __name__ == "__main__":
    main()