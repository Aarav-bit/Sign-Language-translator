import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import LabelBinarizer
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os

def load_and_prepare_data():
    """Load and prepare the sign language dataset"""
    print("Loading dataset...")
    
    # Try to load the dataset from common locations
    data_paths = [
        'sign_mnist_train.csv',
        'sign language/sign_mnist_train.csv',
        'data/sign_mnist_train.csv',
        'sample_sign_mnist_train.csv'  # Add sample data as fallback
    ]
    
    train_data = None
    is_sample_data = False
    
    for path in data_paths:
        if os.path.exists(path):
            train_data = pd.read_csv(path)
            print(f"Loaded training data from {path}")
            if 'sample' in path:
                is_sample_data = True
                print("WARNING: Using sample/random data. Results will not be meaningful.")
                print("Download real dataset for actual training.")
            break
    
    if train_data is None:
        print("Training data not found. Please ensure you have the sign language dataset.")
        print("You can download it from: https://www.kaggle.com/datamunge/sign-language-mnist")
        return None, None, None, None
    
    # Separate labels and features
    labels = train_data['label'].values
    images = train_data.drop('label', axis=1).values
    
    # Reshape images to 28x28
    images = images.reshape(-1, 28, 28, 1)
    
    # Normalize pixel values
    images = images.astype('float32') / 255.0
    
    # Convert labels to categorical
    label_binarizer = LabelBinarizer()
    labels = label_binarizer.fit_transform(labels)
    
    print(f"Dataset shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Number of classes: {labels.shape[1]}")
    
    return images, labels, label_binarizer, train_data

def create_model(num_classes=24):
    """Create the CNN model"""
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
        
        keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        loss=keras.losses.categorical_crossentropy,
        optimizer=keras.optimizers.Adam(),
        metrics=['accuracy']
    )
    
    return model

def train_model():
    """Train the sign language recognition model"""
    # Load and prepare data
    images, labels, label_binarizer, raw_data = load_and_prepare_data()
    
    if images is None:
        return
    
    # Split the data
    x_train, x_test, y_train, y_test = train_test_split(
        images, labels, test_size=0.3, random_state=101
    )
    
    print(f"Training set: {x_train.shape}")
    print(f"Test set: {x_test.shape}")
    
    # Create model
    num_classes = labels.shape[1]
    model = create_model(num_classes)
    
    print("Model architecture:")
    model.summary()
    
    # Training parameters
    batch_size = 128
    epochs = 50
    
    print(f"Starting training with {epochs} epochs...")
    
    # Train the model
    history = model.fit(
        x_train, y_train,
        validation_data=(x_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )
    
    # Evaluate the model
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {test_accuracy:.4f}")
    
    # Save the model
    model.save('sign_language_model.h5')
    print("Model saved as 'sign_language_model.h5'")
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend(['Train', 'Validation'])
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend(['Train', 'Validation'])
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()
    
    return model, history

if __name__ == "__main__":
    train_model()