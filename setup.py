#!/usr/bin/env python3
"""
Setup script for Sign Language Translator
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ All packages installed successfully!")
        return True
    except subprocess.CalledProcessError:
        print("✗ Error installing packages. Please install manually:")
        print("pip install -r requirements.txt")
        return False

def check_camera():
    """Check if camera is available"""
    print("Checking camera availability...")
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            print("✓ Camera is available!")
            cap.release()
            return True
        else:
            print("✗ Camera not found. Please check your webcam connection.")
            return False
    except ImportError:
        print("✗ OpenCV not installed. Please install requirements first.")
        return False

def check_dataset():
    """Check if dataset is available"""
    print("Checking for dataset...")
    dataset_files = ['sign_mnist_train.csv', 'sign_mnist_test.csv']
    
    for file in dataset_files:
        if os.path.exists(file):
            print(f"✓ Found {file}")
            return True
    
    print("✗ Dataset not found. Please download the Sign Language MNIST dataset.")
    print("Run: python download_dataset.py for instructions")
    return False

def main():
    """Main setup function"""
    print("=" * 50)
    print("Sign Language Translator Setup")
    print("=" * 50)
    
    # Install requirements
    if not install_requirements():
        return
    
    # Check camera
    camera_ok = check_camera()
    
    # Check dataset
    dataset_ok = check_dataset()
    
    print("\n" + "=" * 50)
    print("Setup Summary:")
    print("=" * 50)
    
    if camera_ok and dataset_ok:
        print("✓ Everything is ready!")
        print("\nNext steps:")
        print("1. Train the model: python train_model.py")
        print("2. Start translator: python sign_language_translator.py")
    elif camera_ok:
        print("✓ Camera is ready!")
        print("✗ Dataset missing - you can still run the demo:")
        print("   python demo_translator.py")
        print("\nTo get full functionality:")
        print("1. Download dataset: python download_dataset.py")
        print("2. Train model: python train_model.py")
        print("3. Start translator: python sign_language_translator.py")
    else:
        print("✗ Please fix the issues above before proceeding.")
    
    print("\nFor help, see README.md")

if __name__ == "__main__":
    main()