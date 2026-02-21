#!/usr/bin/env python3
"""
Download and verify the Sign Language MNIST dataset
This script will help you get the real dataset for 95%+ accuracy
"""
import os
import sys
import subprocess
import pandas as pd
import numpy as np
import requests
import zipfile
from pathlib import Path

def check_kaggle_setup():
    """Check if Kaggle API is properly set up"""
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_json = kaggle_dir / 'kaggle.json'
    
    print("=== Checking Kaggle Setup ===")
    
    if not kaggle_dir.exists():
        print(f"❌ Kaggle directory not found: {kaggle_dir}")
        return False
    
    if not kaggle_json.exists():
        print(f"❌ Kaggle API key not found: {kaggle_json}")
        return False
    
    print(f"✅ Kaggle directory exists: {kaggle_dir}")
    print(f"✅ Kaggle API key found: {kaggle_json}")
    
    # Test kaggle import
    try:
        import kaggle
        print("✅ Kaggle package is installed")
        return True
    except ImportError:
        print("❌ Kaggle package not installed")
        return False

def install_kaggle():
    """Install kaggle package"""
    print("Installing kaggle package...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle"])
        print("✅ Kaggle package installed successfully")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to install kaggle package")
        return False

def setup_kaggle_instructions():
    """Provide detailed setup instructions"""
    print("\n" + "="*60)
    print("KAGGLE API SETUP INSTRUCTIONS")
    print("="*60)
    print("1. Go to: https://www.kaggle.com/account")
    print("2. Scroll down to the 'API' section")
    print("3. Click 'Create New API Token'")
    print("4. This downloads 'kaggle.json' file")
    print("5. Move the file to:")
    print(f"   Windows: {Path.home() / '.kaggle' / 'kaggle.json'}")
    print(f"   Linux/Mac: ~/.kaggle/kaggle.json")
    print("6. Make sure the file has proper permissions")
    print("\nFor Windows users:")
    print(f"   mkdir {Path.home() / '.kaggle'}")
    print(f"   copy kaggle.json {Path.home() / '.kaggle' / 'kaggle.json'}")
    print("\n" + "="*60)

def download_with_kaggle():
    """Download dataset using Kaggle API"""
    try:
        import kaggle
        
        print("Downloading Sign Language MNIST dataset...")
        
        # Download dataset
        kaggle.api.dataset_download_files(
            'datamunge/sign-language-mnist',
            path='.',
            unzip=True
        )
        
        print("✅ Dataset downloaded successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error downloading with Kaggle API: {e}")
        return False

def download_alternative():
    """Alternative download method"""
    print("\n=== Alternative Download Method ===")
    print("Since Kaggle API setup failed, you can:")
    print("1. Go to: https://www.kaggle.com/datasets/datamunge/sign-language-mnist")
    print("2. Click the 'Download' button (requires Kaggle account)")
    print("3. Extract the zip file to this directory")
    print("4. Make sure you have these files:")
    print("   - sign_mnist_train.csv")
    print("   - sign_mnist_test.csv")
    print("\nPress Enter when you've completed the download...")
    input()

def verify_dataset():
    """Verify the downloaded dataset"""
    print("\n=== Verifying Dataset ===")
    
    train_file = 'sign_mnist_train.csv'
    test_file = 'sign_mnist_test.csv'
    
    if not os.path.exists(train_file):
        print(f"❌ Training file not found: {train_file}")
        return False
    
    if not os.path.exists(test_file):
        print(f"❌ Test file not found: {test_file}")
        return False
    
    try:
        # Load and verify training data
        train_df = pd.read_csv(train_file)
        test_df = pd.read_csv(test_file)
        
        print(f"✅ Training data: {len(train_df)} samples")
        print(f"✅ Test data: {len(test_df)} samples")
        
        # Check data structure
        expected_cols = 785  # 1 label + 784 pixels (28x28)
        if train_df.shape[1] != expected_cols:
            print(f"❌ Unexpected training data shape: {train_df.shape}")
            return False
        
        if test_df.shape[1] != expected_cols:
            print(f"❌ Unexpected test data shape: {test_df.shape}")
            return False
        
        # Check labels
        train_labels = set(train_df['label'].unique())
        test_labels = set(test_df['label'].unique())
        expected_labels = set(range(24))  # 0-23 for A-Y (excluding J,Z)
        
        if train_labels != expected_labels:
            print(f"❌ Unexpected training labels: {train_labels}")
            return False
        
        print(f"✅ Labels verified: {sorted(train_labels)}")
        print("✅ Dataset verification successful!")
        
        return True
        
    except Exception as e:
        print(f"❌ Error verifying dataset: {e}")
        return False

def create_sample_if_needed():
    """Create a small sample dataset for testing if real data not available"""
    if os.path.exists('sign_mnist_train.csv') and os.path.exists('sign_mnist_test.csv'):
        return True
    
    print("\n=== Creating Sample Dataset ===")
    print("Real dataset not found. Creating sample data for testing...")
    
    # Create sample training data
    np.random.seed(42)
    n_samples = 2400  # 100 samples per class
    n_features = 784  # 28x28 pixels
    
    # Generate random data
    X = np.random.randint(0, 256, size=(n_samples, n_features))
    y = np.repeat(range(24), n_samples // 24)
    
    # Create DataFrame
    train_data = pd.DataFrame(X, columns=[f'pixel{i}' for i in range(n_features)])
    train_data.insert(0, 'label', y)
    
    # Create test data (smaller)
    n_test = 600
    X_test = np.random.randint(0, 256, size=(n_test, n_features))
    y_test = np.repeat(range(24), n_test // 24)
    
    test_data = pd.DataFrame(X_test, columns=[f'pixel{i}' for i in range(n_features)])
    test_data.insert(0, 'label', y_test)
    
    # Save files
    train_data.to_csv('sign_mnist_train.csv', index=False)
    test_data.to_csv('sign_mnist_test.csv', index=False)
    
    print("✅ Sample dataset created")
    print("⚠️  WARNING: This is random data - accuracy will be poor!")
    print("⚠️  For real accuracy, download the actual dataset from Kaggle")
    
    return True

def main():
    print("Sign Language MNIST Dataset Setup")
    print("=" * 40)
    
    # Check if dataset already exists
    if os.path.exists('sign_mnist_train.csv') and os.path.exists('sign_mnist_test.csv'):
        print("✅ Dataset files already exist!")
        if verify_dataset():
            print("✅ Setup complete! You can now train the model.")
            return
    
    # Install kaggle if needed
    try:
        import kaggle
    except ImportError:
        if not install_kaggle():
            print("Failed to install kaggle package")
            create_sample_if_needed()
            return
    
    # Check kaggle setup
    if check_kaggle_setup():
        # Try to download with Kaggle API
        if download_with_kaggle():
            if verify_dataset():
                print("✅ Setup complete! You can now train the model.")
                return
    
    # If Kaggle setup failed, provide instructions
    setup_kaggle_instructions()
    
    # Ask user if they want to proceed with alternative method
    print("\nChoose an option:")
    print("1. Set up Kaggle API and try again")
    print("2. Download manually from Kaggle website")
    print("3. Create sample dataset for testing (poor accuracy)")
    
    choice = input("Enter choice (1/2/3): ").strip()
    
    if choice == "1":
        print("Please set up Kaggle API and run this script again.")
    elif choice == "2":
        download_alternative()
        if verify_dataset():
            print("✅ Setup complete! You can now train the model.")
    elif choice == "3":
        create_sample_if_needed()
    else:
        print("Invalid choice. Exiting.")

if __name__ == "__main__":
    main()