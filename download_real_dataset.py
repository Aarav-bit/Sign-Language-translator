#!/usr/bin/env python3
"""
Download the real Sign Language MNIST dataset from Kaggle
"""
import os
import subprocess
import sys

def install_kaggle():
    """Install kaggle package if not already installed"""
    try:
        import kaggle
        print("Kaggle package already installed")
        return True
    except ImportError:
        print("Installing kaggle package...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle"])
        return True

def setup_kaggle_credentials():
    """Guide user through Kaggle API setup"""
    print("\n=== Kaggle API Setup ===")
    print("1. Go to https://www.kaggle.com/account")
    print("2. Scroll down to 'API' section")
    print("3. Click 'Create New API Token'")
    print("4. Download the kaggle.json file")
    print("5. Place it in one of these locations:")
    print("   - Windows: C:\\Users\\<username>\\.kaggle\\kaggle.json")
    print("   - Linux/Mac: ~/.kaggle/kaggle.json")
    print("6. Make sure the file permissions are set to 600 (read/write for owner only)")
    print("\nPress Enter when you've completed the setup...")
    input()

def download_dataset():
    """Download the Sign Language MNIST dataset"""
    try:
        import kaggle
        
        print("Downloading Sign Language MNIST dataset...")
        
        # Create data directory if it doesn't exist
        os.makedirs("data", exist_ok=True)
        
        # Download the dataset
        kaggle.api.dataset_download_files(
            'datamunge/sign-language-mnist',
            path='data',
            unzip=True
        )
        
        # Move files to root directory for easier access
        import shutil
        if os.path.exists('data/sign_mnist_train.csv'):
            shutil.move('data/sign_mnist_train.csv', 'sign_mnist_train.csv')
            print("✓ Training data downloaded: sign_mnist_train.csv")
            
        if os.path.exists('data/sign_mnist_test.csv'):
            shutil.move('data/sign_mnist_test.csv', 'sign_mnist_test.csv')
            print("✓ Test data downloaded: sign_mnist_test.csv")
            
        print("\n✓ Dataset downloaded successfully!")
        return True
        
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("\nAlternative method:")
        print("1. Go to: https://www.kaggle.com/datasets/datamunge/sign-language-mnist")
        print("2. Click 'Download' button")
        print("3. Extract the CSV files to this directory")
        return False

def main():
    print("=== Sign Language MNIST Dataset Downloader ===")
    
    # Check if dataset already exists
    if os.path.exists('sign_mnist_train.csv') and os.path.exists('sign_mnist_test.csv'):
        print("✓ Dataset already exists!")
        return
    
    # Install kaggle package
    if not install_kaggle():
        return
    
    # Check if kaggle credentials exist
    kaggle_config_paths = [
        os.path.expanduser("~/.kaggle/kaggle.json"),
        os.path.expanduser("~/.kaggle/kaggle.json"),
        "C:\\Users\\{}\\kaggle\\kaggle.json".format(os.getenv('USERNAME', ''))
    ]
    
    kaggle_configured = any(os.path.exists(path) for path in kaggle_config_paths)
    
    if not kaggle_configured:
        setup_kaggle_credentials()
    
    # Download dataset
    download_dataset()

if __name__ == "__main__":
    main()