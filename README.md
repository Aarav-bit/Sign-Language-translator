# Sign Language Translator

A real-time sign language translator that detects hand gestures using your webcam and translates them into letters (A-Y, excluding J and Z which require motion).

## Features

- **Real-time hand detection** using MediaPipe
- **Sign language recognition** using a trained CNN model
- **Live translation** of static sign language letters
- **Visual feedback** with bounding boxes and confidence scores
- **Easy to use** interface with webcam integration

## Installation

1. **Clone or download this project**

2. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the Sign Language MNIST dataset:**
   - Go to [Kaggle Sign Language MNIST](https://www.kaggle.com/datamunge/sign-language-mnist)
   - Download the dataset
   - Extract `sign_mnist_train.csv` and `sign_mnist_test.csv` to the project directory

   Or use the Kaggle API:
   ```bash
   pip install kaggle
   kaggle datasets download -d datamunge/sign-language-mnist
   unzip sign-language-mnist.zip
   ```

## Usage

### Step 1: Train the Model

First, train the sign language recognition model:

```bash
python train_model.py
```

This will:
- Load the dataset
- Train a CNN model for 50 epochs
- Save the trained model as `sign_language_model.h5`
- Display training accuracy and loss graphs

### Step 2: Start Real-time Translation

Run the sign language translator:

```bash
python sign_language_translator.py
```

This will:
- Open your webcam
- Detect your hand in real-time
- Show the predicted sign language letter
- Display confidence scores

### Controls

- **Show your hand** to the camera in sign language positions
- **Press 'q'** to quit the application

## Supported Signs

The model recognizes the following sign language letters:
- A, B, C, D, E, F, G, H, I, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y

**Note:** J and Z are not included as they require motion, which is not supported in this static image-based model.

## Model Architecture

The CNN model consists of:
- 3 Convolutional layers with ReLU activation
- MaxPooling layers for dimensionality reduction
- Dropout layer for regularization
- Dense layers for classification
- Softmax output for 24 classes

## Files Description

- `sign_language_translator.py` - Main application for real-time translation
- `train_model.py` - Script to train the CNN model
- `download_dataset.py` - Helper script for dataset information
- `requirements.txt` - Required Python packages
- `README.md` - This file

## Troubleshooting

### Camera Issues
- Make sure your webcam is connected and working
- Try changing the camera index in `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` if you have multiple cameras

### Model Not Found
- Make sure you've run `train_model.py` first to create the model
- Check that `sign_language_model.h5` exists in the project directory

### Low Accuracy
- Ensure good lighting conditions
- Keep your hand clearly visible in the camera
- Try different hand positions and distances from the camera
- The model works best with clear, well-lit hand gestures

### Dataset Issues
- Make sure you have the correct dataset files (`sign_mnist_train.csv`)
- The dataset should be in the same directory as the scripts

## Improving the Model

To improve accuracy, you can:

1. **Increase training epochs** in `train_model.py`
2. **Add data augmentation** to increase dataset variety
3. **Adjust model architecture** for better performance
4. **Fine-tune hyperparameters** like learning rate and batch size

## Technical Details

- **Hand Detection:** MediaPipe Hands solution
- **Image Processing:** OpenCV for camera input and image manipulation
- **Deep Learning:** TensorFlow/Keras for the CNN model
- **Input Size:** 28x28 grayscale images
- **Output:** 24 classes (sign language letters)

## Requirements

- Python 3.7+
- Webcam
- Good lighting conditions
- Clear background for better hand detection

## License

This project is for educational purposes. The Sign Language MNIST dataset has its own license terms.

## Contributing

Feel free to contribute by:
- Improving the model architecture
- Adding support for more signs
- Enhancing the user interface
- Adding motion-based signs (J and Z)

## Acknowledgments

- Sign Language MNIST dataset creators
- MediaPipe team for hand detection
- TensorFlow team for the deep learning framework