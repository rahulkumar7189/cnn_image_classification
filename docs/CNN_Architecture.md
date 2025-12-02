# CNN Architecture Details

## Overview
The Convolutional Neural Network (CNN) used in this project is designed for the CIFAR-10 image classification task. It is built using TensorFlow and Keras.

## Layer Breakdown

### 1. Convolutional Block 1
- **Conv2D**: 32 filters, 3x3 kernel size.
  - *Purpose*: Extracts low-level features like edges and corners.
  - *Input Shape*: (32, 32, 3)
- **BatchNormalization**: Normalizes the activations of the previous layer.
  - *Purpose*: Accelerates training and improves stability.
- **Activation**: ReLU (Rectified Linear Unit).
  - *Purpose*: Introduces non-linearity.
- **MaxPooling2D**: 2x2 pool size.
  - *Purpose*: Reduces spatial dimensions (downsampling) to reduce computation and control overfitting.
- **Dropout**: Rate of 0.25.
  - *Purpose*: Randomly drops units to prevent overfitting.

### 2. Convolutional Block 2
- **Conv2D**: 64 filters, 3x3 kernel size.
  - *Purpose*: Extracts higher-level features.
- **BatchNormalization**: Normalizes activations.
- **Activation**: ReLU.
- **MaxPooling2D**: 2x2 pool size.
- **Dropout**: Rate of 0.25.

### 3. Classification Head
- **Flatten**: Converts the 2D feature maps into a 1D vector.
- **Dense**: 64 units.
  - *Purpose*: Fully connected layer for classification logic.
- **BatchNormalization**: Normalizes activations.
- **Activation**: ReLU.
- **Dropout**: Rate of 0.5.
  - *Purpose*: Stronger regularization before the output layer.
- **Dense (Output)**: 10 units.
  - *Purpose*: Output probabilities for each of the 10 classes.
- **Activation**: Softmax.
  - *Purpose*: Converts outputs to a probability distribution.

## Hyperparameters
- **Optimizer**: Adam
- **Loss Function**: Sparse Categorical Crossentropy
- **Metrics**: Accuracy
