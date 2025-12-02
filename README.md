# CNN Image Classification on CIFAR-10

## 📋 Project Overview
This project demonstrates a robust end-to-end workflow for building, training, optimizing, and deploying a Convolutional Neural Network (CNN) to classify images from the CIFAR-10 dataset. The model identifies objects across 10 classes: Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, and Truck.

The project emphasizes best practices in:
- **Data Preprocessing**: Normalization and augmentation.
- **Model Architecture**: Custom CNN design with regularization.
- **Hyperparameter Tuning**: Using Keras Tuner for optimal performance.
- **Scalability**: Distributed training strategies.
- **Deployment**: Serving the model via a Flask REST API.
- **CI/CD**: Automated testing with GitHub Actions.

---

## 🛠️ How I Built This

This section details the journey from problem definition to a deployed model.

### 1. Problem Definition & Data Exploration
The goal was to classify low-resolution (32x32) RGB images into 10 distinct categories.
- **Dataset**: CIFAR-10 (50,000 training images, 10,000 test images).
- **Challenge**: The small size of images makes feature extraction challenging, requiring a deep enough network to capture patterns but regularized enough to prevent overfitting.

### 2. Data Preprocessing Strategy
To ensure the model learns effectively:
- **Normalization**: Pixel values (0-255) were scaled to the [0, 1] range to speed up convergence.
- **Data Augmentation**: To combat overfitting, I implemented random transformations (rotation, shifts, flips, zoom) using `ImageDataGenerator`. This artificially expands the training set and helps the model generalize to unseen data.

### 3. Designing the CNN Architecture
I designed a custom sequential model (`src/cnn_model.py`) with the following logic:
- **Convolutional Layers**: Used to extract spatial features. I started with 32 filters and increased to 64 and 128 in deeper layers to capture increasingly complex patterns.
- **Activation**: `ReLU` was chosen for its efficiency and ability to mitigate the vanishing gradient problem.
- **Pooling**: `MaxPooling2D` reduces spatial dimensions, lowering computational cost and controlling overfitting.
- **Regularization**:
    - **Batch Normalization**: Applied after convolutions to stabilize learning.
    - **Dropout**: Randomly drops neurons during training to prevent reliance on specific features.
- **Classification Head**: A Flatten layer followed by a Dense layer and a final Softmax output layer for 10-class probability distribution.

### 4. Training & Optimization
- **Optimizer**: `Adam` was selected for its adaptive learning rate capabilities.
- **Callbacks**:
    - `EarlyStopping`: Stops training when validation loss stops improving to save time and prevent overfitting.
    - `ModelCheckpoint`: Saves only the best model.
    - `ReduceLROnPlateau`: Lowers the learning rate when the model gets stuck, allowing for fine-grained weight updates.
- **Hyperparameter Tuning**: I used `keras-tuner` (`hyperparameter_tuning.py`) to automate the search for the optimal number of filters, dropout rates, and learning rates.

### 5. Deployment
The final model is wrapped in a Flask API (`deploy_model.py`) to serve predictions. This allows users to send image files via HTTP requests and receive JSON predictions, simulating a real-world production environment.

---

## 🚀 Step-by-Step Guide: How to Run the Code

Follow these steps to set up, train, and use the model.

### Prerequisites
- Python 3.8+
- pip

### 1. Setup Environment

Clone the repository and navigate to the folder:
```bash
git clone <repository-url>
cd cnn_image_classification
```

Create and activate a virtual environment:
**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```
**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
# If requirements.txt is missing, install manually:
pip install tensorflow numpy matplotlib scikit-learn flask keras-tuner
```

### 2. Train the Model

To train the model from scratch with default settings:
```bash
python train_model.py
```
*Output*: The script will download the dataset, preprocess it, and start training. You will see training progress (accuracy/loss) for each epoch. The best model will be saved as `best_model.keras`.

### 3. Hyperparameter Tuning (Optional)

To search for better model configurations:
```bash
python hyperparameter_tuning.py
```
*Note*: This process can take a long time depending on your hardware.

### 4. Evaluate the Model

To run unit tests and verify model architecture:
```bash
python -m unittest discover -s . -p "test_cnn_model.py"
```

### 5. Deploy & Predict

Start the Flask API server:
```bash
python deploy_model.py
```
*Output*: `Running on http://127.0.0.1:5000/`

**Make a Prediction:**
Open a new terminal (keep the server running) and use `curl` to send an image:
```bash
curl -X POST -F "file=@sample_images.png" http://localhost:5000/predict
```
*Replace `sample_images.png` with the path to any image you want to classify.*

---

## 📂 Project Structure

```
cnn_image_classification/
├── src/
│   ├── cnn_model.py          # Model definition
│   └── data_preprocessing.py # Data loading and augmentation logic
├── train_model.py            # Main training script
├── deploy_model.py           # Flask API for deployment
├── hyperparameter_tuning.py  # Keras Tuner script
├── test_cnn_model.py         # Unit tests
├── best_model.keras          # Saved trained model
├── requirements.txt          # Dependencies
└── README.md                 # Project documentation
```
# CNN Image Classification on CIFAR-10

## 📋 Project Overview
This project demonstrates a robust end-to-end workflow for building, training, optimizing, and deploying a Convolutional Neural Network (CNN) to classify images from the CIFAR-10 dataset. The model identifies objects across 10 classes: Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, and Truck.

The project emphasizes best practices in:
- **Data Preprocessing**: Normalization and augmentation.
- **Model Architecture**: Custom CNN design with regularization.
- **Hyperparameter Tuning**: Using Keras Tuner for optimal performance.
- **Scalability**: Distributed training strategies.
- **Deployment**: Serving the model via a Flask REST API.
- **CI/CD**: Automated testing with GitHub Actions.

---

## 🛠️ How I Built This

This section details the journey from problem definition to a deployed model.

### 1. Problem Definition & Data Exploration
The goal was to classify low-resolution (32x32) RGB images into 10 distinct categories.
- **Dataset**: CIFAR-10 (50,000 training images, 10,000 test images).
- **Challenge**: The small size of images makes feature extraction challenging, requiring a deep enough network to capture patterns but regularized enough to prevent overfitting.

### 2. Data Preprocessing Strategy
To ensure the model learns effectively:
- **Normalization**: Pixel values (0-255) were scaled to the [0, 1] range to speed up convergence.
- **Data Augmentation**: To combat overfitting, I implemented random transformations (rotation, shifts, flips, zoom) using `ImageDataGenerator`. This artificially expands the training set and helps the model generalize to unseen data.

### 3. Designing the CNN Architecture
I designed a custom sequential model (`src/cnn_model.py`) with the following logic:
- **Convolutional Layers**: Used to extract spatial features. I started with 32 filters and increased to 64 and 128 in deeper layers to capture increasingly complex patterns.
- **Activation**: `ReLU` was chosen for its efficiency and ability to mitigate the vanishing gradient problem.
- **Pooling**: `MaxPooling2D` reduces spatial dimensions, lowering computational cost and controlling overfitting.
- **Regularization**:
    - **Batch Normalization**: Applied after convolutions to stabilize learning.
    - **Dropout**: Randomly drops neurons during training to prevent reliance on specific features.
- **Classification Head**: A Flatten layer followed by a Dense layer and a final Softmax output layer for 10-class probability distribution.

### 4. Training & Optimization
- **Optimizer**: `Adam` was selected for its adaptive learning rate capabilities.
- **Callbacks**:
    - `EarlyStopping`: Stops training when validation loss stops improving to save time and prevent overfitting.
    - `ModelCheckpoint`: Saves only the best model.
    - `ReduceLROnPlateau`: Lowers the learning rate when the model gets stuck, allowing for fine-grained weight updates.
- **Hyperparameter Tuning**: I used `keras-tuner` (`hyperparameter_tuning.py`) to automate the search for the optimal number of filters, dropout rates, and learning rates.

### 5. Deployment
The final model is wrapped in a Flask API (`deploy_model.py`) to serve predictions. This allows users to send image files via HTTP requests and receive JSON predictions, simulating a real-world production environment.

---

## 🚀 Step-by-Step Guide: How to Run the Code

Follow these steps to set up, train, and use the model.

### Prerequisites
- Python 3.8+
- pip

### 1. Setup Environment

Clone the repository and navigate to the folder:
```bash
git clone <repository-url>
cd cnn_image_classification
```

Create and activate a virtual environment:
**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```
**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
# If requirements.txt is missing, install manually:
pip install tensorflow numpy matplotlib scikit-learn flask keras-tuner
```

### 2. Train the Model

To train the model from scratch with default settings:
```bash
python train_model.py
```
*Output*: The script will download the dataset, preprocess it, and start training. You will see training progress (accuracy/loss) for each epoch. The best model will be saved as `best_model.keras`.

### 3. Hyperparameter Tuning (Optional)

To search for better model configurations:
```bash
python hyperparameter_tuning.py
```
*Note*: This process can take a long time depending on your hardware.

### 4. Evaluate the Model

To run unit tests and verify model architecture:
```bash
python -m unittest discover -s . -p "test_cnn_model.py"
```

### 5. Deploy & Predict

Start the Flask API server:
```bash
python deploy_model.py
```
*Output*: `Running on http://127.0.0.1:5000/`

**Make a Prediction:**
Open a new terminal (keep the server running) and use `curl` to send an image:
```bash
curl -X POST -F "file=@sample_images.png" http://localhost:5000/predict
```
*Replace `sample_images.png` with the path to any image you want to classify.*

---

## 📂 Project Structure

```
cnn_image_classification/
├── src/
│   ├── cnn_model.py          # Model definition
│   └── data_preprocessing.py # Data loading and augmentation logic
├── train_model.py            # Main training script
├── deploy_model.py           # Flask API for deployment
├── hyperparameter_tuning.py  # Keras Tuner script
├── test_cnn_model.py         # Unit tests
├── best_model.keras          # Saved trained model
├── requirements.txt          # Dependencies
└── README.md                 # Project documentation
```

## 🛡️ Security & Scalability
- **Security**: Input validation is implemented in the API to ensure only valid image files are processed. See `SECURITY.md`.
- **Scalability**: The training script supports `tf.distribute.MirroredStrategy` for multi-GPU training. See `scalability_guide.md`.

---
*Built with ❤️ using TensorFlow and Python.*
