import tensorflow as tf
from tensorflow.keras import layers, models

def create_cnn_model(input_shape=(32, 32, 3), num_classes=10):
    """
    Creates a Convolutional Neural Network model.
    
    Args:
        input_shape (tuple): Shape of the input images.
        num_classes (int): Number of classes for classification.
        
    Returns:
        model: A Keras model.
    """
    model = models.Sequential()
    
    # First Convolutional Layer
    model.add(layers.Conv2D(32, (3, 3), input_shape=input_shape))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))
    
    # Second Convolutional Layer
    model.add(layers.Conv2D(64, (3, 3)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))
    
    # Flatten layer
    model.add(layers.Flatten())
    
    # Fully connected layer
    model.add(layers.Dense(64))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Dropout(0.5))
    
    # Output layer
    model.add(layers.Dense(num_classes, activation='softmax'))
    
    return model

def train_model(model, x_train, y_train, x_val, y_val, epochs=10, batch_size=64, callbacks=None):
    """
    Trains the CNN model.
    
    Args:
        model: The Keras model to train.
        x_train: Training data.
        y_train: Training labels.
        x_val: Validation data.
        y_val: Validation labels.
        epochs (int): Number of epochs.
        batch_size (int): Batch size.
        callbacks (list): List of Keras callbacks.
        
    Returns:
        history: Training history.
    """
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    history = model.fit(x_train, y_train,
                        epochs=epochs,
                        batch_size=batch_size,
                        validation_data=(x_val, y_val),
                        callbacks=callbacks)
    return history

if __name__ == "__main__":
    model = create_cnn_model()
    model.summary()
