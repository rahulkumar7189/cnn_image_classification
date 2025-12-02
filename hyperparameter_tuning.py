import os
import sys
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import keras_tuner as kt
from tensorflow.keras.datasets import cifar10

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from data_preprocessing import normalize_images

def build_model(hp):
    model = keras.Sequential()
    model.add(layers.Conv2D(
        hp.Int('conv_1_filter', min_value=32, max_value=128, step=16),
        (3, 3), activation='relu', input_shape=(32, 32, 3)
    ))
    model.add(layers.MaxPooling2D((2, 2)))
    
    model.add(layers.Conv2D(
        hp.Int('conv_2_filter', min_value=32, max_value=128, step=16),
        (3, 3), activation='relu'
    ))
    model.add(layers.MaxPooling2D((2, 2)))
    
    model.add(layers.Flatten())
    
    model.add(layers.Dense(
        hp.Int('dense_units', min_value=32, max_value=128, step=16),
        activation='relu'
    ))
    
    model.add(layers.Dense(10, activation='softmax'))
    
    model.compile(optimizer=keras.optimizers.Adam(
        hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'])
    
    return model

def main():
    print("Loading data for tuning...")
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    x_train = normalize_images(x_train)
    x_test = normalize_images(x_test)
    
    # Use a smaller subset for faster tuning in this environment
    x_train_subset = x_train[:5000]
    y_train_subset = y_train[:5000]
    x_test_subset = x_test[:1000]
    y_test_subset = y_test[:1000]
    
    tuner = kt.RandomSearch(
        build_model,
        objective='val_accuracy',
        max_trials=3, # Small number for demo
        executions_per_trial=1,
        directory='tuner_dir',
        project_name='cnn_tuning'
    )
    
    print("Starting hyperparameter search...")
    tuner.search(x_train_subset, y_train_subset, epochs=3, validation_data=(x_test_subset, y_test_subset))
    
    best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
    print(f"""
    The hyperparameter search is complete. The optimal number of units in the first densely-connected
    layer is {best_hps.get('dense_units')} and the optimal learning rate for the optimizer
    is {best_hps.get('learning_rate')}.
    """)

if __name__ == "__main__":
    main()
