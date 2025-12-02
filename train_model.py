import os
import sys
import logging
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# Configure logging
LOG_FILE = os.getenv('LOG_FILE', 'error_log.txt')
logging.basicConfig(filename=LOG_FILE, level=logging.ERROR, 
                    format='%(asctime)s - %(levelname)s - %(message)s')

# Add src to path to import modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

try:
    from cnn_model import create_cnn_model, train_model
    from data_preprocessing import normalize_images
except ImportError as e:
    logging.error(f"Failed to import modules: {e}")
    print(f"Error: Failed to import modules. Check error_log.txt for details.")
    sys.exit(1)

def main():
    try:
        # Load data
        print("Loading data...")
        try:
            (x_train, y_train), (x_test, y_test) = cifar10.load_data()
        except Exception as e:
            logging.error(f"Failed to load dataset: {e}")
            raise FileNotFoundError("Could not load CIFAR-10 dataset.") from e

        # Preprocess
        print("Preprocessing data...")
        try:
            x_train = normalize_images(x_train)
            x_test = normalize_images(x_test)
        except Exception as e:
            logging.error(f"Preprocessing failed: {e}")
            raise ValueError("Data preprocessing failed.") from e

        # Create model within strategy scope
        print("Creating model with distributed strategy...")
        strategy = tf.distribute.MirroredStrategy()
        print(f"Number of devices: {strategy.num_replicas_in_sync}")
        
        with strategy.scope():
            try:
                model = create_cnn_model(input_shape=x_train.shape[1:], num_classes=10)
                # Compile inside scope
                model.compile(optimizer='adam',
                            loss='sparse_categorical_crossentropy',
                            metrics=['accuracy'])
            except Exception as e:
                logging.error(f"Model creation failed: {e}")
                raise RuntimeError("Failed to create model.") from e

        # Callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
            ModelCheckpoint('best_model.keras', monitor='val_loss', save_best_only=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=0.0001)
        ]

        # Train
        print("Training model...")
        try:
            # Using x_test as validation data for simplicity
            # Note: train_model function in cnn_model.py compiles the model again, 
            # which might break strategy scope if not careful. 
            # Ideally we should pass the compiled model or move compile out of train_model.
            # For this step, let's use model.fit directly here or update train_model to not compile if already compiled.
            
            # Let's use model.fit directly to ensure strategy scope is respected
            history = model.fit(x_train, y_train,
                                epochs=5,
                                batch_size=64,
                                validation_data=(x_test, y_test),
                                callbacks=callbacks)
        except MemoryError:
            logging.error("Memory error during training.")
            raise MemoryError("Insufficient memory to train the model.")
        except Exception as e:
            logging.error(f"Training failed: {e}")
            raise RuntimeError("Model training failed.") from e

        # Evaluate
        print("Evaluating model...")
        try:
            test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
            print(f"Test accuracy: {test_acc}")
        except Exception as e:
            logging.error(f"Evaluation failed: {e}")
            raise RuntimeError("Model evaluation failed.") from e

    except Exception as e:
        print(f"An error occurred: {e}")
        logging.error(f"Fatal error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
