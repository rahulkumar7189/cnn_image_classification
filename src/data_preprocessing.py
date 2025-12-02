import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def normalize_images(images):
    """
    Normalizes images to the range [0, 1].
    
    Args:
        images (numpy.ndarray): Array of images.
        
    Returns:
        numpy.ndarray: Normalized images.
    """
    return images.astype('float32') / 255.0

def augment_images(x_train):
    """
    Creates an ImageDataGenerator for data augmentation.
    
    Args:
        x_train (numpy.ndarray): Training images.
        
    Returns:
        ImageDataGenerator: Configured data generator.
    """
    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1
    )
    datagen.fit(x_train)
    return datagen

def load_and_preprocess_image(image_path):
    """
    Loads and preprocesses a single image.
    
    Args:
        image_path (str): Path to the image file.
        
    Returns:
        numpy.ndarray: Preprocessed image with shape (1, 32, 32, 3).
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at {image_path}")
        
    if not image_path.lower().endswith(('.png', '.jpg', '.jpeg')):
        raise ValueError("Unsupported image format. Use PNG, JPG, or JPEG.")

    try:
        img = tf.keras.preprocessing.image.load_img(image_path, target_size=(32, 32))
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        return normalize_images(img_array)
    except Exception as e:
        raise ValueError(f"Failed to process image: {e}")

def create_dataset(x, y, batch_size=64, is_training=True):
    """
    Creates a tf.data.Dataset for efficient loading and augmentation.
    """
    dataset = tf.data.Dataset.from_tensor_slices((x, y))
    
    if is_training:
        dataset = dataset.shuffle(buffer_size=10000)
        # Simple augmentation using map
        data_augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
        ])
        dataset = dataset.map(lambda x, y: (data_augmentation(x, training=True), y), 
                              num_parallel_calls=tf.data.AUTOTUNE)
    
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
    return dataset

if __name__ == "__main__":
    # Test the functions
    from tensorflow.keras.datasets import cifar10
    print("Loading CIFAR-10 data for testing...")
    (x_train, y_train), _ = cifar10.load_data()
    
    # Test normalization
    print("Testing normalization...")
    x_train_norm = normalize_images(x_train[:10])
    print(f"Normalized range: {x_train_norm.min()} - {x_train_norm.max()}")
    
    # Test augmentation
    print("Testing augmentation...")
    datagen = augment_images(x_train[:100]) # Use a subset for speed
    print("Data augmentation generator created.")
