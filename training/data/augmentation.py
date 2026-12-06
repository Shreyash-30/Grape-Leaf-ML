import tensorflow as tf

def get_augmentation_pipeline(seed=42):
    """Optional training-only augmentation pipeline."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal", seed=seed),
        tf.keras.layers.RandomRotation(0.055, seed=seed),
        tf.keras.layers.RandomTranslation(0.1, 0.1, seed=seed),
        tf.keras.layers.RandomContrast(0.1, seed=seed)
    ])
