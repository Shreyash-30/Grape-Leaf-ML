import os
import pandas as pd
import tensorflow as tf

def load_manifests(config):
    train_df = pd.read_csv(config.TRAIN_MANIFEST)
    val_df = pd.read_csv(config.VAL_MANIFEST)
    test_df = pd.read_csv(config.TEST_MANIFEST)
    
    # Smoke test validations
    assert len(train_df) + len(val_df) + len(test_df) == 2047, "Total images must be 2047"
    assert len(train_df) == 1433, "Train images must be 1433"
    assert len(val_df) == 308, "Val images must be 308"
    assert len(test_df) == 306, "Test images must be 306"
    
    train_c = set(train_df['content_cluster_id'])
    val_c = set(val_df['content_cluster_id'])
    test_c = set(test_df['content_cluster_id'])
    
    assert len(train_c.intersection(val_c)) == 0, "Leakage Train/Val"
    assert len(train_c.intersection(test_c)) == 0, "Leakage Train/Test"
    assert len(val_c.intersection(test_c)) == 0, "Leakage Val/Test"
    
    assert len(set(val_df['final_class'])) == 4, "Val must have all 4 classes"
    assert len(set(test_df['final_class'])) == 4, "Test must have all 4 classes"
    
    return train_df, val_df, test_df

def calculate_class_weights(train_df, config):
    class_counts = train_df['final_class'].value_counts()
    total = len(train_df)
    weights = {}
    for cls_name, count in class_counts.items():
        cls_idx = config.CLASS_MAPPING[cls_name]
        weights[cls_idx] = total / (config.NUM_CLASSES * count)
    return weights

def build_tf_dataset(df, config, preprocess_fn, is_training=False):
    paths = df['canonical_path'].apply(lambda x: os.path.join(config.DATASET_ROOT, x)).values
    labels = df['final_class'].apply(lambda x: config.CLASS_MAPPING[x]).values
    
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    
    if is_training:
        dataset = dataset.shuffle(buffer_size=len(df), seed=config.SEED)
        
    def parse_image(path, label):
        image = tf.io.read_file(path)
        image = tf.image.decode_jpeg(image, channels=3)
        image = tf.image.resize(image, config.IMG_SIZE)
        return image, label
        
    dataset = dataset.map(parse_image, num_parallel_calls=tf.data.AUTOTUNE)
    
    if is_training:
        # Augmentation
        data_augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal", seed=config.SEED),
            tf.keras.layers.RandomRotation(0.055, seed=config.SEED),
            tf.keras.layers.RandomTranslation(0.1, 0.1, seed=config.SEED)
        ])
        
        dataset = dataset.map(lambda x, y: (data_augmentation(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
        
    def preprocess_wrapper(image, label):
        image = tf.cast(image, tf.float32)
        return preprocess_fn(image), label
        
    dataset = dataset.map(preprocess_wrapper, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(config.BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset
