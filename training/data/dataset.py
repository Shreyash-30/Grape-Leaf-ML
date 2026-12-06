import hashlib
import re
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split


SOURCE_ID = re.compile(r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', re.IGNORECASE)


def scan_images(root, classes, *, require_source_id=False):
    root = Path(root).resolve()
    records = []
    for label in classes:
        folder = root / label
        files = sorted(path for path in folder.glob('*') if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png'})
        if not files:
            raise ValueError(f'Missing images for {label} in {folder}')
        for path in files:
            match = SOURCE_ID.search(path.name)
            if require_source_id and not match:
                raise ValueError(f'Cannot identify the original image for {path}')
            with Image.open(path) as image:
                if image.format not in {'JPEG', 'PNG'}:
                    raise ValueError(f'Unsupported image format in {path}')
                image.verify()
            records.append({
                'canonical_path': str(path),
                'final_class': label,
                'source_id': match.group().lower() if match else None,
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'augmented': path.name.lower().startswith('augmented'),
            })
    return pd.DataFrame(records)


def split_source_images(data, seed):
    data = data.copy()
    if (data.groupby('source_id')['final_class'].nunique() > 1).any():
        raise ValueError('Source image IDs occur under multiple labels.')
    if (data.groupby('sha256')['final_class'].nunique() > 1).any():
        raise ValueError('Exact duplicate images occur under multiple labels.')

    # Merge source IDs linked by an exact duplicate before splitting.
    parents = {source_id: source_id for source_id in data['source_id'].unique()}

    def group_id(source_id):
        while parents[source_id] != source_id:
            source_id = parents[source_id]
        return source_id

    duplicate_files = data[data['sha256'].duplicated(keep=False)]
    for _, duplicates in duplicate_files.groupby('sha256', sort=False):
        ids = duplicates['source_id'].unique()
        if len(ids) > 1:
            first = group_id(ids[0])
            for source_id in ids[1:]:
                parents[group_id(source_id)] = first

    data['group_id'] = data['source_id'].map(group_id)
    groups = data[['group_id', 'final_class']].drop_duplicates()
    train, held_out = train_test_split(groups, test_size=0.30, stratify=groups['final_class'], random_state=seed)
    val, test = train_test_split(held_out, test_size=0.50, stratify=held_out['final_class'], random_state=seed)

    # Keep one representative per held-out group, preferring a non-augmented file.
    representatives = data.sort_values(['augmented', 'canonical_path']).drop_duplicates('group_id')
    train_df = data[data['group_id'].isin(train['group_id'])].drop_duplicates('sha256')
    val_df = representatives[representatives['group_id'].isin(val['group_id'])]
    test_df = representatives[representatives['group_id'].isin(test['group_id'])]
    return train_df, val_df, test_df


def calculate_class_weights(train_df, config):
    counts = train_df['final_class'].value_counts()
    return {index: len(train_df) / (config.NUM_CLASSES * counts[label]) for label, index in config.CLASS_MAPPING.items()}


def build_tf_dataset(df, config, preprocess_fn, is_training=False, apply_augmentation=False):
    import tensorflow as tf

    labels = df['final_class'].map(config.CLASS_MAPPING).to_numpy()
    dataset = tf.data.Dataset.from_tensor_slices((df['canonical_path'].tolist(), labels))
    if is_training:
        dataset = dataset.shuffle(len(df), seed=config.SEED)

    def parse_image(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        return tf.image.resize(image, config.IMG_SIZE), label

    dataset = dataset.map(parse_image, num_parallel_calls=tf.data.AUTOTUNE)
    if is_training and apply_augmentation:
        from data.augmentation import get_augmentation_pipeline

        augment = get_augmentation_pipeline(config.SEED)
        dataset = dataset.map(lambda image, label: (augment(image, training=True), label))

    dataset = dataset.map(lambda image, label: (preprocess_fn(image), label), num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(config.BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
