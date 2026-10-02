import os
import tensorflow as tf
from tensorflow.keras import layers, models, applications, callbacks

# Configuration
DATASET_PATH = r"C:\Users\Kalpesh Kulkarni\Downloads\archive\grape_24k_fixed"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15

def get_data_generators():
    # Preprocessing function for MobileNetV2/ResNetV2
    # This scales pixels to [-1, 1] which is required for these models
    preprocess_fn = applications.mobilenet_v2.preprocess_input

    datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=preprocess_fn,
        validation_split=0.2,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    train_gen = datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )

    val_gen = datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )
    
    return train_gen, val_gen

def build_robust_model(num_classes, mode="advanced"):
    if mode == "pretrained":
        # Baseline: MobileNetV2
        base = applications.MobileNetV2(input_shape=(*IMG_SIZE, 3), include_top=False, weights='imagenet')
        base.trainable = False
    else:
        # Advanced: ResNet50V2 (More robust for complex patterns)
        base = applications.ResNet50V2(input_shape=(*IMG_SIZE, 3), include_top=False, weights='imagenet')
        base.trainable = True
        # Freeze all layers except the last 20 for stability
        for layer in base.layers[:-20]:
            layer.trainable = False

    model = models.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    lr = 1e-4 if mode == "advanced" else 1e-3
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

if __name__ == "__main__":
    if not os.path.exists(DATASET_PATH):
        print(f"Error: Dataset not found at {DATASET_PATH}")
        exit()

    train_gen, val_gen = get_data_generators()
    num_classes = len(train_gen.class_indices)

    checkpoint_p = callbacks.ModelCheckpoint("pretrained_model.h5", monitor='val_accuracy', save_best_only=True, verbose=1)
    checkpoint_o = callbacks.ModelCheckpoint("own_model.h5", monitor='val_accuracy', save_best_only=True, verbose=1)
    early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)

    print("\n--- Phase 1: Training Robust Baseline (MobileNetV2) ---")
    model_p = build_robust_model(num_classes, mode="pretrained")
    model_p.fit(train_gen, validation_data=val_gen, epochs=5, callbacks=[checkpoint_p, early_stop])

    print("\n--- Phase 2: Training Advanced Model (ResNet50V2) ---")
    model_o = build_robust_model(num_classes, mode="advanced")
    model_o.fit(train_gen, validation_data=val_gen, epochs=EPOCHS, callbacks=[checkpoint_o, early_stop])
    
    print("\n[SUCCESS] Robust models trained and saved.")
