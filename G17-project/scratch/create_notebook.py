import json

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Grape Leaf Disease Detection: Model Comparison\n",
    "\n",
    "This notebook allows you to view and run the code for both the **Pretrained Model (MobileNetV2)** and the **Own Model (ResNet50V2)**.\n",
    "\n",
    "### Differences Explained:\n",
    "- **Pretrained Model (Baseline)**: Uses `MobileNetV2`. The entire base model is frozen (`base.trainable = False`), meaning we only train the final classification layers. It's fast but less accurate.\n",
    "- **Own Model (Advanced)**: Uses `ResNet50V2`. We employ **Fine-Tuning** by unfreezing the last 20 layers of the base model (`base.trainable = True`, but freeze `[:-20]`). This allows the model to learn complex, agriculture-specific features, drastically increasing accuracy."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import os\n",
    "import tensorflow as tf\n",
    "from tensorflow.keras import layers, models, applications, callbacks\n",
    "\n",
    "# Configuration\n",
    "DATASET_PATH = r\"C:\\Users\\Kalpesh Kulkarni\\Downloads\\archive\\grape_24k_fixed\" # Update this path if needed\n",
    "IMG_SIZE = (224, 224)\n",
    "BATCH_SIZE = 32\n",
    "EPOCHS = 15"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Data Loading & Preprocessing\n",
    "We use `ImageDataGenerator` to load images, scale their pixels to [-1, 1], and apply data augmentation (rotation, flipping) to prevent overfitting."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "def get_data_generators():\n",
    "    # Preprocessing function for MobileNetV2/ResNetV2\n",
    "    # This scales pixels to [-1, 1] which is required for these models\n",
    "    preprocess_fn = applications.mobilenet_v2.preprocess_input\n",
    "\n",
    "    datagen = tf.keras.preprocessing.image.ImageDataGenerator(\n",
    "        preprocessing_function=preprocess_fn,\n",
    "        validation_split=0.2,\n",
    "        rotation_range=20,\n",
    "        width_shift_range=0.1,\n",
    "        height_shift_range=0.1,\n",
    "        horizontal_flip=True,\n",
    "        fill_mode='nearest'\n",
    "    )\n",
    "\n",
    "    train_gen = datagen.flow_from_directory(\n",
    "        DATASET_PATH,\n",
    "        target_size=IMG_SIZE,\n",
    "        batch_size=BATCH_SIZE,\n",
    "        class_mode='categorical',\n",
    "        subset='training',\n",
    "        shuffle=True\n",
    "    )\n",
    "\n",
    "    val_gen = datagen.flow_from_directory(\n",
    "        DATASET_PATH,\n",
    "        target_size=IMG_SIZE,\n",
    "        batch_size=BATCH_SIZE,\n",
    "        class_mode='categorical',\n",
    "        subset='validation',\n",
    "        shuffle=False\n",
    "    )\n",
    "    \n",
    "    return train_gen, val_gen\n",
    "\n",
    "# Uncomment the line below to load the data\n",
    "# train_gen, val_gen = get_data_generators()\n",
    "# num_classes = len(train_gen.class_indices)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Model Architecture\n",
    "Here you can see exactly how both models are built. We pass `mode=\"pretrained\"` or `mode=\"advanced\"` to switch between them."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "def build_robust_model(num_classes, mode=\"advanced\"):\n",
    "    if mode == \"pretrained\":\n",
    "        # Baseline: MobileNetV2\n",
    "        base = applications.MobileNetV2(input_shape=(*IMG_SIZE, 3), include_top=False, weights='imagenet')\n",
    "        # DIFFERENCE 1: Completely frozen base model\n",
    "        base.trainable = False\n",
    "    else:\n",
    "        # Advanced (Own Model): ResNet50V2 \n",
    "        base = applications.ResNet50V2(input_shape=(*IMG_SIZE, 3), include_top=False, weights='imagenet')\n",
    "        # DIFFERENCE 2: Base model is trainable, but we freeze all except the last 20 layers\n",
    "        base.trainable = True\n",
    "        for layer in base.layers[:-20]:\n",
    "            layer.trainable = False\n",
    "\n",
    "    # Custom Classification Head (added on top of both models)\n",
    "    model = models.Sequential([\n",
    "        base,\n",
    "        layers.GlobalAveragePooling2D(),\n",
    "        layers.BatchNormalization(),\n",
    "        layers.Dense(256, activation='relu'),\n",
    "        layers.Dropout(0.5),\n",
    "        layers.Dense(num_classes, activation='softmax')\n",
    "    ])\n",
    "    \n",
    "    # DIFFERENCE 3: Smaller learning rate for the advanced model so we don't destroy pre-trained weights\n",
    "    lr = 1e-4 if mode == \"advanced\" else 1e-3\n",
    "    model.compile(\n",
    "        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),\n",
    "        loss='categorical_crossentropy',\n",
    "        metrics=['accuracy']\n",
    "    )\n",
    "    return model"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Training the Models\n",
    "You can run the cell below to actually train both models back-to-back."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# To train, ensure your DATASET_PATH is correct and uncomment the code below:\n",
    "\"\"\"\n",
    "checkpoint_p = callbacks.ModelCheckpoint(\"notebook_pretrained_model.h5\", monitor='val_accuracy', save_best_only=True, verbose=1)\n",
    "checkpoint_o = callbacks.ModelCheckpoint(\"notebook_own_model.h5\", monitor='val_accuracy', save_best_only=True, verbose=1)\n",
    "early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)\n",
    "\n",
    "print(\"\\n--- Phase 1: Training Robust Baseline (MobileNetV2) ---\")\n",
    "model_p = build_robust_model(num_classes, mode=\"pretrained\")\n",
    "model_p.fit(train_gen, validation_data=val_gen, epochs=5, callbacks=[checkpoint_p, early_stop])\n",
    "\n",
    "print(\"\\n--- Phase 2: Training Advanced Model (ResNet50V2) ---\")\n",
    "model_o = build_robust_model(num_classes, mode=\"advanced\")\n",
    "model_o.fit(train_gen, validation_data=val_gen, epochs=EPOCHS, callbacks=[checkpoint_o, early_stop])\n",
    "\"\"\"\n",
    "print(\"Ready to train!\")"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

with open("Grape_Disease_Model_Training.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)
