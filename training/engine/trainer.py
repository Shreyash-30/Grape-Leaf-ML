from pathlib import Path

import pandas as pd
import tensorflow as tf


def train_model(model, train_ds, val_ds, config, class_weights, exp_dir, learning_rate):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
        run_eagerly="swin" in model.name.lower(),
    )
    checkpoint = Path(exp_dir) / "best.weights.h5"
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=config.MAX_EPOCHS, class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                str(checkpoint), monitor="val_loss", save_best_only=True, save_weights_only=True
            ),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=config.ES_PATIENCE),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=config.LR_PATIENCE, factor=0.5),
        ],
    )
    pd.DataFrame(history.history).to_csv(Path(exp_dir) / "history.csv", index=False)
    model.load_weights(str(checkpoint))
