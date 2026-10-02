import os
import tensorflow as tf
import pandas as pd

def train_model(model, train_ds, val_ds, config, class_weights, exp_dir, learning_rate=1e-3, epochs=15, initial_epoch=0, stage="stage1"):
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    ckpt_path = os.path.join(exp_dir, f"best_model_{stage}.keras")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(ckpt_path, monitor='val_loss', save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=config.ES_PATIENCE, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', patience=config.LR_PATIENCE, factor=0.5, verbose=1)
    ]
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        initial_epoch=initial_epoch,
        class_weight=class_weights,
        callbacks=callbacks
    )
    
    hist_df = pd.DataFrame(history.history)
    hist_df.to_csv(os.path.join(exp_dir, f"history_{stage}.csv"), index=False)
    
    return history
