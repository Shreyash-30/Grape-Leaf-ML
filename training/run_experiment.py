import os
import json
import traceback
import pandas as pd
import tensorflow as tf
from config import Config
from utils.seed import set_seed
from data.dataset import load_manifests, calculate_class_weights, build_tf_dataset
from models.factory import build_model
from engine.trainer import train_model
from evaluation.evaluator import evaluate_model
import matplotlib.pyplot as plt

def plot_curves(history_dfs, out_path):
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    for i, df in enumerate(history_dfs):
        plt.plot(df['loss'], label=f'Train Loss S{i+1}')
        plt.plot(df['val_loss'], label=f'Val Loss S{i+1}')
    plt.title('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    for i, df in enumerate(history_dfs):
        plt.plot(df['accuracy'], label=f'Train Acc S{i+1}')
        plt.plot(df['val_accuracy'], label=f'Val Acc S{i+1}')
    plt.title('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

def main():
    try:
        set_seed(Config.SEED)
        os.makedirs(Config.EXPERIMENTS_DIR, exist_ok=True)
        
        print("=== SMOKE TEST & DATASET VALIDATION ===")
        train_df, val_df, test_df = load_manifests(Config)
        print("Validation passed. Total images:", len(train_df) + len(val_df) + len(test_df))
        
        class_weights = calculate_class_weights(train_df, Config)
        print("Class weights:", class_weights)
        
        results = []
        
        # === EXPERIMENT 1: MobileNetV2 ===
        print("\n=== EXPERIMENT 1: MobileNetV2 Baseline ===")
        exp_dir = os.path.join(Config.EXPERIMENTS_DIR, "mobilenetv2_baseline")
        os.makedirs(exp_dir, exist_ok=True)
        
        model, prep_fn, metadata, base_model = build_model(Config, "mobilenetv2")
        with open(os.path.join(exp_dir, "config.json"), "w") as f:
            json.dump(metadata, f, indent=4)
            
        train_ds = build_tf_dataset(train_df, Config, prep_fn, is_training=True)
        val_ds = build_tf_dataset(val_df, Config, prep_fn, is_training=False)
        test_ds = build_tf_dataset(test_df, Config, prep_fn, is_training=False)
        
        print(f"Model: {metadata['model_name']} | Params: {metadata['total_parameters']}")
        
        print("Training Stage 1...")
        train_model(model, train_ds, val_ds, Config, class_weights, exp_dir, learning_rate=1e-3, epochs=Config.MAX_EPOCHS, stage="stage1")
        
        model.load_weights(os.path.join(exp_dir, "best_model_stage1.keras"))
        
        print("Evaluating...")
        res = evaluate_model(model, test_ds, test_df, Config, exp_dir, metadata)
        results.append(res)
        
        hist_df = pd.read_csv(os.path.join(exp_dir, "history_stage1.csv"))
        plot_curves([hist_df], os.path.join(exp_dir, "training_curves.png"))
        
        with open(os.path.join(exp_dir, "metrics.json"), "w") as f:
            json.dump(res, f, indent=4)
            
        # === EXPERIMENT 2: ResNet50V2 ===
        print("\n=== EXPERIMENT 2: ResNet50V2 Baseline ===")
        exp_dir = os.path.join(Config.EXPERIMENTS_DIR, "resnet50v2_baseline")
        os.makedirs(exp_dir, exist_ok=True)
        
        model, prep_fn, metadata, base_model = build_model(Config, "resnet50v2")
        with open(os.path.join(exp_dir, "config.json"), "w") as f:
            json.dump(metadata, f, indent=4)
            
        train_ds = build_tf_dataset(train_df, Config, prep_fn, is_training=True)
        val_ds = build_tf_dataset(val_df, Config, prep_fn, is_training=False)
        test_ds = build_tf_dataset(test_df, Config, prep_fn, is_training=False)
        
        print("Training Stage 1 (Frozen Backbone)...")
        hist1 = train_model(model, train_ds, val_ds, Config, class_weights, exp_dir, learning_rate=1e-3, epochs=Config.MAX_EPOCHS, stage="stage1")
        
        print("Training Stage 2 (Fine-tuning last 20 layers)...")
        model.load_weights(os.path.join(exp_dir, "best_model_stage1.keras"))
        
        base_model.trainable = True
        for layer in base_model.layers[:-Config.FINE_TUNE_LAYERS]:
            layer.trainable = False
            
        hist2 = train_model(model, train_ds, val_ds, Config, class_weights, exp_dir, learning_rate=1e-5, epochs=len(hist1.history['loss']) + Config.MAX_EPOCHS, initial_epoch=len(hist1.history['loss']), stage="stage2")
        
        best_stage = "stage2" if os.path.exists(os.path.join(exp_dir, "best_model_stage2.keras")) else "stage1"
        model.load_weights(os.path.join(exp_dir, f"best_model_{best_stage}.keras"))
        
        metadata['trainable_parameters'] = int(sum([tf.keras.backend.count_params(w) for w in model.trainable_weights]))
        metadata['non_trainable_parameters'] = int(sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights]))
        
        print("Evaluating...")
        res = evaluate_model(model, test_ds, test_df, Config, exp_dir, metadata)
        results.append(res)
        
        h1 = pd.read_csv(os.path.join(exp_dir, "history_stage1.csv"))
        h2 = pd.read_csv(os.path.join(exp_dir, "history_stage2.csv"))
        plot_curves([h1, h2], os.path.join(exp_dir, "training_curves.png"))
        
        with open(os.path.join(exp_dir, "metrics.json"), "w") as f:
            json.dump(res, f, indent=4)
            
        # === COMPARISON ===
        comp_df = pd.DataFrame(results)
        comp_df.to_csv(os.path.join(Config.EXPERIMENTS_DIR, "baseline_comparison.csv"), index=False)
        with open(os.path.join(Config.EXPERIMENTS_DIR, "baseline_comparison.txt"), "w") as f:
            f.write("=== BASELINE COMPARISON ===\n")
            f.write(comp_df.to_string())
            
        print("\nBASELINE TRAINING COMPLETE")
    except Exception as e:
        print("\nBASELINE TRAINING INCOMPLETE")
        print(f"Error: {str(e)}")
        traceback.print_exc()

if __name__ == '__main__':
    main()
