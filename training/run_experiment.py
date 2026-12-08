import argparse
import os
from datetime import datetime, timezone
from pathlib import Path

from config import Config
from configs.experiment_config import ExperimentConfig
from data.dataset import calculate_class_weights, scan_images, split_source_images


CNN_MODELS = ("resnet50v2", "mobilenetv2", "efficientnetb2")
MODELS = (*CNN_MODELS, "swintiny", "efficientnet_swin")
FUSIONS = ("cross_attention", "pooled", "multiscale_pool", "fine_only", "coarse_only")


def get_experiments(model, hybrid_fusion=None, cnn_unfreeze=0):
    models = MODELS if model == "all" else (model,)
    experiments = []
    for name in models:
        if name == "efficientnet_swin":
            fusions = (hybrid_fusion,) if hybrid_fusion else FUSIONS[:3] if model == "all" else FUSIONS[:1]
            experiments.extend(
                ExperimentConfig(f"{name}_{fusion}", name, hybrid_fusion=fusion) for fusion in fusions
            )
        else:
            experiments.append(ExperimentConfig(
                name, name, trainable_backbone_layers=cnn_unfreeze if name in CNN_MODELS else 0
            ))
    return experiments


def main():
    parser = argparse.ArgumentParser(description="Train and compare grape leaf classifiers.")
    parser.add_argument("--model", choices=(*MODELS, "all"), default="all")
    parser.add_argument("--hybrid-fusion", choices=FUSIONS)
    parser.add_argument("--cnn-unfreeze", type=int, choices=(0, 20), default=0)
    parser.add_argument("--farm-data", type=Path, help="External test folder with one subfolder per class")
    parser.add_argument("--epochs", type=int, default=Config.MAX_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=Config.BATCH_SIZE,
                        help=f"Images per batch for all models (default: {Config.BATCH_SIZE})")
    parser.add_argument("--seed", type=int, default=Config.SEED)
    parser.add_argument("--audit-only", action="store_true", help="Check image files and splits without TensorFlow")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    config = Config()
    config.SEED = args.seed
    config.MAX_EPOCHS = args.epochs
    config.BATCH_SIZE = args.batch_size
    source = scan_images(config.DATASET_ROOT, config.CLASS_MAPPING, require_source_id=True)
    train_df, val_df, test_df = split_source_images(source, config.SEED)
    splits = {"train": train_df, "validation": val_df, "source_test": test_df}
    farm_df = None
    if args.farm_data:
        farm_df = scan_images(args.farm_data, config.CLASS_MAPPING)
        overlap = farm_df["sha256"].isin(source["sha256"]) | farm_df["source_id"].isin(source["source_id"])
        if overlap.any():
            parser.error(f"{overlap.sum()} farm images share a file hash or source ID with the source dataset")
        if (farm_df.groupby("sha256")["final_class"].nunique() > 1).any():
            parser.error("Identical farm images occur under multiple labels")
        farm_df = farm_df.drop_duplicates("sha256")
        splits["farm_test"] = farm_df

    print(f"Source inventory: {len(source)} images")
    for name, frame in splits.items():
        print(f"{name}: {len(frame)} images, {frame['final_class'].value_counts().to_dict()}")
        if "group_id" in frame:
            print(f"  Source groups: {frame['group_id'].nunique()}")
    if args.audit_only:
        return

    # TensorFlow Swin uses the same legacy Keras runtime as the surrounding model.
    os.environ["TF_USE_LEGACY_KERAS"] = "1"
    import pandas as pd
    import tensorflow as tf
    from experiment import run_experiment
    from utils.seed import set_seed

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    config.EXPERIMENTS_DIR = config.EXPERIMENTS_DIR / run_id
    config.EXPERIMENTS_DIR.mkdir(parents=True)
    for name, frame in splits.items():
        frame.to_csv(config.EXPERIMENTS_DIR / f"{name}.csv", index=False)

    class_weights = calculate_class_weights(train_df, config)
    results = []
    for experiment in get_experiments(args.model, args.hybrid_fusion, args.cnn_unfreeze):
        tf.keras.backend.clear_session()
        set_seed(config.SEED)
        metrics = run_experiment(config, experiment, train_df, val_df, test_df, farm_df, class_weights)
        results.append({**metrics, "seed": config.SEED, "max_epochs": config.MAX_EPOCHS,
                        "batch_size": config.BATCH_SIZE})
        pd.DataFrame(results).to_csv(config.EXPERIMENTS_DIR / "comparison.csv", index=False)
    print(f"Results: {config.EXPERIMENTS_DIR}")


if __name__ == "__main__":
    main()
