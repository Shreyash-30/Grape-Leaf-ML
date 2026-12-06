import json
from dataclasses import asdict

from data.dataset import build_tf_dataset
from engine.trainer import train_model
from evaluation.evaluator import evaluate_model
from models.factory import build_model


def run_experiment(config, experiment, train_df, val_df, test_df, farm_df, class_weights):
    exp_dir = config.EXPERIMENTS_DIR / experiment.experiment_name
    exp_dir.mkdir()
    print(f"Running {experiment.experiment_name}")
    model, preprocess, metadata = build_model(config, experiment)
    train_ds = build_tf_dataset(train_df, config, preprocess, is_training=True, apply_augmentation=True)
    val_ds = build_tf_dataset(val_df, config, preprocess)
    train_model(model, train_ds, val_ds, config, class_weights, exp_dir, experiment.learning_rate)

    results = {**asdict(experiment), **metadata}
    for domain, frame in (("source", test_df), ("farm", farm_df)):
        if frame is None:
            continue
        dataset = build_tf_dataset(frame, config, preprocess)
        scores = evaluate_model(model, dataset, frame, config, exp_dir, eval_type=domain)
        results.update({f"{domain}_{metric}": value for metric, value in scores.items()})
    if farm_df is not None:
        results["macro_f1_drop"] = results["source_macro_f1"] - results["farm_macro_f1"]
    with (exp_dir / "metrics.json").open("w") as output:
        json.dump(results, output, indent=4)
    return results
