import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

def evaluate_model(model, test_ds, test_df, config, exp_dir, eval_type="source"):
    y_true = test_df['final_class'].apply(lambda x: config.CLASS_MAPPING[x]).values
    paths = test_df['canonical_path'].values

    print(f"Running predictions on {eval_type} test set...")
    preds = model.predict(test_ds)
    y_pred = np.argmax(preds, axis=1)
    confidences = np.max(preds, axis=1)

    target_names = [config.REVERSE_CLASS_MAPPING[i] for i in range(config.NUM_CLASSES)]

    labels = list(range(config.NUM_CLASSES))
    report_dict = classification_report(y_true, y_pred, labels=labels, target_names=target_names, output_dict=True, zero_division=0)
    report_str = classification_report(y_true, y_pred, labels=labels, target_names=target_names, zero_division=0)

    with open(os.path.join(exp_dir, f"{eval_type}_classification_report.txt"), "w") as f:
        f.write(report_str)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.title("Confusion Matrix")
    plt.ylabel('True Class')
    plt.xlabel('Predicted Class')
    plt.tight_layout()
    plt.savefig(os.path.join(exp_dir, f"{eval_type}_confusion_matrix.png"), dpi=300)
    plt.close()

    predictions = pd.DataFrame({
        'image_path': paths,
        'true_class': [target_names[index] for index in y_true],
        'predicted_class': [target_names[index] for index in y_pred],
        'confidence': confidences,
    })
    for index, name in enumerate(target_names):
        predictions[f'probability_{name}'] = preds[:, index]
    predictions.to_csv(os.path.join(exp_dir, f"{eval_type}_predictions.csv"), index=False)
    predictions[y_true != y_pred].to_csv(os.path.join(exp_dir, f"{eval_type}_misclassified.csv"), index=False)

    return {
        'accuracy': report_dict['accuracy'],
        'macro_precision': report_dict['macro avg']['precision'],
        'macro_recall': report_dict['macro avg']['recall'],
        'macro_f1': report_dict['macro avg']['f1-score'],
        'weighted_precision': report_dict['weighted avg']['precision'],
        'weighted_recall': report_dict['weighted avg']['recall'],
        'weighted_f1': report_dict['weighted avg']['f1-score'],
    }
