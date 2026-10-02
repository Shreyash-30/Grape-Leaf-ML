import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

def evaluate_model(model, test_ds, test_df, config, exp_dir, metadata):
    y_true = test_df['final_class'].apply(lambda x: config.CLASS_MAPPING[x]).values
    paths = test_df['canonical_path'].values
    
    print("Running predictions on test set...")
    preds = model.predict(test_ds)
    y_pred = np.argmax(preds, axis=1)
    confidences = np.max(preds, axis=1)
    
    target_names = [config.REVERSE_CLASS_MAPPING[i] for i in range(config.NUM_CLASSES)]
    
    report_dict = classification_report(y_true, y_pred, target_names=target_names, output_dict=True, zero_division=0)
    report_str = classification_report(y_true, y_pred, target_names=target_names, zero_division=0)
    
    with open(os.path.join(exp_dir, "classification_report.txt"), "w") as f:
        f.write(report_str)
        
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.title("Confusion Matrix")
    plt.ylabel('True Class')
    plt.xlabel('Predicted Class')
    plt.tight_layout()
    plt.savefig(os.path.join(exp_dir, "confusion_matrix.png"), dpi=300)
    plt.close()
    
    mis_mask = y_true != y_pred
    if np.any(mis_mask):
        mis_paths = paths[mis_mask]
        mis_true = [target_names[i] for i in y_true[mis_mask]]
        mis_pred = [target_names[i] for i in y_pred[mis_mask]]
        mis_conf = confidences[mis_mask]
        
        second_preds = []
        second_confs = []
        for i in np.where(mis_mask)[0]:
            p = preds[i].copy()
            p[y_pred[i]] = -1
            second_idx = np.argmax(p)
            second_preds.append(target_names[second_idx])
            second_confs.append(p[second_idx])
            
        mis_df = pd.DataFrame({
            'image_path': mis_paths,
            'true_class': mis_true,
            'predicted_class': mis_pred,
            'confidence': mis_conf,
            'second_prediction': second_preds,
            'second_confidence': second_confs
        })
        mis_df.to_csv(os.path.join(exp_dir, "misclassified.csv"), index=False)
        
    return {
        'model': metadata['model_name'],
        'accuracy': report_dict['accuracy'],
        'macro_precision': report_dict['macro avg']['precision'],
        'macro_recall': report_dict['macro avg']['recall'],
        'macro_f1': report_dict['macro avg']['f1-score'],
        'weighted_precision': report_dict['weighted avg']['precision'],
        'weighted_recall': report_dict['weighted avg']['recall'],
        'weighted_f1': report_dict['weighted avg']['f1-score'],
        'total_parameters': metadata['total_parameters'],
        'trainable_parameters': metadata['trainable_parameters'],
        'non_trainable_parameters': metadata['non_trainable_parameters']
    }
