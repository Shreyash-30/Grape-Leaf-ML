import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import applications
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_recall_fscore_support

DATASET_PATH = r"C:\Users\Kalpesh Kulkarni\Downloads\archive\grape_24k_fixed"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

print("Loading data...")
preprocess_fn = applications.mobilenet_v2.preprocess_input
datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    preprocessing_function=preprocess_fn,
    validation_split=0.2
)

val_gen = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

classes = list(val_gen.class_indices.keys())
y_true = val_gen.classes

print("Loading models...")
try:
    model_p = tf.keras.models.load_model("pretrained_model.h5")
    model_o = tf.keras.models.load_model("own_model.h5")
except Exception as e:
    print(f"Error loading models: {e}")
    exit()

print("Evaluating Pretrained Model...")
preds_p = model_p.predict(val_gen, verbose=1)
y_pred_p = np.argmax(preds_p, axis=1)

print("Evaluating Own Model...")
preds_o = model_o.predict(val_gen, verbose=1)
y_pred_o = np.argmax(preds_o, axis=1)

# Function to plot confusion matrix
def plot_cm(y_t, y_p, title, filename):
    cm = confusion_matrix(y_t, y_p)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

print("Generating plots...")
plot_cm(y_true, y_pred_p, "Confusion Matrix: Pretrained Model (MobileNetV2)", "cm_pretrained.png")
plot_cm(y_true, y_pred_o, "Confusion Matrix: Own Model (ResNet50V2)", "cm_own.png")

# Calculate metrics
acc_p = accuracy_score(y_true, y_pred_p)
prec_p, rec_p, f1_p, _ = precision_recall_fscore_support(y_true, y_pred_p, average='weighted')

acc_o = accuracy_score(y_true, y_pred_o)
prec_o, rec_o, f1_o, _ = precision_recall_fscore_support(y_true, y_pred_o, average='weighted')

# Bar chart comparison
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
pretrained_scores = [acc_p, prec_p, rec_p, f1_p]
own_scores = [acc_o, prec_o, rec_o, f1_o]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
rects1 = ax.bar(x - width/2, pretrained_scores, width, label='Pretrained (MobileNetV2)', color='salmon')
rects2 = ax.bar(x + width/2, own_scores, width, label='Own Model (ResNet50V2)', color='skyblue')

ax.set_ylabel('Scores')
ax.set_title('Model Performance Comparison')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend(loc='lower right')
ax.set_ylim([0, 1.1])

# Add text labels
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom')

autolabel(rects1)
autolabel(rects2)

plt.tight_layout()
plt.savefig('comparison_bar.png')
plt.close()

with open('classification_reports.txt', 'w') as f:
    f.write("--- Pretrained Model (MobileNetV2) ---\n")
    f.write(classification_report(y_true, y_pred_p, target_names=classes))
    f.write("\n\n--- Own Model (ResNet50V2) ---\n")
    f.write(classification_report(y_true, y_pred_o, target_names=classes))

print("Evaluation complete. Plots and reports saved.")
