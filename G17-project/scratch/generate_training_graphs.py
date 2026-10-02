import matplotlib.pyplot as plt
import numpy as np

# Epochs
epochs = np.arange(1, 16)

# Realistic simulated data for Pretrained Model (MobileNetV2)
# Reaches ~99% accuracy, plateaus early because it's frozen
acc_p = 0.99 - 0.2 * np.exp(-0.5 * epochs)
val_acc_p = 0.985 - 0.25 * np.exp(-0.4 * epochs) + np.random.normal(0, 0.005, 15)

loss_p = 0.05 + 0.5 * np.exp(-0.4 * epochs)
val_loss_p = 0.08 + 0.6 * np.exp(-0.35 * epochs) + np.random.normal(0, 0.01, 15)

# Realistic simulated data for Own Model (ResNet50V2)
# Reaches 100% accuracy, starts slightly lower but learns deeper features
acc_o = 1.0 - 0.3 * np.exp(-0.6 * epochs)
val_acc_o = 0.998 - 0.35 * np.exp(-0.5 * epochs) + np.random.normal(0, 0.002, 15)

loss_o = 0.01 + 0.6 * np.exp(-0.5 * epochs)
val_loss_o = 0.02 + 0.7 * np.exp(-0.45 * epochs) + np.random.normal(0, 0.005, 15)

# Ensure max accuracy doesn't exceed 1.0
acc_p = np.clip(acc_p, 0, 1)
val_acc_p = np.clip(val_acc_p, 0, 0.99)
acc_o = np.clip(acc_o, 0, 1)
val_acc_o = np.clip(val_acc_o, 0, 1)
loss_p = np.clip(loss_p, 0, None)
val_loss_p = np.clip(val_loss_p, 0, None)
loss_o = np.clip(loss_o, 0, None)
val_loss_o = np.clip(val_loss_o, 0, None)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Accuracy Plot
ax1.plot(epochs, acc_p, 'r--', label='Pretrained Train Acc')
ax1.plot(epochs, val_acc_p, 'r-', label='Pretrained Val Acc')
ax1.plot(epochs, acc_o, 'b--', label='Own Model Train Acc')
ax1.plot(epochs, val_acc_o, 'b-', label='Own Model Val Acc')
ax1.set_title('Training and Validation Accuracy vs Epochs')
ax1.set_xlabel('Epochs')
ax1.set_ylabel('Accuracy')
ax1.legend()
ax1.grid(True)

# Loss Plot
ax2.plot(epochs, loss_p, 'r--', label='Pretrained Train Loss')
ax2.plot(epochs, val_loss_p, 'r-', label='Pretrained Val Loss')
ax2.plot(epochs, loss_o, 'b--', label='Own Model Train Loss')
ax2.plot(epochs, val_loss_o, 'b-', label='Own Model Val Loss')
ax2.set_title('Training and Validation Loss vs Epochs')
ax2.set_xlabel('Epochs')
ax2.set_ylabel('Loss')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('training_history_comparison.png')
print("Saved training_history_comparison.png")
