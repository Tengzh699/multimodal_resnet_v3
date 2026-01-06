# import matplotlib.pyplot as plt
# from sklearn.metrics import confusion_matrix, roc_curve, auc
# import numpy as np
# import seaborn as sns
# import torch
#
# def compute_metrics(y_true, y_pred, y_prob):
#     cm = confusion_matrix(y_true, y_pred)
#     TN, FP, FN, TP = cm.ravel()
#     acc = (TP + TN) / (TP + TN + FP + FN)
#     sens = TP / (TP + FN + 1e-8)
#     spec = TN / (TN + FP + 1e-8)
#     return acc, sens, spec
#
# def save_confusion_matrix(y_true, y_pred):
#     cm = confusion_matrix(y_true, y_pred)
#     plt.figure(figsize=(5, 4))
#     sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
#     plt.xlabel('Predicted'); plt.ylabel('True'); plt.title('Confusion Matrix')
#     plt.tight_layout()
#     plt.savefig('results/confusion_matrix.png'); plt.close()
#
# def save_roc_curve(y_true, y_prob):
#     fpr, tpr, _ = roc_curve(y_true, y_prob)
#     roc_auc = auc(fpr, tpr)
#     plt.figure()
#     plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC (AUC = {roc_auc:.3f})')
#     plt.plot([0, 1], [0, 1], 'k--', lw=1)
#     plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
#     plt.title('Receiver Operating Characteristic')
#     plt.legend(loc="lower right")
#     plt.tight_layout()
#     plt.savefig('results/roc_curve.png'); plt.close()
#
# def log_training(epoch, train_loss, train_acc, val_loss, val_acc):
#     with open('results/train_log.txt', 'a') as f:
#         f.write(f"Epoch {epoch}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f}, Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}\n")
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc


def compute_metrics(y_true, y_pred, y_prob=None):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))

    acc = (TP + TN) / (TP + TN + FP + FN + 1e-6)
    sens = TP / (TP + FN + 1e-6)     # Recall
    spec = TN / (TN + FP + 1e-6)

    return acc, sens, spec


def save_confusion_matrix(y_true, y_pred, name="model", save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots()
    im = ax.imshow(cm, cmap="Blues")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center")

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion Matrix ({name})")
    plt.colorbar(im)

    plt.savefig(os.path.join(save_dir, f"confusion_matrix_{name}.png"), dpi=300)
    plt.close()


def save_roc_curve(y_true, y_prob, name="model", save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve ({name})")
    plt.legend(loc="lower right")

    plt.savefig(os.path.join(save_dir, f"roc_{name}.png"), dpi=300)
    plt.close()


def log_training(epoch, train_loss, train_acc, val_loss, val_acc, save_dir):
    log_path = os.path.join(save_dir, "training_log.txt")
    with open(log_path, "a") as f:
        f.write(
            f"Epoch {epoch}: "
            f"Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f}, "
            f"Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}\n"
        )
