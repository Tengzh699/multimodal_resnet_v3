import os
import sys
import torch
import torch.nn as nn
import numpy as np
from collections import Counter
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

from dataset import MultimodalCervixDataset
from utils import (
    save_confusion_matrix,
    save_roc_curve,
    compute_metrics,
    log_training,
)

from models import (
    ResNet18_Baseline,
    ResNet18_CBAM,
    ResNet18_SPP,
    MultiModalResNet18_AttnSPP

)

# ==========================
# 配置区域
# ==========================
MODEL_TYPE = "cbam_spp"   # baseline | cbam | spp | cbam_spp
NUM_EPOCHS = 10
BATCH_SIZE = 8
LR = 1e-4
DATA_ROOT = "dataset"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================
# 自动创建 resultX 目录
# ==========================
def get_new_result_dir(base_dir="results"):
    os.makedirs(base_dir, exist_ok=True)
    exist = [
        d for d in os.listdir(base_dir)
        if d.startswith("result") and d[6:].isdigit()
    ]
    idx = max([int(d[6:]) for d in exist], default=0) + 1
    path = os.path.join(base_dir, f"result{idx}")
    os.makedirs(path)
    return path


# ==========================
# 评估函数
# ==========================
def evaluate(model, loader, criterion):
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    loss_sum, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for img_c, img_d, labels in loader:
            labels = labels.to(device)

            if MODEL_TYPE == "cbam_spp":
                outputs = model(img_c.to(device), img_d.to(device))
            else:
                outputs = model(img_c.to(device))

            loss = criterion(outputs, labels)
            loss_sum += loss.item()

            probs = torch.softmax(outputs, dim=1)[:, 1]
            _, preds = outputs.max(1)

            correct += preds.eq(labels).sum().item()
            total += labels.size(0)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_prob.extend(probs.cpu().numpy())

    return loss_sum / len(loader), correct / total, y_true, y_pred, y_prob


# ==========================
# 主训练函数
# ==========================
def train_model():

    result_dir = get_new_result_dir()
    print(f"[INFO] Results saved to: {result_dir}")

    # 数据增强
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(0.1, 0.1),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
    ])

    train_set = MultimodalCervixDataset(os.path.join(DATA_ROOT, "train"), transform)
    test_set = MultimodalCervixDataset(os.path.join(DATA_ROOT, "test"), transform)

    print(f"Train samples: {len(train_set)}, Test samples: {len(test_set)}")

    labels = [lab for _, _, lab in train_set.samples]
    print("Class distribution (train):", Counter(labels))

    # 类别权重
    cnt = Counter(labels)
    total = sum(cnt.values())
    class_weights = torch.tensor(
        [total / cnt[i] for i in range(len(cnt))],
        dtype=torch.float
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    sample_weights = [1.0 / cnt[l] for l in labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, sampler=sampler)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)

    # 模型选择
    if MODEL_TYPE == "baseline":
        model = ResNet18_Baseline()
    elif MODEL_TYPE == "cbam":
        model = ResNet18_CBAM()
    elif MODEL_TYPE == "spp":
        model = ResNet18_SPP()
    elif MODEL_TYPE == "cbam_spp":
        model = MultiModalResNet18_AttnSPP()
    else:
        raise ValueError("Unknown MODEL_TYPE")

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    best_metric = 0.0
    best_model_path = os.path.join(result_dir, f"{MODEL_TYPE}_best_model.pth")

    # ==========================
    # 训练循环
    # ==========================
    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0

        for img_c, img_d, labels in train_loader:
            labels = labels.to(device)

            if MODEL_TYPE == "cbam_spp":
                outputs = model(img_c.to(device), img_d.to(device))
            else:
                outputs = model(img_c.to(device))

            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_sum += loss.item()
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total

        val_loss, val_acc, y_true, _, y_prob = evaluate(model, test_loader, criterion)

        fpr, tpr, thr = roc_curve(y_true, y_prob)
        best_thr = thr[np.argmax(tpr - fpr)]
        y_pred_thr = (np.array(y_prob) >= best_thr).astype(int)

        acc, sens, spec = compute_metrics(y_true, y_pred_thr, y_prob)
        metric = sens + spec

        print(
            f"Epoch [{epoch}/{NUM_EPOCHS}] "
            f"Train Loss: {loss_sum/len(train_loader):.4f} "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Acc: {val_acc:.4f}, Sens: {sens:.4f}, Spec: {spec:.4f}"
        )

        log_training(epoch, loss_sum/len(train_loader), train_acc, val_loss, val_acc, result_dir)

        if metric > best_metric:
            best_metric = metric
            torch.save(model.state_dict(), best_model_path)

    # ==========================
    # 最终测试
    # ==========================
    model.load_state_dict(torch.load(best_model_path))

    _, _, y_true, _, y_prob = evaluate(model, test_loader, criterion)
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    best_thr = thr[np.argmax(tpr - fpr)]
    y_pred_thr = (np.array(y_prob) >= best_thr).astype(int)

    acc, sens, spec = compute_metrics(y_true, y_pred_thr, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    cm = confusion_matrix(y_true, y_pred_thr)
    TN, FP, FN, TP = cm.ravel()

    print(f"\nConfusion Matrix: TN={TN}, FP={FP}, FN={FN}, TP={TP}")
    print(
        f"Final Results -> "
        f"Accuracy: {acc:.4f}, Sensitivity: {sens:.4f}, "
        f"Specificity: {spec:.4f}, AUC: {auc:.4f}"
    )

    save_confusion_matrix(y_true, y_pred_thr, MODEL_TYPE, result_dir)
    save_roc_curve(y_true, y_prob, MODEL_TYPE, result_dir)


if __name__ == "__main__":
    train_model()
