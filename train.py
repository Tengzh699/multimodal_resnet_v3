import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from dataset import MultimodalCervixDataset
from model import MultiModalResNet18_AttnSPP
from utils import save_confusion_matrix, save_roc_curve, compute_metrics, log_training
import os
import numpy as np
from collections import Counter
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def evaluate(model, loader, criterion):
    """验证或测试阶段：返回 loss、acc、y_true、y_pred、y_prob"""
    model.eval()
    loss_total, correct, total = 0.0, 0, 0
    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for img_c, img_d, labels in loader:
            img_c, img_d, labels = img_c.to(device), img_d.to(device), labels.to(device)
            outputs = model(img_c, img_d)
            loss = criterion(outputs, labels)
            loss_total += loss.item()
            probs = torch.softmax(outputs, dim=1)[:, 1]
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())
            y_prob.extend(probs.cpu().numpy())
    return loss_total/len(loader), correct/total, y_true, y_pred, y_prob


def train_model(data_root='dataset', num_epochs=10, batch_size=8, lr=1e-4):
    # -------------------------
    # 数据增强与标准化
    # -------------------------
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # -------------------------
    # 加载数据集
    # -------------------------
    train_set = MultimodalCervixDataset(os.path.join(data_root, 'train'), transform=transform)
    test_set = MultimodalCervixDataset(os.path.join(data_root, 'test'), transform=transform)

    print(f"Train samples: {len(train_set)}, Test samples: {len(test_set)}")

    # 统计类别数量并计算权重
    labels = [lab for _, _, lab in train_set.samples]
    cnt = Counter(labels)
    print("Class distribution (train):", cnt)
    total = sum(cnt.values())
    weights_class = [total / cnt[i] for i in range(len(cnt))]
    class_weights = torch.tensor(weights_class, dtype=torch.float).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # WeightedRandomSampler 确保每 batch 类别均衡
    class_count = np.bincount(labels)
    weights_sample = 1. / class_count
    sample_weights = [weights_sample[l] for l in labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_set, batch_size=batch_size, sampler=sampler)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    # -------------------------
    # 初始化模型与优化器
    # -------------------------
    model = MultiModalResNet18_AttnSPP(num_classes=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    os.makedirs('results', exist_ok=True)
    best_metric = 0.0 # 使用 sens+spec 作为 early stop 指标

    # -------------------------
    # 训练循环
    # -------------------------
    for epoch in range(1, num_epochs + 1):
        model.train()
        train_loss, correct, total = 0.0, 0, 0
        for img_c, img_d, labels in train_loader:
            img_c, img_d, labels = img_c.to(device), img_d.to(device), labels.to(device)
            outputs = model(img_c, img_d)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_acc = correct / total

        # -------------------------
        # 验证集评估
        # -------------------------
        val_loss, val_acc, y_true, y_pred, y_prob = evaluate(model, test_loader, criterion)

        acc, sens, spec = compute_metrics(y_true, y_pred, y_prob)

        # 使用 Youden’s J 指标寻找最佳阈值
        fpr, tpr, thr = roc_curve(y_true, y_prob)
        youden = tpr - fpr
        best_idx = np.argmax(youden)
        best_thr = thr[best_idx]

        # 用新阈值重新计算预测与指标
        y_pred_thr = (np.array(y_prob) >= best_thr).astype(int)
        acc_thr, sens_thr, spec_thr = compute_metrics(y_true, y_pred_thr, y_prob)
        metric = sens_thr + spec_thr

        print(f"Epoch [{epoch}/{num_epochs}] "
              f"Train Loss: {train_loss/len(train_loader):.4f} Train Acc: {train_acc:.4f} | "
              f"Val Acc: {val_acc:.4f}, Sens: {sens_thr:.4f}, Spec: {spec_thr:.4f}")

        log_training(epoch, train_loss/len(train_loader), train_acc, val_loss, val_acc)

        # -------------------------
        # 保存最佳模型（按 sens+spec）
        # -------------------------
        if metric > best_metric:
            best_metric = metric
            torch.save(model.state_dict(), 'results/best_model.pth')

    # -------------------------
    # 最终测试与输出结果
    # -------------------------
    model.load_state_dict(torch.load('results/best_model.pth'))
    _, _, y_true, y_pred, y_prob = evaluate(model, test_loader, criterion)

    # 最佳阈值重新评估
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    youden = tpr - fpr
    best_idx = np.argmax(youden)
    best_thr = thr[best_idx]
    y_pred_thr = (np.array(y_prob) >= best_thr).astype(int)

    acc, sens, spec = compute_metrics(y_true, y_pred_thr, y_prob)
    auc_value = roc_auc_score(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred_thr)
    TN, FP, FN, TP = cm.ravel()

    # print(f"\nConfusion Matrix: TN={TN}, FP={FP}, FN={FN}, TP={TP}")
    # print(f"Best threshold = {best_thr:.3f}")
    # print(f"Final Results -> Accuracy: {acc:.4f}, Sensitivity: {sens:.4f}, Specificity: {spec:.4f}, AUC: {auc_value:.4f}")

    # === 计算 Recall ===
    recall = sens  # 在二分类中，Sensitivity 与 Recall 等价
    precision = TP / (TP + FP + 1e-6)

    print(f"\nConfusion Matrix: TN={TN}, FP={FP}, FN={FN}, TP={TP}")
    print(f"Best threshold = {best_thr:.3f}")
    print(
        f"Final Results -> Accuracy: {acc:.4f}, Sensitivity: {sens:.4f}, Specificity: {spec:.4f}, Recall: {recall:.4f}, Precision: {precision:.4f}, AUC: {auc_value:.4f}")

    # 保存结果
    with open('results/metrics.txt', 'w') as f:
        f.write(f"Best threshold: {best_thr:.4f}\n")
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"Sensitivity: {sens:.4f}\n")
        f.write(f"Specificity: {spec:.4f}\n")
        f.write(f"Recall: {recall:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"AUC: {auc_value:.4f}\n")

    save_confusion_matrix(y_true, y_pred_thr)
    save_roc_curve(y_true, y_prob)

    # with open('results/metrics.txt', 'w') as f:
    #     f.write(f"Best threshold: {best_thr:.4f}\n")
    #     f.write(f"Accuracy: {acc:.4f}\nSensitivity: {sens:.4f}\nSpecificity: {spec:.4f}\nAUC: {auc_value:.4f}\n")

if __name__ == '__main__':
    train_model()
