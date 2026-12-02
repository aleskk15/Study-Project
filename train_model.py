import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, roc_auc_score, roc_curve
)

# 1. Configuración general
DATA_DIR = "data"          # Debe contener subcarpetas 'good' y 'bad'
CKPT_PATH = "checkpoints/cider_cnn_ckpt.pth"
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 15
LR = 1e-3

os.makedirs("checkpoints", exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Data Preparation (transforms, augmentation en train, normalización)
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

full_dataset_train = datasets.ImageFolder(DATA_DIR, transform=train_transform)
full_dataset_val = datasets.ImageFolder(DATA_DIR, transform=val_transform)
print("Clases detectadas:", full_dataset_train.class_to_idx)
print("Total de imágenes:", len(full_dataset_train))

# Split 80% train / 20% validation con semilla fija
generator = torch.Generator().manual_seed(42)
train_size = int(0.8 * len(full_dataset_train))
val_size = len(full_dataset_train) - train_size
train_indices, val_indices = random_split(
    range(len(full_dataset_train)), [train_size, val_size], generator=generator
)

train_ds = torch.utils.data.Subset(full_dataset_train, train_indices.indices)
val_ds = torch.utils.data.Subset(full_dataset_val, val_indices.indices)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# 3. Model Configuration (CNN Featurizer + Classifier)
class AppleClassifierCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.featurizer = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 64x64

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32x32

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(128 * 16 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)  # Logit binario (0 = bad, 1 = good según orden alfabético)
        )

    def forward(self, x):
        x = self.featurizer(x)
        return self.classifier(x).squeeze(1)

model = AppleClassifierCNN().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# 4. Model Training + Checkpointing
train_losses, val_losses = [], []
best_val_loss = float("inf")

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_train_loss = 0.0
    for imgs, labels in train_loader:
        imgs = imgs.to(device)
        # Ajusta según class_to_idx: si 'good' es índice 1 y 'bad' es 0, labels ya sirven
        targets = labels.float().to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_train_loss += loss.item() * imgs.size(0)

    epoch_train_loss = running_train_loss / len(train_ds)
    train_losses.append(epoch_train_loss)

    model.eval()
    running_val_loss = 0.0
    all_probs, all_targets = [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            targets = labels.float().to(device)
            outputs = model(imgs)
            loss = criterion(outputs, targets)
            running_val_loss += loss.item() * imgs.size(0)

            probs = torch.sigmoid(outputs)
            all_probs.extend(probs.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    epoch_val_loss = running_val_loss / len(val_ds)
    val_losses.append(epoch_val_loss)
    scheduler.step()

    print(f"Epoch [{epoch}/{EPOCHS}] - Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f}")

    if epoch_val_loss < best_val_loss:
        best_val_loss = epoch_val_loss
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_losses": train_losses,
            "val_losses": val_losses,
            "class_to_idx": full_dataset_train.class_to_idx,
        }, CKPT_PATH)

# 5. Model Evaluation (umbral 0.5, matriz de confusión, métricas, ROC)
preds_bin = [1 if p >= 0.5 else 0 for p in all_probs]
cm = confusion_matrix(all_targets, preds_bin)
print("\nMatriz de confusión:\n", cm)
print("Accuracy :", accuracy_score(all_targets, preds_bin))
print("Precision:", precision_score(all_targets, preds_bin, zero_division=0))
print("Recall   :", recall_score(all_targets, preds_bin, zero_division=0))
print("ROC-AUC  :", roc_auc_score(all_targets, all_probs))

# Gráfica Train vs Val Loss
plt.figure(figsize=(7, 4))
plt.plot(range(1, EPOCHS + 1), train_losses, label="Train Loss")
plt.plot(range(1, EPOCHS + 1), val_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.tight_layout()
plt.savefig("checkpoints/loss_curve.png")
plt.close()

# Gráfica curva ROC
fpr, tpr, _ = roc_curve(all_targets, all_probs)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc_score(all_targets, all_probs):.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig("checkpoints/roc_curve.png")
plt.close()