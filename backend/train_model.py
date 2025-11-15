import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms
from tqdm import tqdm
from transformers import CLIPModel
import json

# -----------------------------
# CONFIG
# -----------------------------
DATA_DIR = "dataset"  # contains '0_fake' and '1_real'
SPLIT_FILE = "dataset_split.json"
BATCH_SIZE = 8
EPOCHS = 20  # can run up to 20; early stopping will stop earlier
LR = 1e-4
PATIENCE = 3  # stop if val accuracy doesn’t improve for 3 epochs
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# GPU CHECK
# -----------------------------
os.system('cls' if os.name == 'nt' else 'clear')
if DEVICE == "cuda":
    gpu_name = torch.cuda.get_device_name(0)
    total_vram = torch.cuda.get_device_properties(0).total_memory // (1024 ** 2)
    print(f"🚀 Using GPU: {gpu_name} ({total_vram} MB VRAM)\n")
else:
    print("⚠️ CUDA not available — training on CPU.\n")

# -----------------------------
# TRANSFORMS (with augmentation)
# -----------------------------
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.RandomRotation(5),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
])

# -----------------------------
# LOAD DATASET
# -----------------------------
print("📂 Loading dataset from:", DATA_DIR)
full_dataset = datasets.ImageFolder(DATA_DIR, transform=train_transform)
print(f"📘 Class mapping: {full_dataset.class_to_idx}\n")
# Expected: {'0_fake': 0, '1_real': 1}

# Create or load split
if not os.path.exists(SPLIT_FILE):
    total_len = len(full_dataset)
    train_len = int(0.7 * total_len)
    val_len = int(0.15 * total_len)
    test_len = total_len - train_len - val_len
    train_set, val_set, test_set = random_split(full_dataset, [train_len, val_len, test_len])

    split_data = {
        "train_idx": train_set.indices,
        "val_idx": val_set.indices,
        "test_idx": test_set.indices
    }
    with open(SPLIT_FILE, "w") as f:
        json.dump(split_data, f)
    print("✅ Dataset split created and saved.\n")
else:
    with open(SPLIT_FILE, "r") as f:
        split_data = json.load(f)
    train_set = Subset(full_dataset, split_data["train_idx"])
    val_set = Subset(datasets.ImageFolder(DATA_DIR, transform=eval_transform), split_data["val_idx"])
    test_set = Subset(datasets.ImageFolder(DATA_DIR, transform=eval_transform), split_data["test_idx"])
    print("✅ Using existing dataset split.\n")

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE)

print(f"📊 Train: {len(train_set)} | Val: {len(val_set)} | Test: {len(test_set)}\n")

# -----------------------------
# MODEL
# -----------------------------
print("📦 Loading CLIP model (openai/clip-vit-base-patch16)...")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16", use_safetensors=True).to(DEVICE)

# Freeze CLIP backbone
for param in clip_model.parameters():
    param.requires_grad = False

class CLIPClassifier(nn.Module):
    def __init__(self, embed_dim=512):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )
    def forward(self, img_embeds):
        return self.fc(img_embeds)

classifier = CLIPClassifier().to(DEVICE)
optimizer = torch.optim.Adam(classifier.parameters(), lr=LR)
criterion = nn.BCEWithLogitsLoss()

# -----------------------------
# TRAINING LOOP (with early stopping)
# -----------------------------
best_val_acc = 0.0
patience_counter = 0
print("🚀 Starting training...\n")

for epoch in range(EPOCHS):
    classifier.train()
    train_loss, correct_train, total_train = 0, 0, 0

    for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Training]"):
        imgs, labels = imgs.to(DEVICE), labels.float().unsqueeze(1).to(DEVICE)
        with torch.no_grad():
            img_features = clip_model.get_image_features(imgs)

        outputs = classifier(img_features)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        preds = (torch.sigmoid(outputs) > 0.5).detach().cpu()
        correct_train += (preds.squeeze() == labels.cpu().squeeze()).sum().item()
        total_train += labels.size(0)
        train_loss += loss.item()

    train_acc = correct_train / total_train
    avg_train_loss = train_loss / len(train_loader)

    # -----------------------------
    # VALIDATION
    # -----------------------------
    classifier.eval()
    val_loss, correct_val, total_val = 0, 0, 0

    with torch.no_grad():
        for imgs, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Validation]"):
            imgs, labels = imgs.to(DEVICE), labels.float().unsqueeze(1).to(DEVICE)
            img_features = clip_model.get_image_features(imgs)
            outputs = classifier(img_features)
            loss = criterion(outputs, labels)

            preds = (torch.sigmoid(outputs) > 0.5).cpu()
            correct_val += (preds.squeeze() == labels.cpu().squeeze()).sum().item()
            total_val += labels.size(0)
            val_loss += loss.item()

    val_acc = correct_val / total_val
    avg_val_loss = val_loss / len(val_loader)

    print(f"\n📊 Epoch {epoch+1}/{EPOCHS}")
    print(f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
    print(f"Val Loss:   {avg_val_loss:.4f} | Val Acc:   {val_acc*100:.2f}%\n")

    # Early Stopping & Best Model Save
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        patience_counter = 0
        torch.save(classifier.state_dict(), "best_clip_classifier.pth")
        print(f"💾 Best model updated (Val Acc: {val_acc*100:.2f}%)\n")
    else:
        patience_counter += 1
        print(f"⏸️ No improvement for {patience_counter} epoch(s).")
        if patience_counter >= PATIENCE:
            print("🛑 Early stopping triggered.")
            break

# -----------------------------
# TEST EVALUATION
# -----------------------------
classifier.eval()
correct_test, total_test = 0, 0
with torch.no_grad():
    for imgs, labels in tqdm(test_loader, desc="🧪 Final Testing"):
        imgs, labels = imgs.to(DEVICE), labels.float().unsqueeze(1).to(DEVICE)
        img_features = clip_model.get_image_features(imgs)
        outputs = classifier(img_features)
        preds = (torch.sigmoid(outputs) > 0.5).cpu()
        correct_test += (preds.squeeze() == labels.cpu().squeeze()).sum().item()
        total_test += labels.size(0)

test_acc = correct_test / total_test
print(f"\n🧪 Final Test Accuracy: {test_acc*100:.2f}%")

# -----------------------------
# SAVE FINAL MODEL
# -----------------------------
torch.save(classifier.state_dict(), "clip_classifier_final.pth")
print(f"✅ Training complete. Best Validation Accuracy: {best_val_acc*100:.2f}%")
print("💾 Models saved as 'best_clip_classifier.pth' and 'clip_classifier_final.pth'\n")
5