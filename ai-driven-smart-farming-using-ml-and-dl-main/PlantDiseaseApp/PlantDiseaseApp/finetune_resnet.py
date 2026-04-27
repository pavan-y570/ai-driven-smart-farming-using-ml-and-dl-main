# finetune_resnet.py
import torch, os, time
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import torch.nn as nn, torch.optim as optim

DATA_DIR = r"D:\PlantDiseaseApp\PlantVillage"  # expects subfolders per class
OUTPUT_MODEL = r"D:\PlantDiseaseApp\resnet50_finetuned.pth"
BATCH_SIZE = 32
NUM_EPOCHS = 10
LR = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# transforms
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2,0.2,0.2,0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
val_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# datasets
full_dataset = datasets.ImageFolder(DATA_DIR, transform=train_tf)
class_names = full_dataset.classes
num_classes = len(class_names)
print("Num classes:", num_classes)

# split dataset
val_split = int(0.15 * len(full_dataset))
train_split = len(full_dataset) - val_split
train_ds, val_ds = torch.utils.data.random_split(full_dataset, [train_split, val_split])

train_ds.dataset.transform = train_tf
val_ds.dataset.transform = val_tf

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

# model
model = models.resnet50(pretrained=True)
# replace final fc
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(DEVICE)

# freeze all layers except final layer for first few epochs
for name, param in model.named_parameters():
    if "fc" not in name:
        param.requires_grad = False

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

best_acc = 0.0
for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0
    running_correct = 0
    total = 0
    for imgs, labs in train_loader:
        imgs, labs = imgs.to(DEVICE), labs.to(DEVICE)
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labs)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * imgs.size(0)
        _, preds = torch.max(out, 1)
        running_correct += (preds == labs).sum().item()
        total += imgs.size(0)

    epoch_loss = running_loss / total
    epoch_acc = running_correct / total
    print(f"Epoch {epoch+1}/{NUM_EPOCHS} - train loss {epoch_loss:.4f} acc {epoch_acc:.4f}")

    # validation
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for imgs, labs in val_loader:
            imgs, labs = imgs.to(DEVICE), labs.to(DEVICE)
            out = model(imgs)
            loss = criterion(out, labs)
            val_loss += loss.item() * imgs.size(0)
            _, preds = torch.max(out, 1)
            val_correct += (preds == labs).sum().item()
            val_total += imgs.size(0)
    val_loss /= val_total
    val_acc = val_correct / val_total
    print(f"Validation loss {val_loss:.4f}, acc {val_acc:.4f}")

    scheduler.step(val_loss)

    # unfreeze more layers after first 3 epochs (optional)
    if epoch == 2:
        for param in model.parameters():
            param.requires_grad = True
        optimizer = optim.Adam(model.parameters(), lr=LR/10)
        print("Unfroze all layers; continuing training with lower lr")

    # save best
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), OUTPUT_MODEL)
        print("Saved best model:", OUTPUT_MODEL)

print("Training done. Best val acc:", best_acc)
