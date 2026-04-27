# train_model_fixed.py
"""
Improved, corrected training script:
 - Creates stratified train/val/test split (dataset_split/)
 - Uses torchvision.datasets.ImageFolder for train/val/test
 - Trains a small CNN (same architecture as your original)
 - Evaluates on test set and saves confusion matrix + classification report
 - Produces Grad-CAM for one sample image
"""
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path
import logging
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from PIL import Image

# -----------------------
# CONFIG
# -----------------------
ROOT_DIR = Path.cwd()  # project root where this script is placed
ORIG_DATASET_DIR = ROOT_DIR / "PlantVillage"             # original dataset (folders per class)
SPLIT_DIR = ROOT_DIR / "dataset_split"                  # output split (train/val/test)
MODEL_SAVE_NAME = ROOT_DIR / "final_model.pth"
BATCH_SIZE = 32
NUM_WORKERS = 0           # Windows: set 0; on Linux increase to 4
NUM_EPOCHS = 30
SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
IMG_SIZE = (128, 128)
LOG_FILE = ROOT_DIR / "training_log.txt"

# -----------------------
# Logging
# -----------------------
logging.basicConfig(filename=str(LOG_FILE), level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# -----------------------
# Simple CNN (same structure as you used)
# -----------------------
class CNNClassifier(nn.Module):
    def __init__(self, num_classes=16):
        super(CNNClassifier, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(), nn.BatchNorm2d(32), nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(), nn.BatchNorm2d(64), nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(), nn.BatchNorm2d(128), nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(), nn.BatchNorm2d(256), nn.MaxPool2d(2),
        )
        self.fc_layers = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 8 * 8, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x

# -----------------------
# Utilities: stratified split (files)
# -----------------------
def create_stratified_split(orig_root: Path, out_root: Path, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Create dataset_split/train, val, test with same folder structure.
    Stratified by class label. Copies files (does not move).
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    if not orig_root.exists():
        raise FileNotFoundError(f"Original dataset folder not found: {orig_root}")

    classes = sorted([d.name for d in orig_root.iterdir() if d.is_dir()])
    if len(classes) == 0:
        raise RuntimeError("No class subfolders found in original dataset folder")

    # Collect files per class
    files = []
    labels = []
    for cls in classes:
        folder = orig_root / cls
        imgs = [str(p) for p in folder.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp')]
        files.extend(imgs)
        labels.extend([cls] * len(imgs))

    if len(files) == 0:
        raise RuntimeError("No images found in dataset")

    # First split train vs temp
    train_files, temp_files, train_labels, temp_labels = train_test_split(
        files, labels, train_size=train_ratio, stratify=labels, random_state=SEED
    )
    # Then split temp into val and test
    val_fraction_of_temp = val_ratio / (val_ratio + test_ratio)
    val_files, test_files, val_labels, test_labels = train_test_split(
        temp_files, temp_labels, train_size=val_fraction_of_temp, stratify=temp_labels, random_state=SEED
    )

    # helper to copy
    def copy_list(files_list, labels_list, split_name):
        for src, cls in tqdm(zip(files_list, labels_list), total=len(files_list), desc=f"Copying {split_name}"):
            dst_dir = out_root / split_name / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            src_name = Path(src).name
            dst = dst_dir / src_name
            # avoid overwrite by renaming
            if dst.exists():
                base, ext = src_name.rsplit('.', 1)
                dst = dst_dir / f"{base}_{random.randint(0,9999)}.{ext}"
            shutil.copy2(src, dst)

    # Clean output folder and copy
    if out_root.exists():
        print(f"Removing existing split folder: {out_root} (will recreate)")
        shutil.rmtree(out_root)
    for s in ("train", "val", "test"):
        (out_root / s).mkdir(parents=True, exist_ok=True)

    copy_list(train_files, train_labels, "train")
    copy_list(val_files, val_labels, "val")
    copy_list(test_files, test_labels, "test")

    # Print counts
    def counts(split):
        d = {}
        root = out_root / split
        for cls in classes:
            folder = root / cls
            n = 0
            if folder.exists():
                n = len([f for f in folder.iterdir() if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp')])
            d[cls] = n
        return d

    print("Split created at:", out_root)
    print("Train counts (per class):", counts("train"))
    print("Val counts (per class):", counts("val"))
    print("Test counts (per class):", counts("test"))
    # Save class order (train order)
    with open(out_root / "class_order.txt", "w", encoding="utf8") as f:
        classes_train = sorted([d.name for d in (out_root / "train").iterdir() if d.is_dir()])
        f.write(",".join(classes_train))
    print("Saved class_order.txt in split folder")

# -----------------------
# Grad-CAM helper (safe detach)
# -----------------------
def grad_cam_numpy(model: nn.Module, pil_img: Image.Image, target_index: int, device: torch.device, img_size=(128,128)):
    """
    Return heatmap as numpy float array [0..1] resized to img_size
    """
    model.eval()
    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    x = transform(pil_img).unsqueeze(0).to(device)
    x.requires_grad_(True)

    # find last conv2d
    target_conv = None
    for m in reversed(list(model.conv_layers)):
        if isinstance(m, nn.Conv2d):
            target_conv = m
            break
    if target_conv is None:
        raise RuntimeError("No Conv2d in model.conv_layers for grad-cam")

    activations = None
    gradients = None
    def forward_hook(m, i, o): 
        nonlocal activations
        activations = o
    def backward_hook(m, gi, go):
        nonlocal gradients
        gradients = go[0]

    fh = target_conv.register_forward_hook(forward_hook)
    bh = target_conv.register_backward_hook(backward_hook)

    outputs = model(x)
    score = outputs[0, int(target_index)]
    model.zero_grad()
    score.backward(retain_graph=False)

    pooled = torch.mean(gradients, dim=[0,2,3]).detach().cpu().numpy()  # (C,)
    activ = activations.detach().cpu().numpy()[0]  # (C,H,W)

    for c in range(activ.shape[0]):
        activ[c] *= pooled[c]
    heatmap = np.mean(activ, axis=0)
    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() != 0:
        heatmap = heatmap / heatmap.max()
    heatmap = cv2.resize(heatmap, img_size)
    fh.remove(); bh.remove()
    return heatmap

def overlay_heatmap(pil_img: Image.Image, heatmap: np.ndarray, img_size=(128,128)):
    img = pil_img.resize(img_size)
    img_np = np.array(img)[:, :, ::-1]  # RGB->BGR for cv2
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img_np, 0.6, heatmap_color, 0.4, 0)
    # convert back to RGB for PIL/plt
    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    return overlay_rgb

# -----------------------
# Train + evaluate
# -----------------------
def train_and_evaluate(split_dir: Path, model_save_path: Path):
    train_dir = split_dir / "train"
    val_dir = split_dir / "val"
    test_dir = split_dir / "test"

    # Transforms
    train_tf = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(0.1,0.1,0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    train_ds = datasets.ImageFolder(root=str(train_dir), transform=train_tf)
    val_ds   = datasets.ImageFolder(root=str(val_dir), transform=eval_tf)
    test_ds  = datasets.ImageFolder(root=str(test_dir), transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    class_names = train_ds.classes
    num_classes = len(class_names)
    print("Classes:", num_classes)
    print(class_names)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNClassifier(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    best_val_acc = 0.0
    history = {"train_loss":[], "val_loss":[], "train_acc":[], "val_acc":[]}

    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0; running_correct = 0; running_total = 0
        for imgs, labs in train_loader:
            imgs, labs = imgs.to(device), labs.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labs)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            preds = out.argmax(dim=1)
            running_correct += (preds == labs).sum().item()
            running_total += imgs.size(0)

        train_loss = running_loss / running_total
        train_acc = running_correct / running_total * 100.0

        # validation
        model.eval()
        val_loss = 0.0; val_corr = 0; val_tot = 0
        with torch.no_grad():
            for imgs, labs in val_loader:
                imgs, labs = imgs.to(device), labs.to(device)
                out = model(imgs)
                loss = criterion(out, labs)
                val_loss += loss.item() * imgs.size(0)
                preds = out.argmax(dim=1)
                val_corr += (preds == labs).sum().item()
                val_tot += imgs.size(0)
        val_loss = val_loss / val_tot
        val_acc = val_corr / val_tot * 100.0

        history["train_loss"].append(train_loss); history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc); history["val_acc"].append(val_acc)

        scheduler.step(val_loss)
        logging.info(f"Epoch {epoch+1}/{NUM_EPOCHS} - train_loss {train_loss:.4f} train_acc {train_acc:.2f}%  val_loss {val_loss:.4f} val_acc {val_acc:.2f}%")
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} - train_loss {train_loss:.4f} train_acc {train_acc:.2f}%  val_loss {val_loss:.4f} val_acc {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), str(model_save_path))
            print("Saved best model:", model_save_path)

    # Evaluate on test
    print("Loading best model for test evaluation...")
    model.load_state_dict(torch.load(str(model_save_path), map_location=device))
    model.to(device).eval()

    all_preds = []; all_labels = []
    with torch.no_grad():
        for imgs, labs in test_loader:
            imgs, labs = imgs.to(device), labs.to(device)
            out = model(imgs)
            preds = out.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labs.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds)
    cls_report = classification_report(all_labels, all_preds, target_names=class_names)
    print("Classification report:\n", cls_report)

    # save confusion matrix figure
    plt.figure(figsize=(12,10))
    sns.heatmap(cm, annot=False, cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion matrix")
    plt.tight_layout()
    plt.savefig(ROOT_DIR / "confusion_matrix.png")
    print("Saved confusion_matrix.png")

    with open(ROOT_DIR / "classification_report.txt", "w", encoding="utf8") as f:
        f.write(cls_report)
    print("Saved classification_report.txt")

    # Sample Grad-CAM on first test image
    sample_path = None
    for cls in class_names:
        folder = test_dir / cls
        if folder.exists():
            imgs = [p for p in folder.iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp')]
            if imgs:
                sample_path = imgs[0]
                break

    if sample_path is not None:
        pil_img = Image.open(sample_path).convert("RGB")
        # predict
        transform_eval = transforms.Compose([transforms.Resize(IMG_SIZE), transforms.ToTensor(),
                                             transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
        x = transform_eval(pil_img).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(x)
            probs = torch.softmax(out, dim=1).cpu().numpy()[0]
        top_idx = int(np.argmax(probs))
        print("Sample:", sample_path, "predicted idx:", top_idx, "label:", class_names[top_idx], "conf:", probs[top_idx])

        # grad-cam
        heat = grad_cam_numpy(model, pil_img, top_idx, device, img_size=IMG_SIZE)
        overlay = overlay_heatmap(pil_img, heat, img_size=IMG_SIZE)
        # save visuals
        cv2.imwrite(str(ROOT_DIR / "gradcam_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        np.save(ROOT_DIR / "gradcam_heatmap.npy", heat)
        print("Saved gradcam_overlay.png and gradcam_heatmap.npy")

    return model, class_names

# -----------------------
# Run everything
# -----------------------
if __name__ == "__main__":
    print("Starting dataset split (stratified)...")
    create_stratified_split(ORIG_DATASET_DIR, SPLIT_DIR, TRAIN_RATIO, VAL_RATIO, TEST_RATIO)
    print("Split done. Starting training...")
    model, classes = train_and_evaluate(SPLIT_DIR, MODEL_SAVE_NAME)
    print("Done. Model saved to:", MODEL_SAVE_NAME)
    print("Class order (train):", classes)
