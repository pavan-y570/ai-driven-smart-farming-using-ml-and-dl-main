# evaluate_model_on_dataset.py
import os, torch, numpy as np
from PIL import Image
from torchvision import transforms
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import json

# Edit these paths if needed
MODEL_PATH = r"D:\PlantDiseaseApp\final_model.pth"
DATA_ROOT = r"D:\PlantDiseaseApp\PlantVillage"
CLASS_ORDER_FILE = r"D:\PlantDiseaseApp\class_order.txt"  # created earlier

# load class names
if os.path.exists(CLASS_ORDER_FILE):
    with open(CLASS_ORDER_FILE, "r", encoding="utf8") as f:
        class_names = [c.strip() for c in f.read().strip().split(",") if c.strip()]
else:
    # fallback: folder order
    class_names = sorted([d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))])
print("Using classes (n={}):".format(len(class_names)))
for i,c in enumerate(class_names):
    print(i, c)

# device & transform
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

# Import your CNNClassifier definition (from train_model.py or replace with same class)
from train_model import CNNClassifier

# infer num_classes from class list
num_classes = len(class_names)
model = CNNClassifier(num_classes=num_classes)
state = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(state)
model.to(device).eval()

# Collect file paths and true labels
filepaths = []
labels = []
for i, cls in enumerate(class_names):
    folder = os.path.join(DATA_ROOT, cls)
    if not os.path.isdir(folder):
        continue
    for fn in os.listdir(folder):
        if fn.lower().endswith(('.jpg','.jpeg','.png')):
            filepaths.append(os.path.join(folder, fn))
            labels.append(i)

print("Found {} images.".format(len(filepaths)))

# Evaluate (can be slow on CPU)
preds = []
batch = []
gt = []
with torch.no_grad():
    for idx, path in enumerate(filepaths):
        img = Image.open(path).convert("RGB")
        x = transform(img).unsqueeze(0).to(device)
        out = model(x)
        p = torch.softmax(out, dim=1).cpu().numpy()[0]
        preds.append(int(np.argmax(p)))
        gt.append(labels[idx])
        if (idx+1) % 200 == 0:
            print("Processed", idx+1)

# Metrics
cm = confusion_matrix(gt, preds)
print("\nClassification report:\n")
print(classification_report(gt, preds, target_names=class_names, digits=4))

# Save confusion matrix plot and top confusions
import matplotlib
matplotlib.use('Agg')
plt.figure(figsize=(12,10))
sns.heatmap(cm, annot=False, cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
print("\nSaved confusion_matrix.png")

# Show top confusions for a target class (e.g. Potato___healthy)
def show_confusions(target_name, topk=5):
    if target_name not in class_names:
        print("Target class not found:", target_name)
        return
    i = class_names.index(target_name)
    row = cm[i].copy()
    row[i] = 0
    top = row.argsort()[::-1][:topk]
    print(f"\nTop {topk} confusions for {target_name}:")
    for t in top:
        print(f"{class_names[t]} : {row[t]}")

# Example: inspect Potato___healthy confusions
show_confusions("Potato___healthy", topk=5)

# Save misclassified examples (first 200)
mis_examples = []
for fp, t, p in zip(filepaths, gt, preds):
    if t != p:
        mis_examples.append((fp, class_names[t], class_names[p]))
        if len(mis_examples) >= 200:
            break

with open("misclassified_samples.json", "w", encoding="utf8") as f:
    json.dump(mis_examples, f, indent=2)

print("\nSaved misclassified_samples.json (first 200 examples).")
