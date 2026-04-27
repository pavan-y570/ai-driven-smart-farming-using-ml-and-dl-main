# debug_predict.py
import torch, numpy as np
from PIL import Image
from train_model import CNNClassifier   # if your train script defines CNNClassifier; else import from app file
import torchvision.transforms as transforms
import os

MODEL = r"D:\PlantDiseaseApp\final_model.pth"  # or best_model.pth
IMAGE = r"D:\PlantDiseaseApp\PlantVillage\Pepper__bell___Bacterial_spot\0001.jpg"
  # put the path to your uploaded image here

device = torch.device("cpu")
# replace num_classes with the number your checkpoint uses or infer (16)
model = CNNClassifier(num_classes=16)
state = torch.load(MODEL, map_location=device)
model.load_state_dict(state)
model.to(device).eval()

transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

img = Image.open(IMAGE).convert("RGB")
x = transform(img).unsqueeze(0).to(device)
with torch.no_grad():
    out = model(x)
    probs = torch.softmax(out, dim=1).cpu().numpy()[0]

topk = np.argsort(probs)[::-1][:5]
print("Top-5 (index : prob):")
for i in topk:
    print(i, probs[i])
