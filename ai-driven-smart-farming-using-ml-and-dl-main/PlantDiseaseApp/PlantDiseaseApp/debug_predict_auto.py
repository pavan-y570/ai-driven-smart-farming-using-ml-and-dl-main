# debug_predict_auto.py
import os, glob, traceback
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms

# import your model class - adjust import path if needed
# If CNNClassifier is defined in train_model.py, this will import it.
from train_model import CNNClassifier

# ------------ CONFIG ------------
MODEL_PATH = r"D:\PlantDiseaseApp\final_model.pth"   # update if your model file name differs
DATASET_ROOT = r"D:\PlantDiseaseApp\PlantVillage"   # your PlantVillage dataset folder
# ------------ end config --------

def print_class_order(root):
    if not os.path.exists(root):
        print("Dataset folder not found:", root)
        return []
    classes = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])
    print(f"Found {len(classes)} class folders in dataset root.")
    for i,c in enumerate(classes):
        print(f"{i}: {c}")
    # save comma-separated list
    with open("class_order.txt", "w", encoding="utf8") as f:
        f.write(",".join(classes))
    print("\nSaved comma-separated class list to class_order.txt")
    return classes

def auto_pick_image_for_class(class_name):
    folder = os.path.join(DATASET_ROOT, class_name)
    if not os.path.exists(folder):
        print("Class folder not found:", folder)
        return None
    files = glob.glob(os.path.join(folder, "*.*"))
    # prefer jpg/jpeg/png
    files = [f for f in files if f.lower().endswith(('.jpg','.jpeg','.png'))]
    if not files:
        # pick any file
        files = glob.glob(os.path.join(folder, "*.*"))
    if not files:
        print("No files found in:", folder)
        return None
    # use first file
    return files[0]

def predict_on_image(model_path, sample_image_path, num_classes=16):
    device = torch.device("cpu")
    print("Loading model from:", model_path)
    model = CNNClassifier(num_classes=num_classes)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    print("Model loaded. Using device:", device)

    transform = transforms.Compose([
        transforms.Resize((128,128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    img = Image.open(sample_image_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(x)
        probs = torch.softmax(out, dim=1).cpu().numpy()[0]

    topk = np.argsort(probs)[::-1][:10]
    print("\nSample image used:", sample_image_path)
    print("\nTop predictions (index : prob%)")
    for i in topk[:5]:
        print(f"{i} : {probs[i]*100:.2f}%")
    return probs, topk

if __name__ == "__main__":
    try:
        class_list = print_class_order(DATASET_ROOT)
        if not class_list:
            raise SystemExit("No classes found; check DATASET_ROOT path.")
        # Try to auto-pick an example from Pepper__bell___Bacterial_spot (or use first class)
        preferred = "Pepper__bell___Bacterial_spot"
        if preferred in class_list:
            chosen_class = preferred
        else:
            chosen_class = class_list[0]
            print(f"\nPreferred class '{preferred}' not found, using: {chosen_class}")

        sample_image = auto_pick_image_for_class(chosen_class)
        if not sample_image:
            raise SystemExit("No image found to test in class folder: " + chosen_class)

        # Infer num_classes from model weights shape if possible:
        # Try to detect final fc size from checkpoint
        state = torch.load(MODEL_PATH, map_location="cpu")
        # Try common key names:
        final_out = None
        for key in ["fc_layers.4.weight","fc.4.weight","classifier.4.weight","classifier.weight","linear.weight"]:
            if key in state:
                final_out = state[key].shape[0]
                break
        if final_out is None:
            # fallback: largest 2D weight first dim
            max_out = None
            for k,v in state.items():
                if hasattr(v, "ndim") and v.ndim==2:
                    out = v.shape[0]
                    if max_out is None or out>max_out:
                        max_out = out
            final_out = max_out
        if final_out is None:
            raise SystemExit("Could not infer number of classes from checkpoint.")
        print("\nInferred num_classes from checkpoint:", final_out)

        probs, topk = predict_on_image(MODEL_PATH, sample_image, num_classes=int(final_out))

        print("\n=== Done ===")
        print("If the top predicted index above corresponds to the class 'Pepper__bell___Bacterial_spot' in the class_order.txt, the model is correct.")
        print("Otherwise copy the class_order.txt contents into the Streamlit sidebar Class names box (comma-separated) to align labels with the model indices.")
    except Exception as e:
        print("ERROR:")
        traceback.print_exc()
