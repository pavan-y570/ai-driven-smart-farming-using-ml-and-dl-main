import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2
import os
import traceback

st.set_page_config(page_title="Plant Disease Detection", layout="centered")

# -------------------------
# MODEL ARCHITECTURE
# -------------------------
class CNNClassifier(nn.Module):
    def __init__(self, num_classes=16):  # update class count if needed
        super(CNNClassifier, self).__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(256),
            nn.MaxPool2d(2),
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


# -------------------------
# HELPER: load model (cached)
# -------------------------
@st.cache_resource
def load_model_auto(path_candidates, num_classes, device):
    last_err = None
    for path in path_candidates:
        if not os.path.exists(path):
            continue
        try:
            model = CNNClassifier(num_classes=num_classes).to(device)
            state = torch.load(path, map_location=device)
            model.load_state_dict(state)
            model.eval()
            return model, path, None
        except Exception as e:
            last_err = traceback.format_exc()
    return None, None, last_err or "No model file found in candidates."


# -------------------------
# GRAD-CAM for Visualization (robust)
# -------------------------
def generate_grad_cam(model, image_tensor, class_index, device):
    model.eval()
    # find last Conv2d layer
    target_layer = None
    for m in reversed(list(model.conv_layers)):
        if isinstance(m, nn.Conv2d):
            target_layer = m
            break
    if target_layer is None:
        raise RuntimeError("No Conv2d layer found in model.conv_layers for Grad-CAM")

    activations = None
    gradients = None

    def save_activation(module, inp, out):
        nonlocal activations
        activations = out

    def save_gradient(module, grad_in, grad_out):
        nonlocal gradients
        gradients = grad_out[0]

    fh = target_layer.register_forward_hook(save_activation)
    bh = target_layer.register_backward_hook(save_gradient)

    image_tensor = image_tensor.to(device)
    output = model(image_tensor)
    model.zero_grad()
    score = output[0, class_index]
    score.backward(retain_graph=True)

    pooled_gradients = torch.mean(gradients, dim=[0, 2, 3]).cpu().detach().numpy()
    activ = activations[0].cpu().detach().numpy()  # (C, H, W)

    for i in range(activ.shape[0]):
        activ[i, :, :] *= pooled_gradients[i]

    heatmap = np.mean(activ, axis=0)
    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() != 0:
        heatmap /= heatmap.max()

    heatmap = cv2.resize(heatmap, (128, 128))
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    fh.remove()
    bh.remove()
    return heatmap_color, heatmap_uint8


# -------------------------
# STREAMLIT UI
# -------------------------
st.title("🌿 Plant Disease Detection System")
st.write("Upload a leaf image to detect the disease using your trained CNN model.")

# Sidebar options
st.sidebar.header("Model & Settings")
default_final = os.path.join(os.path.dirname(os.getcwd()), "final_model.pth")
# Better defaults: check both final_model.pth and best_model.pth in project root
project_root = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.isdir(os.path.join(os.getcwd(), "..")) else os.getcwd()
candidate1 = os.path.join(project_root, "final_model.pth")
candidate2 = os.path.join(project_root, "best_model.pth")
# let user override
model_path_input = st.sidebar.text_input("Model path (optional)", value=candidate1 if os.path.exists(candidate1) else candidate2)
num_classes = st.sidebar.number_input("Number of classes", min_value=2, value=16, step=1)
use_gpu = st.sidebar.checkbox("Use GPU if available (requires CUDA)", value=False)
reload_btn = st.sidebar.button("Reload model")

device = torch.device("cuda" if (torch.cuda.is_available() and use_gpu) else "cpu")
st.sidebar.write(f"Device: {device}")

# load model (auto fallback)
candidates = [p for p in [model_path_input, candidate1, candidate2] if p]
model, used_path, load_err = load_model_auto(candidates, int(num_classes), device)

if model is None:
    st.sidebar.error("Model not loaded.")
    if load_err:
        st.sidebar.text("Error details:")
        st.sidebar.text(load_err.splitlines()[-1])
    st.info("Place `final_model.pth` or `best_model.pth` in project root, or set path above.")
else:
    st.sidebar.success(f"Model loaded from: {used_path}")

# File uploader
uploaded_file = st.file_uploader("Upload a leaf image (jpg/png)", type=["jpg", "jpeg", "png"])
if uploaded_file is None:
    st.info("Upload an image to get started.")
else:
    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception as e:
        st.error("Failed to open image: " + str(e))
        st.text(traceback.format_exc())
        st.stop()

    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    try:
        x = transform(image).unsqueeze(0).to(device)
    except Exception as e:
        st.error("Transform failed: " + str(e))
        st.stop()

    # Ensure model loaded
    if model is None:
        st.error("Model not loaded. Check sidebar for errors and reload.")
    else:
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        topk = np.argsort(probs)[::-1][:3]
        st.subheader("Top predictions")
        for i, idx in enumerate(topk):
            st.write(f"{i+1}. Class {idx} — {probs[idx]*100:.2f}%")

        # Grad-CAM (show both heatmap & overlay)
        try:
            heatmap_color, heatmap_gray = generate_grad_cam(model, x, int(topk[0]), device)
            img_np = np.array(image.resize((128, 128)))
            # overlay (ensure same color space)
            overlay = cv2.addWeighted(img_np, 0.6, heatmap_color, 0.4, 0)
            st.subheader("Grad-CAM")
            st.image(heatmap_gray, caption="Heatmap (grayscale)", clamp=True)
            st.image(overlay, caption="Overlay (image + heatmap)")
        except Exception as e:
            st.error("Grad-CAM failed: " + str(e))
            st.text(traceback.format_exc())

# Footer: show helpful tips
st.markdown("---")
st.caption("If the model isn't loaded, place `final_model.pth` or `best_model.pth` in project root (D:/PlantDiseaseApp) or enter its path in the sidebar. Set Number of classes to the value used during training (e.g., 16).")
