import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2
import io
import os
import traceback

st.set_page_config(page_title="Plant Disease Detection", layout="centered")

# -----------------------
# Model architecture
# -----------------------
class CNNClassifier(nn.Module):
    def __init__(self, num_classes=16):
        super(CNNClassifier, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(), nn.BatchNorm2d(32), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.BatchNorm2d(64), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(), nn.BatchNorm2d(128), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.ReLU(), nn.BatchNorm2d(256), nn.MaxPool2d(2),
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
# Utilities
# -----------------------
def load_class_names_from_file():
    if os.path.exists("class_order.txt"):
        try:
            with open("class_order.txt", "r", encoding="utf8") as f:
                text = f.read().strip()
                if text:
                    return [c.strip() for c in text.split(",") if c.strip()]
        except Exception:
            pass
    return None

CLASS_NAMES = load_class_names_from_file()
if CLASS_NAMES is None:
    # placeholder until model loads and infers classes
    CLASS_NAMES = [f"Class_{i}" for i in range(16)]

@st.cache_resource
def load_model_from_path(path, device):
    # tries to load a checkpoint and constructs model with inferred num_classes
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    ckpt = torch.load(path, map_location="cpu")
    # Try common final-layer keys, fallback to largest 2D weight dim
    possible_keys = ["fc_layers.4.weight","fc.4.weight","classifier.4.weight","classifier.weight","linear.weight"]
    num_classes = None
    for k in possible_keys:
        if k in ckpt:
            num_classes = int(ckpt[k].shape[0])
            break
    if num_classes is None:
        # heuristic
        max_out = None
        for k,v in ckpt.items():
            if hasattr(v, "ndim") and v.ndim == 2:
                out = v.shape[0]
                if max_out is None or out > max_out:
                    max_out = out
        num_classes = int(max_out) if max_out is not None else 16

    model = CNNClassifier(num_classes=num_classes).to(device)
    model.load_state_dict(ckpt)
    model.eval()
    return model, num_classes

# -----------------------
# Transforms
# -----------------------
IMAGE_SIZE = (128,128)
def get_transform():
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

# -----------------------
# Grad-CAM (fixed: detach before numpy; use requires_grad input)
# -----------------------
def compute_grad_cam(model, pil_image, target_class, device):
    """
    model: torch model (on device)
    pil_image: PIL Image (RGB)
    target_class: int
    returns: heatmap (float 0..1) resized to IMAGE_SIZE
    """
    # prepare input tensor on device with requires_grad
    transform = get_transform()
    input_tensor = transform(pil_image).unsqueeze(0).to(device)
    input_tensor.requires_grad_(True)

    # find last conv2d layer in model.conv_layers
    target_conv = None
    for module in reversed(list(model.conv_layers)):
        if isinstance(module, nn.Conv2d):
            target_conv = module
            break
    if target_conv is None:
        raise RuntimeError("No Conv2d found for Grad-CAM")

    activations = None
    gradients = None

    def forward_hook(module, inp, out):
        nonlocal activations
        activations = out  # may require grad

    def backward_hook(module, grad_in, grad_out):
        nonlocal gradients
        gradients = grad_out[0]

    fh = target_conv.register_forward_hook(forward_hook)
    bh = target_conv.register_backward_hook(backward_hook)

    # forward
    outputs = model(input_tensor)
    # backward on target class score
    model.zero_grad()
    score = outputs[0, int(target_class)]
    score.backward(retain_graph=False)

    # pooled gradients
    pooled = torch.mean(gradients, dim=[0,2,3])  # shape (C,)
    # weight activations
    act = activations.detach().cpu()  # detach before further ops
    pooled_cpu = pooled.detach().cpu().numpy()  # to numpy on cpu

    # act has shape (1,C,H,W) on CPU
    act_np = act.numpy()[0]  # C,H,W
    # multiply channels by pooled gradients
    for i in range(act_np.shape[0]):
        act_np[i] *= pooled_cpu[i]

    # average over channels
    heatmap = np.mean(act_np, axis=0)
    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() != 0:
        heatmap = heatmap / heatmap.max()

    # resize to IMAGE_SIZE
    heatmap_resized = cv2.resize(heatmap, IMAGE_SIZE)
    # cleanup hooks
    fh.remove(); bh.remove()

    return heatmap_resized  # numpy float array [0..1]

def overlay_on_image(pil_img, heatmap):
    img = pil_img.resize(IMAGE_SIZE)
    img_np = np.array(img)  # H,W,3 RGB
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    # convert heatmap_color to RGB ordering (cv2 gives BGR)
    heatmap_color_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img_np, 0.6, heatmap_color_rgb, 0.4, 0)
    return overlay

# -----------------------
# UI
# -----------------------
st.title("🌿 Plant Disease Detection")
st.write("Upload a leaf image. Model predicts disease and shows Grad-CAM.")

st.sidebar.header("Model Settings")
model_path_input = st.sidebar.text_input("Model path (optional)", value=os.path.abspath("final_model.pth"))
use_gpu = st.sidebar.checkbox("Use GPU if available", value=False)
device = torch.device("cuda" if (torch.cuda.is_available() and use_gpu) else "cpu")
st.sidebar.write(f"Device: {device}")

load_button = st.sidebar.button("Load model")

if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
if load_button or not st.session_state.model_loaded:
    try:
        model, inferred_num_classes = load_model_from_path(model_path_input, device)
        st.session_state.model = model
        st.session_state.model_path = model_path_input
        st.session_state.inferred_num_classes = inferred_num_classes
        st.session_state.model_loaded = True

        # if class_order.txt exists, it'll have been loaded earlier into CLASS_NAMES
        # but if class list length mismatches, we create placeholders
        if len(CLASS_NAMES) != inferred_num_classes:
            # try to auto fill with placeholders
            CLASS_NAMES[:] = [f"Class_{i}" for i in range(inferred_num_classes)]
        st.sidebar.success(f"Model loaded ({inferred_num_classes} classes)")
    except Exception as e:
        st.session_state.model_loaded = False
        st.sidebar.error(f"Failed to load model: {e}")
        st.sidebar.text(traceback.format_exc())

uploaded = st.file_uploader("Upload leaf image (jpg/png)", type=["jpg","jpeg","png"])
cam = st.camera_input("Or take a photo (camera)")

img_bytes = None
if uploaded:
    img_bytes = uploaded.read()
elif cam:
    img_bytes = cam.getvalue()

if img_bytes is None:
    st.info("Upload an image to get a prediction.")
else:
    try:
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        st.error("Failed to read uploaded image: " + str(e))
        st.stop()

    st.image(pil_img, caption="Uploaded Image", use_column_width=True)

    if not st.session_state.model_loaded:
        st.error("Load the model first from the sidebar.")
    else:
        model = st.session_state.model
        # get probs under no_grad
        transform = get_transform()
        x = transform(pil_img).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        topk = probs.argsort()[::-1][:3]
        top_idx = int(topk[0])
        # label lookup
        label = CLASS_NAMES[top_idx] if top_idx < len(CLASS_NAMES) else f"Class_{top_idx}"

        st.subheader("Prediction")
        st.write(f"**Disease:** {label}")
        st.write(f"**Confidence:** {probs[top_idx]*100:.2f}%")

        st.write("Top-3 Predictions:")
        for idx in topk:
            name = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else f"Class_{idx}"
            st.write(f"- {name} — {probs[idx]*100:.2f}%")

        # Grad-CAM: compute with gradients properly (detach handled inside)
        try:
            heatmap = compute_grad_cam(model, pil_img, top_idx, device)  # numpy [0..1]
            overlay = overlay_on_image(pil_img, heatmap)
            st.subheader("Grad-CAM Heatmap")
            st.image(heatmap, caption="Heatmap (grayscale)", clamp=True, width=300)
            st.image(overlay, caption="Overlay (image + heatmap)", use_column_width=False, width=300)
        except Exception as e:
            st.error("Grad-CAM failed: " + str(e))
            st.text(traceback.format_exc())

st.markdown("---")
st.caption("Notes: If labels look wrong, create class_order.txt (comma-separated class folder names in training order) in project root. The app will auto-load it.")
