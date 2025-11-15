from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from transformers import CLIPModel, CLIPProcessor
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
import io, os, base64
import numpy as np
import cv2

# ==========================
# 1. FASTAPI INITIALIZATION
# ==========================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# ==========================
# 2. CONFIG
# ==========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "model", "best_clip_classifier.pth")
device = "cuda" if torch.cuda.is_available() else "cpu"

# ==========================
# 3. LOAD CLIP BACKBONE
# ==========================
print("📦 Loading CLIP model (openai/clip-vit-base-patch16)...")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").to(device)
clip_model.eval()

# Freeze backbone
for param in clip_model.parameters():
    param.requires_grad = False

# ==========================
# 4. CLASSIFIER DEFINITION
# ==========================
class CLIPClassifier(nn.Module):
    def __init__(self, embed_dim=512):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

    def forward(self, img_features):
        return self.fc(img_features)

# ==========================
# 5. LOAD TRAINED CLASSIFIER
# ==========================
print(f"🔍 Loading classifier from: {model_path}")
try:
    classifier = CLIPClassifier(embed_dim=512).to(device)
    state_dict = torch.load(model_path, map_location=device)
    classifier.load_state_dict(state_dict)
    classifier.eval()
    print("✅ Classifier loaded successfully.")
except Exception as e:
    print("❌ Error loading classifier:", e)
    classifier = None

# ==========================
# 6. IMAGE TRANSFORM
# ==========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# ==========================
# 7. GRAD-CAM–STYLE HEATMAP
# ==========================
def generate_heatmap(image_tensor):
    """
    Generates an approximate heatmap using CLIP's attention maps.
    Falls back to a uniform transparent overlay if unavailable.
    """
    try:
        with torch.no_grad():
            # Run CLIP vision forward with attention outputs
            outputs = clip_model.vision_model(
                image_tensor,
                output_attentions=True,
                return_dict=True
            )
            # Take last layer attention
            attn = outputs.attentions[-1]  # (batch, heads, tokens, tokens)
            attn_map = attn.mean(dim=1)[0, 0, 1:]  # average heads, skip CLS token
            # reshape to 14x14 and normalize
            attn_map = attn_map.reshape(14, 14).cpu().numpy()
            attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min())
            attn_map = cv2.resize(attn_map, (224, 224))
            heatmap = cv2.applyColorMap(np.uint8(255 * attn_map), cv2.COLORMAP_JET)
            return heatmap
    except Exception as e:
        print("⚠️ Heatmap generation failed:", e)
        # fallback: transparent overlay
        blank = np.zeros((224, 224, 3), dtype=np.uint8)
        return blank

# ==========================
# 8. PREDICT ENDPOINT
# ==========================
@app.post("/predict/")
async def predict_image(file: UploadFile = File(...)):
    if classifier is None:
        return {"error": "Classifier not loaded."}

    # Read and preprocess
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    # Get CLIP embeddings
    with torch.no_grad():
        img_features = clip_model.get_image_features(image_tensor)
        outputs = classifier(img_features)
        probs = torch.sigmoid(outputs).item()

    # Compute probabilities
    fake_prob = (probs * 100)
    real_prob = ((1 - probs) * 100)
    prediction = "Fake" if probs > 0.5 else "Real"

    # Visualization
    heatmap = generate_heatmap(image_tensor)
    img_np = np.array(image.resize((224, 224)))
    overlay = cv2.addWeighted(img_np, 0.6, heatmap, 0.4, 0)
    _, buffer = cv2.imencode(".jpg", overlay)
    explanation_b64 = base64.b64encode(buffer).decode("utf-8")

    result = {
        "prediction": prediction,
        "fake_confidence": round(fake_prob, 2),
        "real_confidence": round(real_prob, 2),
        "explanation_image": explanation_b64
    }

    print(f"🧾 Prediction: {prediction} | Real: {real_prob:.2f}% | Fake: {fake_prob:.2f}%")
    return result

# ==========================
# 9. LIGHTWEIGHT ENDPOINT (Extension)
# ==========================
@app.post("/predict_simple/")
async def predict_simple(file: UploadFile = File(...)):
    """Lightweight endpoint for Chrome extension."""
    if classifier is None:
        return {"error": "Classifier not loaded."}

    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        img_features = clip_model.get_image_features(image_tensor)
        outputs = classifier(img_features)
        probs = torch.sigmoid(outputs).item()

    prediction = "Fake" if probs > 0.5 else "Real"
    return {"prediction": prediction}
