"""
Medical Image Triage System - FastAPI Backend
Capstone Project 4: Pneumonia Detection from Chest X-Rays
"""

import io
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models


# ─────────────────────────────────────────────
# App Setup
# ─────────────────────────────────────────────
app = FastAPI(
    title="Medical Image Triage API",
    description="Pneumonia Detection from Chest X-Rays using Custom CNN & ResNet",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASSES = ["NORMAL", "PNEUMONIA"]


# ─────────────────────────────────────────────
# Custom CNN (same as training)
# ─────────────────────────────────────────────
class CustomCNN(nn.Module):

    def __init__(self):
        super(CustomCNN, self).__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # for 128x128 input
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2)
        )

    def forward(self, x):

        x = self.conv(x)

        x = self.fc(x)

        return x


# ─────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────
cnn_model = None
resnet_model = None


# ─────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────
cnn_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

resnet_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


# ─────────────────────────────────────────────
# Load Models
# ─────────────────────────────────────────────
def load_models():

    global cnn_model, resnet_model

    # Custom CNN
    cnn_model = CustomCNN()

    cnn_path = Path("custom_cnn_pneumonia1.pth")

    if cnn_path.exists():
        cnn_model.load_state_dict(
            torch.load(cnn_path, map_location=DEVICE)
        )
        print("✅ Custom CNN loaded")

    cnn_model.to(DEVICE).eval()

    # ResNet18
    resnet_model = models.resnet18(weights=None)

    resnet_model.fc = nn.Linear(
        resnet_model.fc.in_features, 2
    )

    resnet_path = Path("resnet_pneumonia.pth")

    if resnet_path.exists():
        resnet_model.load_state_dict(
            torch.load(resnet_path, map_location=DEVICE)
        )
        print("✅ ResNet18 loaded")

    resnet_model.to(DEVICE).eval()

    # warmup
    with torch.no_grad():

        cnn_model(torch.zeros(1, 3, 128, 128).to(DEVICE))

        resnet_model(torch.zeros(1, 3, 224, 224).to(DEVICE))

    print(f"🚀 Models ready on {DEVICE}")


load_models()


# ─────────────────────────────────────────────
# Prediction Function
# ─────────────────────────────────────────────
def predict(model, tensor):

    with torch.no_grad():

        logits = model(tensor)

        probs = torch.softmax(logits, dim=1)[0]

        pred_idx = probs.argmax().item()

    return {

        "prediction": CLASSES[pred_idx],

        "confidence": round(float(probs[pred_idx]) * 100, 2),

        "normal_prob": round(float(probs[0]) * 100, 2),

        "pneumonia_prob": round(float(probs[1]) * 100, 2),

    }


# ─────────────────────────────────────────────
# Response Schemas
# ─────────────────────────────────────────────
class PredictionResult(BaseModel):

    prediction: str

    confidence: float

    normal_prob: float

    pneumonia_prob: float

    model_name: str

    risk_level: str


class DualPredictionResponse(BaseModel):

    cnn: PredictionResult

    resnet: PredictionResult

    consensus: str

    message: str


# ─────────────────────────────────────────────
# Risk Level
# ─────────────────────────────────────────────
def risk_level(pneumonia_prob):

    if pneumonia_prob >= 80:
        return "HIGH"

    elif pneumonia_prob >= 50:
        return "MODERATE"

    else:
        return "LOW"


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.get("/")
async def root():

    return FileResponse("./static/index.html")


@app.post("/predict", response_model=DualPredictionResponse)
async def predict_image(file: UploadFile = File(...)):

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    contents = await file.read()

    if len(contents) > 5_000_000:
        raise HTTPException(status_code=400, detail="Image too large")

    try:

        image = Image.open(io.BytesIO(contents)).convert("RGB")

    except Exception as e:

        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

    # CNN prediction
    cnn_tensor = cnn_transform(image).unsqueeze(0).to(DEVICE)

    cnn_result = predict(cnn_model, cnn_tensor)

    # ResNet prediction
    resnet_tensor = resnet_transform(image).unsqueeze(0).to(DEVICE)

    resnet_result = predict(resnet_model, resnet_tensor)


    # consensus logic
    both_pneumonia = (

        cnn_result["prediction"] == "PNEUMONIA"

        and

        resnet_result["prediction"] == "PNEUMONIA"

    )

    either_pneumonia = (

        cnn_result["prediction"] == "PNEUMONIA"

        or

        resnet_result["prediction"] == "PNEUMONIA"

    )

    if both_pneumonia:

        consensus = "PNEUMONIA DETECTED"

        message = "⚠️ Both models indicate pneumonia. Immediate radiologist review recommended."

    elif either_pneumonia:

        consensus = "UNCERTAIN – REVIEW NEEDED"

        message = "🔍 Models disagree. Clinical judgment required."

    else:

        consensus = "NORMAL"

        message = "✅ Both models suggest a normal X-ray."


    return DualPredictionResponse(

        cnn=PredictionResult(

            model_name="Custom CNN",

            risk_level=risk_level(cnn_result["pneumonia_prob"]),

            **cnn_result

        ),

        resnet=PredictionResult(

            model_name="ResNet18",

            risk_level=risk_level(resnet_result["pneumonia_prob"]),

            **resnet_result

        ),

        consensus=consensus,

        message=message,

    )


# ─────────────────────────────────────────────
# Static Frontend
# ─────────────────────────────────────────────
app.mount("/static", StaticFiles(directory="static"), name="static")