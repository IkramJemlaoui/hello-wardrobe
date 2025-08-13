from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from PIL import Image
import torchvision.transforms as T
import io, torch

from src.infer import load_model, load_labels

app = FastAPI(title="Hello Wardrobe", version="0.2.0")

MODEL = load_model("cpu")
LABELS = load_labels()
PRE = T.Compose([
    T.Grayscale(1),
    T.Resize((28, 28)),
    T.ToTensor(),
    T.Normalize((0.5,), (0.5,))
])

class PredictOut(BaseModel):
    label: str
    index: int

@app.get("/health")
def health():
    return {"ok": True, "classes": len(LABELS)}

@app.post("/predict", response_model=PredictOut)
@torch.no_grad()
async def predict(file: UploadFile = File(...)):
    if file.content_type not in {"image/png","image/jpeg"}:
        raise HTTPException(415, "Only PNG/JPEG supported")
    try:
        raw = await file.read()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Invalid image")
    x = PRE(img).unsqueeze(0)             # [1,1,28,28]
    idx = int(MODEL(x).argmax(1).item())  # top-1
    return {"label": LABELS[idx], "index": idx}
