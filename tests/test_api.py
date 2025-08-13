from fastapi.testclient import TestClient
from src.app import app
from PIL import Image
import io

client = TestClient(app)

def make_dummy_png(size=(28, 28), color=200):
    img = Image.new("L", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["classes"] == 10

def test_predict_png():
    f = make_dummy_png()
    r = client.post("/predict", files={"file": ("dummy.png", f, "image/png")})
    assert r.status_code == 200
    data = r.json()
    assert "label" in data
    assert 0 <= data["index"] < 10
