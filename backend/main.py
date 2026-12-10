"""FastAPI app exposing the trained XAI models. Run: python -m uvicorn main:app --reload --port 8000"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from xai_engine import ImageEngine, TabularEngine

engines = {}


@asynccontextmanager
async def lifespan(_app):
    # Load the trained .pkl / .pt artefacts once at startup (demo-mode fallback if absent)
    engines["tab"] = TabularEngine()
    engines["img"] = ImageEngine()
    yield


app = FastAPI(title="Explainable AI for Medical Diagnosis", version="2.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


class Patient(BaseModel):
    """Clinical inputs. Enter 0 for Glucose/BP/Skin/Insulin/BMI when NOT measured - it is median-imputed."""
    Pregnancies: int = Field(ge=0, le=20)
    Glucose: float = Field(ge=0, le=400, description="mg/dL (0 = not measured)")
    BloodPressure: float = Field(ge=0, le=200, description="diastolic mmHg (0 = not measured)")
    SkinThickness: float = Field(ge=0, le=100, description="mm (0 = not measured)")
    Insulin: float = Field(ge=0, le=900, description="mu U/ml (0 = not measured)")
    BMI: float = Field(ge=0, le=80, description="0 = not measured")
    DiabetesPedigreeFunction: float = Field(ge=0, le=3)
    Age: int = Field(ge=1, le=120)


@app.get("/api/v1/health")
async def health():
    t = engines["tab"]
    return {"status": "ok", "tabular_demo": t.demo_mode, "image_demo": engines["img"].demo_mode,
            "tabular_model": t.meta.get("model"), "tabular_test_metrics": t.metrics}


@app.post("/api/v1/predict/tabular")
async def predict_tabular(p: Patient):
    # SHAP/LIME are CPU-bound -> worker thread keeps the event loop free
    return await run_in_threadpool(engines["tab"].explain, p.model_dump())


@app.post("/api/v1/predict/image")
async def predict_image(file: UploadFile = File(...)):
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(415, "Upload a PNG/JPEG image.")
    data = await file.read()
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(413, "Image larger than 10 MB.")
    try:
        return await run_in_threadpool(engines["img"].explain, data)
    except OSError:
        raise HTTPException(400, "Could not decode image.")
