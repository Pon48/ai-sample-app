from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from model import SentimentModel

ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model once on startup
    ml_models["sentiment"] = SentimentModel("weights/sentiment_v1.onnx")
    yield
    # Clean up on shutdown
    ml_models.clear()

app = FastAPI(lifespan=lifespan)

# Allow frontend browser requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict this to your frontend domain in production
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    text: str

@app.post("/predict")
async def predict(request: PredictRequest):
    model = ml_models["sentiment"]
    prediction = model.predict(request.text)
    return {"status": "ok", "result": prediction}
