from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="AetherOps API", description="MLOps Virtual Laboratory API")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # For dev purposes
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "AetherOps API is running"}

@app.get("/health")
def health_check():
    return {"status": "ok"}

from schemas import ExperimentRequest, ExperimentResponse
from ml_core import run_experiment

@app.post("/api/experiment", response_model=ExperimentResponse)
def run_ml_experiment(req: ExperimentRequest):
    return run_experiment(req)

