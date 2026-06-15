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
from ml_core import run_experiment, run_experiment_stream
from fastapi.responses import StreamingResponse

@app.post("/api/experiment", response_model=ExperimentResponse)
def run_ml_experiment(req: ExperimentRequest):
    return run_experiment(req)

@app.post("/api/experiment_stream")
async def run_ml_experiment_stream(req: ExperimentRequest):
    return StreamingResponse(run_experiment_stream(req), media_type="text/event-stream")

