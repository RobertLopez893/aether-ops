from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class DatasetRequest(BaseModel):
    problem_type: str = Field(..., description="regression, classification, clustering, dim_reduction")
    n_samples: int = 1000
    n_features: int = 10
    test_size: float = 0.2
    balance: bool = False
    
    # Specifics
    n_classes: Optional[int] = 2  # for classification
    n_clusters: Optional[int] = 3 # for clustering
    noise: Optional[float] = 0.1  # for regression and clustering
    n_informative: Optional[int] = 10 # for regression

class ModelConfig(BaseModel):
    id: str
    name: str
    params: Dict[str, Any] = {}

class ExperimentRequest(BaseModel):
    dataset_config: DatasetRequest
    models: List[ModelConfig]

class ModelResult(BaseModel):
    model_id: str
    model_name: str
    metrics: Dict[str, float]
    execution_time: float
    
class ExperimentResponse(BaseModel):
    problem_type: str
    dataset_info: Dict[str, Any]
    leaderboard: List[ModelResult]
