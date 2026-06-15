import time
import numpy as np
from sklearn.datasets import make_classification, make_regression, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score, silhouette_score
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import TSNE

# Models
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering

def generate_dataset(config):
    X, y = None, None
    if config.problem_type == "classification":
        weights = None
        if config.balance == False:
             # Just an example of unbalance, 90% class 0, 10% class 1 if 2 classes
             if config.n_classes == 2:
                 weights = [0.9, 0.1]
        
        X, y = make_classification(
            n_samples=config.n_samples,
            n_features=config.n_features,
            n_classes=config.n_classes,
            weights=weights,
            random_state=42
        )
    elif config.problem_type == "regression":
        X, y = make_regression(
            n_samples=config.n_samples,
            n_features=config.n_features,
            noise=config.noise,
            random_state=42
        )
    elif config.problem_type == "clustering":
        X, y = make_blobs(
            n_samples=config.n_samples,
            n_features=config.n_features,
            centers=config.n_clusters,
            cluster_std=config.noise,
            random_state=42
        )
    elif config.problem_type == "dim_reduction":
        # Usually unsupervised, just use blobs to have some structure
        X, y = make_blobs(
            n_samples=config.n_samples,
            n_features=config.n_features,
            centers=config.n_clusters if config.n_clusters else 3,
            random_state=42
        )
    
    return X, y

def get_model_instance(problem_type, model_name, params):
    # Regression
    if model_name == "Linear Regression": return LinearRegression(**params)
    if model_name == "Random Forest Regressor": return RandomForestRegressor(random_state=42, **params)
    if model_name == "SVR": return SVR(**params)
    
    # Classification
    if model_name == "Logistic Regression": return LogisticRegression(random_state=42, **params)
    if model_name == "Random Forest Classifier": return RandomForestClassifier(random_state=42, **params)
    if model_name == "SVC": return SVC(random_state=42, **params)
    
    # Clustering
    if model_name == "K-Means": return KMeans(random_state=42, **params)
    if model_name == "DBSCAN": return DBSCAN(**params)
    if model_name == "Agglomerative Clustering": return AgglomerativeClustering(**params)
    
    # Dim Reduction
    if model_name == "PCA": return PCA(**params)
    if model_name == "t-SNE": return TSNE(random_state=42, **params)
    if model_name == "Truncated SVD": return TruncatedSVD(random_state=42, **params)
    
    raise ValueError(f"Unknown model {model_name} for {problem_type}")

def run_experiment(req):
    X, y = generate_dataset(req.dataset_config)
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=req.dataset_config.test_size, random_state=42)
    
    results = []
    
    for m in req.models:
        model = get_model_instance(req.dataset_config.problem_type, m.name, m.params)
        
        start_time = time.time()
        metrics = {}
        
        if req.dataset_config.problem_type in ["classification", "regression"]:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            
            if req.dataset_config.problem_type == "classification":
                metrics['accuracy'] = accuracy_score(y_test, preds)
                metrics['f1'] = f1_score(y_test, preds, average='weighted')
            else:
                metrics['mse'] = mean_squared_error(y_test, preds)
                metrics['r2'] = r2_score(y_test, preds)
                
        elif req.dataset_config.problem_type == "clustering":
            # Unsupervised, predict or fit_predict on full dataset
            if m.name == "Agglomerative Clustering" or m.name == "DBSCAN":
                preds = model.fit_predict(X)
            else:
                model.fit(X)
                preds = model.predict(X)
                
            # Need more than 1 cluster for silhouette
            if len(set(preds)) > 1:
                metrics['silhouette'] = silhouette_score(X, preds)
            else:
                metrics['silhouette'] = -1.0 # Invalid
                
        elif req.dataset_config.problem_type == "dim_reduction":
            if m.name == "t-SNE":
                X_trans = model.fit_transform(X)
                metrics['components_used'] = X_trans.shape[1]
            else:
                model.fit(X)
                metrics['explained_variance'] = float(np.sum(model.explained_variance_ratio_)) if hasattr(model, 'explained_variance_ratio_') else 0.0

        exec_time = time.time() - start_time
        
        results.append({
            "model_id": m.id,
            "model_name": m.name,
            "metrics": metrics,
            "execution_time": exec_time
        })
        
    # Sort leaderboard
    if req.dataset_config.problem_type == "classification":
        results.sort(key=lambda x: x['metrics'].get('accuracy', 0), reverse=True)
    elif req.dataset_config.problem_type == "regression":
        results.sort(key=lambda x: x['metrics'].get('mse', float('inf')))
    elif req.dataset_config.problem_type == "clustering":
        results.sort(key=lambda x: x['metrics'].get('silhouette', -1.0), reverse=True)
    elif req.dataset_config.problem_type == "dim_reduction":
        results.sort(key=lambda x: x['metrics'].get('explained_variance', 0), reverse=True)

    return {
        "problem_type": req.dataset_config.problem_type,
        "dataset_info": {
            "samples": X.shape[0],
            "features": X.shape[1]
        },
        "leaderboard": results
    }
