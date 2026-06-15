import React, { useState, useEffect } from 'react';
import './index.css';

const API_URL = 'http://localhost:8000/api';

const MODELS_BY_PROBLEM = {
  regression: ['Linear Regression', 'Random Forest Regressor', 'SVR'],
  classification: ['Logistic Regression', 'Random Forest Classifier', 'SVC'],
  clustering: ['K-Means', 'DBSCAN', 'Agglomerative Clustering'],
  dim_reduction: ['PCA', 't-SNE', 'Truncated SVD']
};

function App() {
  const [theme, setTheme] = useState('dark');
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);

  // Form State
  const [problemType, setProblemType] = useState('classification');
  const [nParams, setNParams] = useState({ n_samples: 1000, n_features: 10, test_size: 0.2, balance: true });
  const [selectedModels, setSelectedModels] = useState([]);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  const toggleTheme = () => {
    setTheme(theme === 'light' ? 'dark' : 'light');
  };

  const handleProblemChange = (e) => {
    setProblemType(e.target.value);
    setSelectedModels([]);
    setResults(null);
  };

  const addModelInstance = (modelName) => {
    setSelectedModels([...selectedModels, { id: Math.random().toString(36).substr(2, 9), name: modelName, params: {} }]);
  };

  const removeModelInstance = (id) => {
    setSelectedModels(selectedModels.filter(m => m.id !== id));
  };

  const runExperiment = async () => {
    if (selectedModels.length === 0) {
      alert("Please select at least one model.");
      return;
    }
    
    setLoading(true);
    try {
      const payload = {
        dataset_config: {
          problem_type: problemType,
          n_samples: Number(nParams.n_samples),
          n_features: Number(nParams.n_features),
          test_size: Number(nParams.test_size),
          balance: nParams.balance,
          n_classes: 2, // simplified for now
          n_clusters: 3,
          noise: 0.1
        },
        models: selectedModels
      };

      const response = await fetch(`${API_URL}/experiment`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      
      const data = await response.json();
      setResults(data);
    } catch (error) {
      console.error("Error running experiment:", error);
      alert("Failed to connect to the backend.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-container">
      <header className="app-header">
        <div>
          <h1>AetherOps</h1>
          <p>Virtual MLOps Laboratory</p>
        </div>
        <button className="theme-toggle" onClick={toggleTheme} aria-label="Toggle Theme">
          {theme === 'light' ? '🌙' : '☀️'}
        </button>
      </header>

      <div className="dashboard-grid">
        <aside className="glass-panel configuration-panel">
          <h2>Configuration</h2>
          
          <div className="form-group">
            <label>Problem Type</label>
            <select value={problemType} onChange={handleProblemChange}>
              <option value="classification">Classification</option>
              <option value="regression">Regression</option>
              <option value="clustering">Clustering</option>
              <option value="dim_reduction">Dimensionality Reduction</option>
            </select>
          </div>

          <h3>Dataset Parameters</h3>
          <div className="form-group">
            <label>Number of Samples</label>
            <input type="number" value={nParams.n_samples} onChange={e => setNParams({...nParams, n_samples: e.target.value})} />
          </div>
          <div className="form-group">
            <label>Number of Features</label>
            <input type="number" value={nParams.n_features} onChange={e => setNParams({...nParams, n_features: e.target.value})} />
          </div>
          <div className="form-group">
            <label>Test Split Size (0 - 1)</label>
            <input type="number" step="0.1" value={nParams.test_size} onChange={e => setNParams({...nParams, test_size: e.target.value})} />
          </div>

          <h3>Model Selection</h3>
          <div className="form-group">
            <p style={{fontSize: '0.9rem', marginBottom: '0.5rem'}}>Available Models:</p>
            <div style={{display: 'flex', flexWrap: 'wrap', gap: '0.5rem'}}>
              {MODELS_BY_PROBLEM[problemType].map(m => (
                <button key={m} className="btn btn-outline" style={{padding: '0.4rem 0.8rem', fontSize: '0.85rem'}} onClick={() => addModelInstance(m)}>
                  + {m}
                </button>
              ))}
            </div>
          </div>

          {selectedModels.length > 0 && (
            <div style={{marginTop: '1rem'}}>
              <h4>Selected Instances:</h4>
              {selectedModels.map(m => (
                <div key={m.id} className="model-card flex-row" style={{justifyContent: 'space-between', marginTop: '0.5rem'}}>
                  <span>{m.name}</span>
                  <button className="btn btn-outline" style={{padding: '0.2rem 0.5rem', color: 'var(--danger)', borderColor: 'var(--danger)'}} onClick={() => removeModelInstance(m.id)}>X</button>
                </div>
              ))}
              <button className="btn btn-primary" style={{width: '100%', marginTop: '1.5rem'}} onClick={runExperiment} disabled={loading}>
                {loading ? 'Running Experiment...' : 'Run Experiment'}
              </button>
            </div>
          )}
        </aside>

        <main className="glass-panel results-panel">
          <h2>Leaderboard {results && `- ${results.problem_type.toUpperCase()}`}</h2>
          
          {!results && !loading && (
            <div style={{textAlign: 'center', padding: '3rem', color: 'var(--text-muted)'}}>
              Configure your dataset and models, then run an experiment to see results here.
            </div>
          )}

          {loading && (
            <div style={{textAlign: 'center', padding: '3rem'}}>
              <div style={{fontSize: '2rem', animation: 'spin 2s linear infinite'}}>⚙️</div>
              <p style={{marginTop: '1rem'}}>Training models and evaluating performance...</p>
            </div>
          )}

          {results && (
            <div>
              <div style={{display: 'flex', gap: '2rem', marginBottom: '2rem', padding: '1rem', background: 'var(--secondary-blue)', borderRadius: '8px'}}>
                <div>
                  <strong>Samples:</strong> {results.dataset_info.samples}
                </div>
                <div>
                  <strong>Features:</strong> {results.dataset_info.features}
                </div>
              </div>

              <table className="leaderboard-table">
                <thead>
                  <tr>
                    <th>Rank</th>
                    <th>Model</th>
                    <th>Metric Score</th>
                    <th>Execution Time (s)</th>
                  </tr>
                </thead>
                <tbody>
                  {results.leaderboard.map((row, index) => {
                    // Determine which metric to show
                    let mainMetric = '';
                    let mainValue = 0;
                    if (row.metrics.accuracy !== undefined) { mainMetric = 'Accuracy'; mainValue = row.metrics.accuracy; }
                    else if (row.metrics.mse !== undefined) { mainMetric = 'MSE'; mainValue = row.metrics.mse; }
                    else if (row.metrics.silhouette !== undefined) { mainMetric = 'Silhouette'; mainValue = row.metrics.silhouette; }
                    else if (row.metrics.explained_variance !== undefined) { mainMetric = 'Expl. Variance'; mainValue = row.metrics.explained_variance; }

                    return (
                      <tr key={row.model_id}>
                        <td>#{index + 1}</td>
                        <td>{row.model_name}</td>
                        <td><strong>{mainValue.toFixed(4)}</strong> <span style={{fontSize: '0.8rem', color: 'var(--text-muted)'}}>({mainMetric})</span></td>
                        <td>{row.execution_time.toFixed(4)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
