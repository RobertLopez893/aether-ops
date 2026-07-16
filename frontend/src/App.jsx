import React, { useState, useEffect } from 'react';
import './index.css';

const API_URL = 'http://localhost:8000/api';

const MODELS_BY_PROBLEM = {
  regression: [
    'Linear Regression', 'Ridge', 'Lasso', 'ElasticNet', 'SVR', 
    'KNeighbors Regressor', 'Decision Tree Regressor', 'Random Forest Regressor', 
    'Gradient Boosting Regressor', 'Hist Gradient Boosting Regressor', 'MLP Regressor'
  ],
  classification: ['Logistic Regression', 'Random Forest Classifier', 'SVC'],
  clustering: ['K-Means', 'DBSCAN', 'Agglomerative Clustering'],
  dim_reduction: ['PCA', 't-SNE', 'Truncated SVD']
};

const MODEL_PARAMS_CONFIG = {
  'Linear Regression': { fit_intercept: { type: 'select', default: 'true', options: ['true', 'false'] } },
  'Ridge': { alpha: { type: 'number', default: 1.0 }, solver: { type: 'select', default: 'auto', options: ['auto', 'svd', 'cholesky', 'sag', 'saga'] } },
  'Lasso': { alpha: { type: 'number', default: 1.0 }, max_iter: { type: 'number', default: 1000 } },
  'ElasticNet': { alpha: { type: 'number', default: 1.0 }, l1_ratio: { type: 'number', default: 0.5 } },
  'SVR': { kernel: { type: 'select', default: 'rbf', options: ['linear', 'poly', 'rbf', 'sigmoid'] }, C: { type: 'number', default: 1.0 }, epsilon: { type: 'number', default: 0.1 } },
  'KNeighbors Regressor': { n_neighbors: { type: 'number', default: 5 }, weights: { type: 'select', default: 'uniform', options: ['uniform', 'distance'] }, metric: { type: 'select', default: 'minkowski', options: ['minkowski', 'euclidean', 'manhattan'] } },
  'Decision Tree Regressor': { max_depth: { type: 'number', default: '' }, min_samples_split: { type: 'number', default: 2 }, min_samples_leaf: { type: 'number', default: 1 } },
  'Random Forest Regressor': { n_estimators: { type: 'number', default: 100 }, max_depth: { type: 'number', default: '' }, bootstrap: { type: 'select', default: 'true', options: ['true', 'false'] } },
  'Gradient Boosting Regressor': { n_estimators: { type: 'number', default: 100 }, learning_rate: { type: 'number', default: 0.1 }, subsample: { type: 'number', default: 1.0 } },
  'Hist Gradient Boosting Regressor': { max_iter: { type: 'number', default: 100 }, learning_rate: { type: 'number', default: 0.1 }, max_leaf_nodes: { type: 'number', default: 31 } },
  'MLP Regressor': { hidden_layer_sizes: { type: 'text', default: '100', placeholder: 'e.g. 100,50' }, activation: { type: 'select', default: 'relu', options: ['identity', 'logistic', 'tanh', 'relu'] }, solver: { type: 'select', default: 'adam', options: ['lbfgs', 'sgd', 'adam'] }, alpha: { type: 'number', default: 0.0001 }, learning_rate_init: { type: 'number', default: 0.001 } }
};

function App() {
  const [theme, setTheme] = useState('dark');
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [modalData, setModalData] = useState(null); // { modelName: '', params: {} }

  // Form State
  const [problemType, setProblemType] = useState('regression');
  const [nParams, setNParams] = useState({ n_samples: 1000, n_features: 10, test_size: 0.2, n_informative: 5, noise: 0.1, balance: true });
  const [selectedModels, setSelectedModels] = useState([]);

  useEffect(() => { 
    document.documentElement.setAttribute('data-theme', theme); 
    if (window.particlesJS) {
      window.particlesJS("particles-js", {
        "particles": {
          "number": { "value": 70, "density": { "enable": true, "value_area": 900 } },
          "color": { "value": theme === 'dark' ? "#38bdf8" : "#0284c7" },
          "shape": { "type": "circle" },
          "opacity": { "value": 0.4, "random": false },
          "size": { "value": 3, "random": true },
          "line_linked": {
            "enable": true,
            "distance": 150,
            "color": theme === 'dark' ? "#818cf8" : "#0369a1",
            "opacity": 0.3,
            "width": 1
          },
          "move": { "enable": true, "speed": 1.5, "direction": "none", "random": true, "out_mode": "out" }
        },
        "interactivity": {
          "detect_on": "window",
          "events": { "onhover": { "enable": true, "mode": "grab" }, "onclick": { "enable": true, "mode": "push" }, "resize": true },
          "modes": { "grab": { "distance": 180, "line_linked": { "opacity": 0.8 } }, "push": { "particles_nb": 4 } }
        },
        "retina_detect": true
      });
    }
  }, [theme]);
  const toggleTheme = () => setTheme(theme === 'light' ? 'dark' : 'light');

  const handleProblemChange = (e) => {
    setProblemType(e.target.value);
    setSelectedModels([]);
    setResults(null);
  };

  const addModelInstance = (modelName) => {
    const config = MODEL_PARAMS_CONFIG[modelName];
    const initialParams = {};
    if (config) {
      Object.keys(config).forEach(k => { initialParams[k] = config[k].default; });
    }
    setSelectedModels([...selectedModels, { id: Math.random().toString(36).substr(2, 9), name: modelName, params: initialParams, expanded: true }]);
  };

  const updateModelParam = (id, paramName, value) => {
    setSelectedModels(selectedModels.map(m => m.id === id ? { ...m, params: { ...m.params, [paramName]: value } } : m));
  };

  const toggleModelExpand = (id) => {
    setSelectedModels(selectedModels.map(m => m.id === id ? { ...m, expanded: !m.expanded } : m));
  }
  const removeModelInstance = (id) => setSelectedModels(selectedModels.filter(m => m.id !== id));

  const runExperimentStream = async () => {
    if (selectedModels.length === 0) {
      alert("Please select at least one model."); return;
    }
    
    setLoading(true);
    setResults({ problem_type: problemType, dataset_info: null, leaderboard: [] });
    
    try {
      const processedModels = selectedModels.map(m => {
        let parsedParams = {};
        Object.keys(m.params).forEach(k => {
          let val = m.params[k];
          if (val === 'true') val = true;
          else if (val === 'false') val = false;
          else if (val === '' || val === null) return; 
          else if (MODEL_PARAMS_CONFIG[m.name]?.[k]?.type === 'number') val = Number(val);
          parsedParams[k] = val;
        });
        return { ...m, params: parsedParams };
      });

      const payload = {
        dataset_config: { problem_type: problemType, n_samples: Number(nParams.n_samples), n_features: Number(nParams.n_features), test_size: Number(nParams.test_size), balance: nParams.balance, n_informative: Number(nParams.n_informative), noise: Number(nParams.noise), n_classes: 2, n_clusters: 3 },
        models: processedModels
      };

      const response = await fetch(`${API_URL}/experiment_stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      
      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      
      let currentResults = { problem_type: problemType, dataset_info: null, leaderboard: [] };

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        
        const chunk = decoder.decode(value, {stream: true});
        const lines = chunk.split('\n').filter(Boolean);
        
        for (let line of lines) {
          try {
            const msg = JSON.parse(line);
            if (msg.type === 'dataset_info') {
              currentResults.dataset_info = msg.data;
              setResults({ ...currentResults });
            } else if (msg.type === 'model_result') {
              currentResults.leaderboard.push(msg.data);
              
              // Sort dynamically
              if (problemType === "classification") currentResults.leaderboard.sort((a,b) => (b.metrics.accuracy || 0) - (a.metrics.accuracy || 0));
              else if (problemType === "regression") currentResults.leaderboard.sort((a,b) => (a.metrics.mse !== undefined ? a.metrics.mse : Infinity) - (b.metrics.mse !== undefined ? b.metrics.mse : Infinity));
              else if (problemType === "clustering") currentResults.leaderboard.sort((a,b) => (b.metrics.silhouette || -1) - (a.metrics.silhouette || -1));
              else if (problemType === "dim_reduction") currentResults.leaderboard.sort((a,b) => (b.metrics.explained_variance || 0) - (a.metrics.explained_variance || 0));
              
              setResults({ ...currentResults });
            } else if (msg.type === 'error') {
              console.error("Backend Error:", msg.data);
            }
          } catch (e) {
            console.error("JSON parse error:", e, line);
          }
        }
      }
    } catch (error) {
      console.error("Error streaming:", error);
      alert("Failed to connect to backend.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
    <div id="particles-js" style={{position: 'fixed', top: 0, left: 0, width: '100%', height: '100%', zIndex: -1}}></div>
    <div className="app-container">
      {modalData && (
        <div className="modal-overlay" onClick={() => setModalData(null)}>
          <div className="modal-content" onClick={e => e.stopPropagation()}>
            <button className="modal-close" onClick={() => setModalData(null)}>✕</button>
            <h3 style={{marginTop: 0, color: 'var(--primary-blue)'}}>{modalData.modelName}</h3>
            <p style={{marginBottom: '1.5rem', fontSize: '0.9rem'}}>Hyperparameters used for this instance:</p>
            {Object.keys(modalData.params).length === 0 ? (
              <p style={{fontStyle: 'italic', color: 'var(--text-muted)'}}>No specific parameters (defaults used).</p>
            ) : (
              <div>
                {Object.entries(modalData.params).map(([k, v]) => (
                  <div key={k} className="param-item">
                    <span className="param-key">{k}</span>
                    <span className="param-val">{v.toString()}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      <header className="app-header">
        <h1>
          <img src="/favicon.svg" alt="Logo" width="48" height="48" />
          AetherOps
        </h1>
        <p className="subtitle">Virtual MLOps Laboratory</p>
        <button className="theme-toggle" onClick={toggleTheme} aria-label="Toggle Theme">
          {theme === 'light' ? '🌙' : '☀️'}
        </button>
      </header>

      <div className="dashboard-grid">
        <aside className="glass-panel configuration-panel">
          <h2><span style={{color: 'var(--primary-blue)'}}>⚙️</span> Configuration</h2>
          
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
          <div className="form-group" style={{display: 'flex', gap: '1rem'}}>
            <div style={{flex: 1}}><label>Samples</label><input type="number" value={nParams.n_samples} onChange={e => setNParams({...nParams, n_samples: e.target.value})} /></div>
            <div style={{flex: 1}}><label>Features</label><input type="number" value={nParams.n_features} onChange={e => setNParams({...nParams, n_features: e.target.value})} /></div>
          </div>
          <div className="form-group"><label>Test Split Size (0 - 1)</label><input type="number" step="0.1" value={nParams.test_size} onChange={e => setNParams({...nParams, test_size: e.target.value})} /></div>

          {problemType === 'regression' && (
            <div className="form-group" style={{display: 'flex', gap: '1rem'}}>
              <div style={{flex: 1}}><label>Informative Features</label><input type="number" value={nParams.n_informative} onChange={e => setNParams({...nParams, n_informative: e.target.value})} /></div>
              <div style={{flex: 1}}><label>Noise (Std Dev)</label><input type="number" step="0.1" value={nParams.noise} onChange={e => setNParams({...nParams, noise: e.target.value})} /></div>
            </div>
          )}

          <h3>Model Selection</h3>
          <div className="form-group">
            <p style={{fontSize: '0.95rem', marginBottom: '0.8rem', fontWeight: 600}}>Available Models:</p>
            <div style={{display: 'flex', flexWrap: 'wrap', gap: '0.5rem'}}>
              {MODELS_BY_PROBLEM[problemType].map(m => (
                <button key={m} className="btn btn-outline" style={{padding: '0.4rem 0.8rem', fontSize: '0.8rem'}} onClick={() => addModelInstance(m)}>+ {m}</button>
              ))}
            </div>
          </div>

          {selectedModels.length > 0 && (
            <div style={{marginTop: '2rem'}}>
              <h4 style={{marginBottom: '1rem', color: 'var(--text-color)', fontSize: '1.1rem'}}>Selected Instances:</h4>
              {selectedModels.map((m, idx) => {
                const config = MODEL_PARAMS_CONFIG[m.name];
                return (
                  <div key={m.id} style={{border: '2px solid var(--border-color)', borderRadius: '12px', marginBottom: '1rem', background: 'var(--card-bg)', animation: `slideInRight 0.4s ease-out backwards`, animationDelay: `${idx * 0.1}s`}}>
                    <div style={{padding: '0.8rem 1rem', display: 'flex', justifyContent: 'space-between', alignItems: 'center', cursor: config ? 'pointer' : 'default'}} onClick={() => config && toggleModelExpand(m.id)}>
                      <div style={{fontWeight: 600, display: 'flex', alignItems: 'center', gap: '0.5rem'}}>
                        {config && <span style={{fontSize: '0.8rem', color: 'var(--primary-blue)'}}>{m.expanded ? '▼' : '▶'}</span>}
                        {m.name}
                      </div>
                      <button className="btn btn-danger" onClick={(e) => { e.stopPropagation(); removeModelInstance(m.id); }}>✕</button>
                    </div>
                    {config && m.expanded && (
                      <div style={{padding: '1rem', borderTop: '1px solid var(--border-color)', background: 'var(--secondary-blue)', borderBottomLeftRadius: '10px', borderBottomRightRadius: '10px'}} onClick={e => e.stopPropagation()}>
                        <div style={{display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.8rem'}}>
                          {Object.keys(config).map(paramKey => {
                            const pConfig = config[paramKey];
                            return (
                              <div key={paramKey}>
                                <label style={{display: 'block', fontSize: '0.75rem', fontWeight: 600, marginBottom: '0.2rem', textTransform: 'uppercase'}}>{paramKey}</label>
                                {pConfig.type === 'select' ? (
                                  <select style={{padding: '0.4rem', fontSize: '0.85rem', borderRadius: '6px'}} value={m.params[paramKey]} onChange={(e) => updateModelParam(m.id, paramKey, e.target.value)}>
                                    {pConfig.options.map(opt => <option key={opt} value={opt}>{opt}</option>)}
                                  </select>
                                ) : (
                                  <input type={pConfig.type} placeholder={pConfig.placeholder || ''} style={{padding: '0.4rem', fontSize: '0.85rem', borderRadius: '6px'}} step={pConfig.type === 'number' ? "any" : undefined} value={m.params[paramKey]} onChange={(e) => updateModelParam(m.id, paramKey, e.target.value)} />
                                )}
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </div>
                )
              })}
              <button className="btn btn-primary" style={{width: '100%', marginTop: '2rem', padding: '1rem'}} onClick={runExperimentStream} disabled={loading}>
                {loading ? 'Streaming Results...' : '🚀 Run Experiment'}
              </button>
            </div>
          )}
        </aside>

        <main className="glass-panel results-panel">
          <h2><span style={{color: 'var(--primary-blue)'}}>🏆</span> Leaderboard {results && <span style={{opacity: 0.7, marginLeft: '0.5rem'}}> | {results.problem_type.replace('_', ' ').toUpperCase()}</span>}</h2>
          
          {!results && !loading && (
            <div style={{textAlign: 'center', padding: '5rem 2rem', color: 'var(--text-muted)'}}>
              <div style={{fontSize: '4rem', opacity: 0.2, marginBottom: '1rem'}}>📊</div>
              <p style={{fontSize: '1.2rem', fontWeight: 500}}>Configure your dataset and models,<br/>then run an experiment to see results here.</p>
            </div>
          )}

          {results && results.dataset_info && (
            <div style={{animation: 'fadeIn 0.5s ease-out'}}>
              <div className="dataset-stats">
                <div className="stat-item"><span className="stat-value">{results.dataset_info.samples}</span><span className="stat-label">Samples</span></div>
                <div className="stat-item"><span className="stat-value">{results.dataset_info.features}</span><span className="stat-label">Features</span></div>
              </div>

              {loading && (
                 <div className="loading-container" style={{padding: '1rem 0'}}>
                   <span className="loading-icon" style={{fontSize: '2rem', marginBottom: '0.5rem'}}>⚛️</span>
                   <p style={{margin: 0, fontWeight: 600, color: 'var(--primary-blue)'}}>Models training concurrently...</p>
                 </div>
              )}

              {results.leaderboard.length > 0 ? (
                <table className="leaderboard-table">
                  <thead>
                    <tr>
                      <th>Rank</th>
                      <th>Model</th>
                      <th>Params</th>
                      <th>Metric Score</th>
                      <th>Time (s)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {results.leaderboard.map((row, index) => {
                      let mainMetric = ''; let mainValue = 0;
                      if (row.metrics.accuracy !== undefined) { mainMetric = 'Accuracy'; mainValue = row.metrics.accuracy; }
                      else if (row.metrics.mse !== undefined) { mainMetric = 'MSE'; mainValue = row.metrics.mse; }
                      else if (row.metrics.silhouette !== undefined) { mainMetric = 'Silhouette'; mainValue = row.metrics.silhouette; }
                      else if (row.metrics.explained_variance !== undefined) { mainMetric = 'Variance'; mainValue = row.metrics.explained_variance; }

                      return (
                        <tr key={row.model_id} className="table-row">
                          <td>#{index + 1}</td>
                          <td style={{fontWeight: 600}}>{row.model_name}</td>
                          <td>
                             <button className="btn-icon" title="View Parameters" onClick={() => setModalData({modelName: row.model_name, params: row.params})}>i</button>
                          </td>
                          <td>
                            <span className="highlight-metric">{mainValue.toFixed(4)}</span>
                            <span className="metric-label">({mainMetric})</span>
                          </td>
                          <td style={{color: 'var(--text-muted)', fontWeight: 500}}>{row.execution_time.toFixed(4)}s</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              ) : (
                !loading && <p style={{textAlign: 'center', marginTop: '2rem'}}>No results yet.</p>
              )}
            </div>
          )}
        </main>
      </div>

      <footer className="app-footer">
        <p>Built with ❤️ by <a href="#" target="_blank" rel="noopener noreferrer">Robert Lopez</a></p>
        <p style={{fontSize: '0.8rem', opacity: 0.7}}>AetherOps - MLOps Virtual Laboratory</p>
      </footer>
    </div>
    </>
  );
}

export default App;
