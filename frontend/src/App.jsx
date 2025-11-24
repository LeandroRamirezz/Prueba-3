import { useState, useEffect } from 'react'
import axios from 'axios'
import './App.css'

// Variables de entorno para Vite
const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:5000/api'

function App() {
  // Estados
  const [activeTab, setActiveTab] = useState('classification')
  const [models, setModels] = useState({ classification: [], segmentation: [] })
  const [selectedModel, setSelectedModel] = useState('')
  const [selectedFile, setSelectedFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [confidence, setConfidence] = useState(0.25)
  const [history, setHistory] = useState([])
  const [stats, setStats] = useState(null)

  // Cargar modelos al inicio
  useEffect(() => {
    loadModels()
    loadHistory()
    loadStats()
  }, [])

  // Cargar modelos disponibles
  const loadModels = async () => {
    try {
      console.log('Cargando modelos desde:', `${API_URL}/models`)
      const response = await axios.get(`${API_URL}/models`)
      console.log('Modelos recibidos:', response.data)
      
      setModels({
        classification: response.data.classification_models || [],
        segmentation: response.data.segmentation_models || []
      })
      
      // Establecer modelo por defecto
      if (response.data.classification_models && response.data.classification_models.length > 0) {
        const defaultModel = response.data.classification_models[0].name
        console.log('Modelo por defecto:', defaultModel)
        setSelectedModel(defaultModel)
      }
    } catch (err) {
      console.error('Error loading models:', err)
      setError('No se pudieron cargar los modelos. Verifica que el backend esté corriendo.')
    }
  }

  // Cargar historial
  const loadHistory = async () => {
    try {
      const response = await axios.get(`${API_URL}/predictions?limit=10`)
      setHistory(response.data.predictions || [])
    } catch (err) {
      console.error('Error loading history:', err)
    }
  }

  // Cargar estadísticas
  const loadStats = async () => {
    try {
      const response = await axios.get(`${API_URL}/stats`)
      setStats(response.data)
    } catch (err) {
      console.error('Error loading stats:', err)
    }
  }

  // Manejar selección de archivo
  const handleFileSelect = (e) => {
    const file = e.target.files[0]
    if (file) {
      console.log('Archivo seleccionado:', file.name)
      setSelectedFile(file)
      setPreviewUrl(URL.createObjectURL(file))
      setResult(null)
      setError(null)
    }
  }

  // Manejar cambio de modelo
  const handleModelChange = (e) => {
    const newModel = e.target.value
    console.log('Modelo seleccionado:', newModel)
    setSelectedModel(newModel)
  }

  // Clasificar imagen
  const handleClassification = async () => {
    if (!selectedFile) {
      setError('Por favor selecciona una imagen')
      return
    }
    
    if (!selectedModel) {
      setError('Por favor selecciona un modelo')
      return
    }

    console.log('Clasificando con modelo:', selectedModel)
    setLoading(true)
    setError(null)
    setResult(null)

    const formData = new FormData()
    formData.append('file', selectedFile)
    formData.append('model', selectedModel)
    formData.append('top_k', 3)

    try {
      const response = await axios.post(`${API_URL}/classify`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })
      
      console.log('Resultado:', response.data)
      setResult(response.data)
      loadHistory()
      loadStats()
    } catch (err) {
      console.error('Classification error:', err)
      setError(err.response?.data?.error || 'Error al clasificar la imagen')
    } finally {
      setLoading(false)
    }
  }

  // Segmentar imagen
  const handleSegmentation = async () => {
    if (!selectedFile) {
      setError('Por favor selecciona una imagen')
      return
    }

    console.log('Segmentando con confianza:', confidence)
    setLoading(true)
    setError(null)
    setResult(null)

    const formData = new FormData()
    formData.append('file', selectedFile)
    formData.append('conf', confidence)

    try {
      const response = await axios.post(`${API_URL}/segment`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })
      
      console.log('Resultado segmentación:', response.data)
      setResult(response.data)
      loadHistory()
      loadStats()
    } catch (err) {
      console.error('Segmentation error:', err)
      setError(err.response?.data?.error || 'Error al segmentar la imagen')
    } finally {
      setLoading(false)
    }
  }

  // Comparar modelos
  const handleCompare = async () => {
    if (!selectedFile) {
      setError('Por favor selecciona una imagen')
      return
    }

    console.log('Comparando todos los modelos')
    setLoading(true)
    setError(null)
    setResult(null)

    const formData = new FormData()
    formData.append('file', selectedFile)
    formData.append('top_k', 3)

    try {
      const response = await axios.post(`${API_URL}/compare`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })
      
      console.log('Comparación:', response.data)
      setResult(response.data)
      loadHistory()
      loadStats()
    } catch (err) {
      console.error('Comparison error:', err)
      setError(err.response?.data?.error || 'Error al comparar modelos')
    } finally {
      setLoading(false)
    }
  }

  // Limpiar selección
  const clearSelection = () => {
    setSelectedFile(null)
    setPreviewUrl(null)
    setResult(null)
    setError(null)
  }

  return (
    <div className="app">
      {/* Header */}
      <header className="app-header">
        <h1>🍅 Clasificador de Tomates</h1>
        <p>Sistema de clasificación y segmentación con Deep Learning</p>
        {stats && (
          <div className="header-stats">
            <span>📊 Total predicciones: {stats.total_predictions}</span>
            <span>🤖 Modelos: {stats.available_models.classification.length + stats.available_models.segmentation.length}</span>
          </div>
        )}
      </header>

      <div className="container">
        {/* Tabs */}
        <div className="tabs">
          <button
            className={`tab ${activeTab === 'classification' ? 'active' : ''}`}
            onClick={() => setActiveTab('classification')}
          >
            🎯 Clasificación
          </button>
          <button
            className={`tab ${activeTab === 'segmentation' ? 'active' : ''}`}
            onClick={() => setActiveTab('segmentation')}
          >
            ✂️ Segmentación
          </button>
          <button
            className={`tab ${activeTab === 'comparison' ? 'active' : ''}`}
            onClick={() => setActiveTab('comparison')}
          >
            ⚖️ Comparar
          </button>
          <button
            className={`tab ${activeTab === 'history' ? 'active' : ''}`}
            onClick={() => {
              setActiveTab('history')
              loadHistory()
            }}
          >
            📜 Historial
          </button>
        </div>

        {/* Content */}
        <div className="content">
          {/* CLASIFICACIÓN */}
          {activeTab === 'classification' && (
            <div className="tab-content">
              <h2>Clasificación de Tomates</h2>
              <p className="subtitle">Identifica la variedad o estado del tomate usando modelos de Deep Learning</p>
              
              {/* Upload */}
              <div className="upload-section">
                <label className="file-input-label">
                  <input
                    type="file"
                    accept="image/*"
                    onChange={handleFileSelect}
                    style={{ display: 'none' }}
                  />
                  <span className="btn btn-secondary">
                    📁 {selectedFile ? 'Cambiar Imagen' : 'Seleccionar Imagen'}
                  </span>
                </label>

                {selectedFile && (
                  <button className="btn btn-danger" onClick={clearSelection}>
                    🗑️ Limpiar
                  </button>
                )}
              </div>

              {/* Model Selector - CORREGIDO */}
              {models.classification.length > 0 ? (
                <div className="model-selector">
                  <label htmlFor="model-select">Modelo de Clasificación:</label>
                  <select
                    id="model-select"
                    value={selectedModel}
                    onChange={handleModelChange}
                    className="model-dropdown"
                  >
                    {models.classification.map((model) => (
                      <option key={model.name} value={model.name}>
                        {model.name.toUpperCase()} ({model.num_classes} clases)
                      </option>
                    ))}
                  </select>
                  <p className="selected-model-info">
                    Modelo actual: <strong>{selectedModel}</strong>
                  </p>
                </div>
              ) : (
                <div className="model-selector">
                  <p className="warning">⚠️ No hay modelos de clasificación disponibles. Verifica que el backend esté corriendo.</p>
                </div>
              )}

              {/* Preview */}
              {previewUrl && (
                <div className="preview-section">
                  <h3>Vista Previa:</h3>
                  <img src={previewUrl} alt="Preview" className="preview-image" />
                </div>
              )}

              {/* Classify Button */}
              <button
                className="btn btn-primary btn-large"
                onClick={handleClassification}
                disabled={loading || !selectedFile || !selectedModel}
              >
                {loading ? '⏳ Clasificando...' : '🚀 Clasificar'}
              </button>

              {/* Error */}
              {error && <div className="error-message">❌ {error}</div>}

              {/* Results */}
              {result && result.predictions && (
                <div className="results">
                  <h3>✅ Resultados de Clasificación</h3>
                  <p className="model-used">Modelo usado: <strong>{result.model}</strong></p>
                  
                  <div className="result-card">
                    <h4>🎯 Predicción Principal:</h4>
                    <div className="top-prediction">
                      <span className="class-name">{result.top_class}</span>
                      <span className="confidence">
                        {(result.top_confidence * 100).toFixed(2)}%
                      </span>
                    </div>
                  </div>

                  <h4>📊 Top 3 Predicciones:</h4>
                  {result.predictions.map((pred, idx) => (
                    <div key={idx} className="prediction-item">
                      <span className="rank">#{idx + 1}</span>
                      <span className="class">{pred.class}</span>
                      <div className="confidence-bar-container">
                        <div className="confidence-bar">
                          <div
                            className="confidence-fill"
                            style={{ width: `${pred.confidence * 100}%` }}
                          />
                        </div>
                        <span className="confidence-text">{pred.confidence_percent}</span>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* SEGMENTACIÓN */}
          {activeTab === 'segmentation' && (
            <div className="tab-content">
              <h2>Segmentación de Tomates</h2>
              <p className="subtitle">Detecta y segmenta múltiples tomates en la imagen</p>
              
              {/* Upload */}
              <div className="upload-section">
                <label className="file-input-label">
                  <input
                    type="file"
                    accept="image/*"
                    onChange={handleFileSelect}
                    style={{ display: 'none' }}
                  />
                  <span className="btn btn-secondary">
                    📁 {selectedFile ? 'Cambiar Imagen' : 'Seleccionar Imagen'}
                  </span>
                </label>

                {selectedFile && (
                  <button className="btn btn-danger" onClick={clearSelection}>
                    🗑️ Limpiar
                  </button>
                )}
              </div>

              {/* Confidence Slider */}
              <div className="confidence-slider">
                <label htmlFor="confidence-slider">
                  Umbral de Confianza: <strong>{confidence.toFixed(2)}</strong>
                </label>
                <input
                  id="confidence-slider"
                  type="range"
                  min="0.1"
                  max="0.9"
                  step="0.05"
                  value={confidence}
                  onChange={(e) => setConfidence(parseFloat(e.target.value))}
                />
                <div className="slider-labels">
                  <span>Bajo (0.1)</span>
                  <span>Alto (0.9)</span>
                </div>
              </div>

              {/* Preview */}
              {previewUrl && (
                <div className="preview-section">
                  <h3>Vista Previa:</h3>
                  <img src={previewUrl} alt="Preview" className="preview-image" />
                </div>
              )}

              {/* Segment Button */}
              <button
                className="btn btn-primary btn-large"
                onClick={handleSegmentation}
                disabled={loading || !selectedFile}
              >
                {loading ? '⏳ Segmentando...' : '✂️ Segmentar'}
              </button>

              {/* Error */}
              {error && <div className="error-message">❌ {error}</div>}

              {/* Results */}
              {result && result.num_detections !== undefined && (
                <div className="results">
                  <h3>✅ Resultados de Segmentación</h3>
                  
                  <div className="result-card">
                    <h4>📍 Detecciones: {result.num_detections}</h4>
                    
                    {result.result_image && (
                      <div className="segmentation-result">
                        <h4>Imagen Segmentada:</h4>
                        <img
                          src={`${API_URL}/image/${result.result_image}`}
                          alt="Segmentation Result"
                          className="result-image"
                        />
                      </div>
                    )}
                    
                    {result.detections && result.detections.length > 0 && (
                      <div className="detections-list">
                        <h4>🎯 Objetos Detectados:</h4>
                        {result.detections.map((det, idx) => (
                          <div key={idx} className="detection-item">
                            <span className="detection-index">#{idx + 1}</span>
                            <span className="detection-class">{det.class_name}</span>
                            <span className="detection-confidence">
                              {(det.confidence * 100).toFixed(2)}%
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* COMPARACIÓN */}
          {activeTab === 'comparison' && (
            <div className="tab-content">
              <h2>Comparación de Modelos</h2>
              <p className="subtitle">Compara todos los modelos de clasificación en la misma imagen</p>
              
              {/* Upload */}
              <div className="upload-section">
                <label className="file-input-label">
                  <input
                    type="file"
                    accept="image/*"
                    onChange={handleFileSelect}
                    style={{ display: 'none' }}
                  />
                  <span className="btn btn-secondary">
                    📁 {selectedFile ? 'Cambiar Imagen' : 'Seleccionar Imagen'}
                  </span>
                </label>

                {selectedFile && (
                  <button className="btn btn-danger" onClick={clearSelection}>
                    🗑️ Limpiar
                  </button>
                )}
              </div>

              {/* Preview */}
              {previewUrl && (
                <div className="preview-section">
                  <h3>Vista Previa:</h3>
                  <img src={previewUrl} alt="Preview" className="preview-image" />
                </div>
              )}

              {/* Compare Button */}
              <button
                className="btn btn-primary btn-large"
                onClick={handleCompare}
                disabled={loading || !selectedFile}
              >
                {loading ? '⏳ Comparando...' : '⚖️ Comparar Modelos'}
              </button>

              {/* Error */}
              {error && <div className="error-message">❌ {error}</div>}

              {/* Results */}
              {result && result.comparisons && (
                <div className="results">
                  <h3>✅ Comparación de Modelos</h3>
                  <div className="comparison-grid">
                    {Object.entries(result.comparisons).map(([modelName, modelResult]) => (
                      <div key={modelName} className="comparison-card">
                        <h4>🤖 {modelName.toUpperCase()}</h4>
                        
                        <div className="top-prediction-small">
                          <div className="prediction-header">
                            <span className="label">Top Predicción:</span>
                          </div>
                          <div className="prediction-value">
                            <span className="class-name-small">{modelResult.top_class}</span>
                            <span className="confidence-small">
                              {(modelResult.top_confidence * 100).toFixed(2)}%
                            </span>
                          </div>
                        </div>
                        
                        <div className="predictions-list-small">
                          {modelResult.predictions.map((pred, idx) => (
                            <div key={idx} className="small-prediction">
                              <span className="pred-class">{pred.class}</span>
                              <span className="pred-conf">{pred.confidence_percent}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* HISTORIAL */}
          {activeTab === 'history' && (
            <div className="tab-content">
              <h2>Historial de Predicciones</h2>
              <p className="subtitle">Últimas predicciones realizadas</p>
              
              {history.length === 0 ? (
                <div className="empty-state">
                  <p>📭 No hay predicciones en el historial</p>
                  <p className="empty-subtitle">Realiza una clasificación o segmentación para empezar</p>
                </div>
              ) : (
                <div className="history-list">
                  {history.map((pred) => (
                    <div key={pred._id} className="history-item">
                      <div className="history-header">
                        <span className={`history-type type-${pred.type}`}>
                          {pred.type === 'classification' && '🎯'}
                          {pred.type === 'segmentation' && '✂️'}
                          {pred.type === 'comparison' && '⚖️'}
                          {' '}{pred.type}
                        </span>
                        <span className="history-date">
                          {new Date(pred.timestamp).toLocaleString('es-ES')}
                        </span>
                      </div>
                      
                      <div className="history-content">
                        {pred.type === 'classification' && (
                          <>
                            <div className="history-detail">
                              <span className="detail-label">Modelo:</span>
                              <span className="detail-value">{pred.model}</span>
                            </div>
                            <div className="history-detail">
                              <span className="detail-label">Resultado:</span>
                              <span className="detail-value">{pred.result.top_class}</span>
                            </div>
                            <div className="history-detail">
                              <span className="detail-label">Confianza:</span>
                              <span className="detail-value success">
                                {(pred.result.top_confidence * 100).toFixed(2)}%
                              </span>
                            </div>
                          </>
                        )}
                        
                        {pred.type === 'segmentation' && (
                          <div className="history-detail">
                            <span className="detail-label">Detecciones:</span>
                            <span className="detail-value">{pred.result.num_detections}</span>
                          </div>
                        )}
                        
                        {pred.type === 'comparison' && (
                          <div className="history-detail">
                            <span className="detail-label">Modelos comparados:</span>
                            <span className="detail-value">{pred.models?.join(', ')}</span>
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Footer */}
      <footer className="app-footer">
        <p>🍅 Tomato Classifier System | Deep Learning con TensorFlow & YOLO</p>
        {stats && (
          <p className="footer-stats">
            Clasificación: {stats.by_type.classification} | 
            Segmentación: {stats.by_type.segmentation} | 
            Comparaciones: {stats.by_type.comparison}
          </p>
        )}
      </footer>
    </div>
  )
}

export default App