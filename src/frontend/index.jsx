import React, { useEffect, useRef, useState } from 'react';
import './App.css';
import logo from '../assets/Futuristic Neon Cybersecurity Shield.png';

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ||
  'https://threadshield-api-gateway.onrender.com'
).replace(/\/+$/, '');

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

const SUPPORTED_TYPES = [
  'image/png',
  'image/jpeg',
  'image/webp',
  'image/bmp',
  'image/x-ms-bmp',
  'image/tiff',
  'image/gif'
];

async function readResponse(response) {
  let data;

  try {
    data = await response.json();
  } catch {
    if (!response.ok) {
      throw new Error(
        `Request failed (${response.status} ${response.statusText}).`
      );
    }

    throw new Error('The backend returned an invalid response.');
  }

  if (
    !response.ok &&
    !(response.status === 503 && data?.scan_result)
  ) {
    throw new Error(
      data?.message || data?.detail || `Request failed (${response.status}).`
    );
  }

  return data;
}

function percentage(value) {
  if (typeof value !== 'number') return 'N/A';
  return `${(value * 100).toFixed(2)}%`;
}

function imageAssessmentClass(result) {
  const assessment = result.assessment;

  if (
    result.structural_anomaly ||
    [
      'POTENTIAL_STEGANOGRAPHY',
      'STRUCTURAL_ANOMALY_DETECTED',
      'STEGANOGRAPHY_DETECTED'
    ].includes(assessment)
  ) {
    return 'danger-text';
  }

  if (
    [
      'NO_STEGANOGRAPHY_DETECTED_BY_MODELS',
      'NORMAL'
    ].includes(assessment) &&
    result.ml_scan === 'COMPLETE'
  ) {
    return 'safe-text';
  }

  return 'warning-text';
}

function App() {
  const [activeTab, setActiveTab] = useState('link');
  const [url, setUrl] = useState('');
  const [image, setImage] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  const fileInput = useRef(null);

  useEffect(() => {
    return () => {
      if (image?.preview) {
        URL.revokeObjectURL(image.preview);
      }
    };
  }, [image]);

  const switchTab = (tab) => {
    setActiveTab(tab);
    setResult(null);
    setError('');
  };

  const handleImage = (event) => {
    const file = event.target.files?.[0];

    if (!file) return;

    const extension = file.name.split('.').pop()?.toLowerCase();
    const supportedExtensions = [
      'png', 'jpg', 'jpeg', 'webp', 'bmp', 'tif', 'tiff', 'gif'
    ];

    if (
      !SUPPORTED_TYPES.includes(file.type) &&
      !supportedExtensions.includes(extension)
    ) {
      setError('Unsupported image format. Choose PNG, JPG, WebP, BMP, TIFF or GIF.');
      event.target.value = '';
      return;
    }

    if (file.size > MAX_UPLOAD_BYTES) {
      setError('Image size must not exceed 10 MB.');
      event.target.value = '';
      return;
    }

    setImage({
      file,
      preview: URL.createObjectURL(file)
    });

    setResult(null);
    setError('');
  };

  const scanLink = async () => {
    const submittedUrl = url.trim();

    if (!submittedUrl) {
      setError('Please enter a URL to scan.');
      return;
    }

    let parsedUrl;

    try {
      parsedUrl = new URL(submittedUrl);

      if (!['http:', 'https:'].includes(parsedUrl.protocol)) {
        throw new Error();
      }
    } catch {
      setError('Enter a valid website URL beginning with http:// or https://.');
      return;
    }

    setLoading(true);
    setError('');
    setResult(null);

    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/scan/url`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({ url: submittedUrl })
      });

      const data = await readResponse(response);

      setResult({
        type: 'url',
        data
      });
    } catch (err) {
      setError(
        err.message || 'Unable to connect to the URL detection service.'
      );
    } finally {
      setLoading(false);
    }
  };

  const scanImage = async () => {
    if (!image) {
      setError('Please choose an image first.');
      return;
    }

    setLoading(true);
    setError('');
    setResult(null);

    try {
      const formData = new FormData();
      formData.append('file', image.file);

      const response = await fetch(`${API_BASE_URL}/api/v1/scan/image`, {
        method: 'POST',
        body: formData
      });

      const data = await readResponse(response);

      if (!data.scan_result) {
        throw new Error('The image detector did not return scan results.');
      }

      setResult({
        type: 'image',
        data
      });
    } catch (err) {
      setError(
        err.message || 'Unable to connect to the image detection service.'
      );
    } finally {
      setLoading(false);
    }
  };

  const removeImage = () => {
    setImage(null);
    setResult(null);
    setError('');

    if (fileInput.current) {
      fileInput.current.value = '';
    }
  };

  const imageResult = result?.type === 'image'
    ? result.data.scan_result
    : null;

  return (
    <main className="app">
      <header className="header">
        <div className="brand">
          <img src={logo} alt="ThreadShield" className="logo" />
          <div>
            <h1>ThreadShield</h1>
            <p>AI-Powered Security Intelligence</p>
          </div>
        </div>

        <span className="security-badge">
          <span className="status-dot"></span>
          Protection Center
        </span>
      </header>

      <section className="hero">
        <span className="eyebrow">YOUR DIGITAL SECURITY PARTNER</span>
        <h2>Stay one step ahead of threats.</h2>
        <p>
          Detect phishing links and uncover hidden content
          inside suspicious images.
        </p>
      </section>

      <nav className="tabs">
        <button
          className={activeTab === 'link' ? 'tab active' : 'tab'}
          onClick={() => switchTab('link')}
          disabled={loading}
        >
          🔗 <span>Scan Link</span>
        </button>

        <button
          className={activeTab === 'image' ? 'tab active' : 'tab'}
          onClick={() => switchTab('image')}
          disabled={loading}
        >
          🖼️ <span>Scan Image</span>
        </button>
      </nav>

      <section className="scanner">
        <div className="scanner-content" key={activeTab}>
          {activeTab === 'link' ? (
            <>
              <div className="section-heading">
                <span className="section-icon">🔗</span>
                <div>
                  <h2>URL Security Scanner</h2>
                  <p>Check a website before you click.</p>
                </div>
              </div>

              <label htmlFor="url">Website URL</label>

              <input
                id="url"
                type="url"
                value={url}
                onChange={(event) => setUrl(event.target.value)}
                placeholder="https://example.com"
                disabled={loading}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' && !loading) scanLink();
                }}
              />

              <button
                className="primary-btn"
                onClick={scanLink}
                disabled={loading}
              >
                {loading ? 'Scanning URL...' : '🔍 Scan URL'}
              </button>

            </>
          ) : (
            <>
              <div className="section-heading">
                <span className="section-icon">🖼️</span>
                <div>
                  <h2>Image Security Scanner</h2>
                  <p>Discover hidden data inside images.</p>
                </div>
              </div>

              <input
                ref={fileInput}
                type="file"
                accept="image/*"
                hidden
                onChange={handleImage}
                disabled={loading}
              />

              {!image ? (
                <div
                  className="upload-area"
                  onClick={() => fileInput.current?.click()}
                  onDragOver={(event) => event.preventDefault()}
                  onDrop={(event) => {
                    event.preventDefault();

                    if (event.dataTransfer.files.length) {
                      handleImage({
                        target: {
                          files: event.dataTransfer.files,
                          value: ''
                        }
                      });
                    }
                  }}
                >
                  <div className="upload-icon">☁️</div>
                  <h3>Drop your image here</h3>
                  <p>or browse files from your computer</p>

                  <button
                    className="browse-btn"
                    type="button"
                    onClick={(event) => {
                      event.stopPropagation();
                      fileInput.current?.click();
                    }}
                  >
                    Choose Image
                  </button>

                  <small>
                    PNG, JPG, WebP, BMP, TIFF, GIF · Maximum 10 MB
                  </small>
                </div>
              ) : (
                <div className="preview-card">
                  <img
                    src={image.preview}
                    alt="Selected image preview"
                  />

                  <div className="file-details">
                    <strong>{image.file.name}</strong>
                    <small>
                      {(image.file.size / 1024).toFixed(1)} KB
                    </small>
                  </div>

                  <button
                    className="remove-btn"
                    onClick={removeImage}
                    disabled={loading}
                  >
                    Remove image ✕
                  </button>
                </div>
              )}

              <button
                className="primary-btn"
                onClick={scanImage}
                disabled={!image || loading}
              >
                {loading ? 'Scanning Image...' : '🔍 Scan Image'}
              </button>
            </>
          )}
        </div>
      </section>

      <section className="results">
        <div className="results-heading">
          <div>
            <h2>Scan Results</h2>
            <p>Your security analysis appears here.</p>
          </div>
          <span className="result-icon">🛡️</span>
        </div>

        {loading && (
          <div className="result-message populated">
            <span className="loading-dot"></span>
            Analyzing with ThreadShield detection engine. Please wait...
          </div>
        )}

        {error && (
          <div className="result-message error-message" role="alert">
            <strong>Scan error</strong>
            <p>{error}</p>
          </div>
        )}

        {!loading && !error && !result && (
          <div className="result-message">
            No scan performed yet. Start by entering a URL or selecting an image.
          </div>
        )}
        {!loading && result?.type === 'url' && (
          <div className="scan-output">
            <div className="result-status">
              <span className="result-label">URL Security Verdict</span>
              <strong
                className={
                  String(result.data.prediction || result.data.label)
                    .toUpperCase() === 'NORMAL'
                    ? 'safe-text'
                    : 'danger-text'
                }
              >
                {String(
                  result.data.prediction || result.data.label || 'UNKNOWN'
                ).toUpperCase()}
              </strong>
            </div>

            <div className="result-grid">
              <div className="metric-card">
                <span>Scanned Domain</span>
                <strong>
                  {result.data.normalized_registrable_domain || 'N/A'}
                </strong>
              </div>

              <div className="metric-card">
                <span>Tranco Reference Match</span>
                <strong>
                  {result.data.predicted_class === 0
                    ? 'FOUND'
                    : result.data.predicted_class === 1
                      ? 'NOT FOUND'
                      : 'N/A'}
                </strong>
              </div>

              <div className="metric-card">
                <span>Confidence Score</span>
                <strong>
                  {percentage(result.data.confidence_score)}
                </strong>
              </div>

              <div className="metric-card">
                <span>Detection Model</span>
                <strong>Tranco-only</strong>
              </div>
            </div>

            <div className="detail-section">
              <h3>Scanned URL</h3>
              <p>{result.data.input_url || result.data.url || 'N/A'}</p>
            </div>

            <div className="result-message">
              Confidence represents the deterministic Tranco reference-list
              decision, not certainty that a website is safe or malicious.
            </div>
          </div>
        )}
        {!loading && result?.type === 'image' && imageResult && (
          <div className="scan-output">
            <div className="result-status">
              <span className="result-label">Image Security Assessment</span>
              <strong
                className={imageAssessmentClass(imageResult)}
              >
                {imageResult.assessment || 'SCAN COMPLETED'}
              </strong>
            </div>

            <div className="result-grid">
              <div className="metric-card">
                <span>Structural Status</span>
                <strong>
                  {imageResult.png_structure?.structure_status || 'N/A'}
                </strong>
              </div>

              <div className="metric-card">
                <span>Trailing Data</span>
                <strong>
                  {imageResult.png_structure?.trailing_data_bytes ?? 0} bytes
                </strong>
              </div>

              <div className="metric-card">
                <span>ML Scan Status</span>
                <strong>{imageResult.ml_scan || 'UNKNOWN'}</strong>
              </div>

              <div className="metric-card">
                <span>Models Successful</span>
                <strong>
                  {imageResult.models_successful ?? 0}/
                  {imageResult.models_total ?? 0}
                </strong>
              </div>
            </div>

            {imageResult.reason && (
              <div className="result-message warning-message">
                <strong>Detection limitation</strong>
                <p>{imageResult.reason}</p>
              </div>
            )}

            <div className="detail-section">
              <h3>Primary Detection Model</h3>
              <p>
                <strong>{imageResult.primary_model || 'N/A'}</strong>
                {' — '}
                {imageResult.primary_prediction || 'Unknown'}
              </p>
              <p>
                Steganography Probability:{' '}
                <strong>
                  {percentage(
                    imageResult.primary_steganography_probability
                  )}
                </strong>
              </p>
              <p>
                Model Agreement:{' '}
                <strong>{imageResult.agreement_status || 'N/A'}</strong>
              </p>
            </div>

            {imageResult.model_results?.length > 0 && (
              <div className="detail-section">
                <h3>Individual Model Results</h3>
                <div className="model-list">
                  {imageResult.model_results.map((model) => (
                    <div className="model-card" key={model.model}>
                      <div>
                        <strong>{model.model}</strong>
                        <small>
                          {model.features} features · {model.role}
                        </small>
                      </div>
                      <div className="model-prediction">
                        <strong>
                          {model.label || (model.success ? 'Unknown' : 'FAILED')}
                        </strong>
                        <small>
                          {model.success
                            ? percentage(model.steganography_probability)
                            : model.error || 'No prediction available'}
                        </small>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {imageResult.png_structure?.warnings?.length > 0 && (
              <div className="detail-section warning-section">
                <h3>Structural Warnings</h3>
                <ul>
                  {imageResult.png_structure.warnings.map((warning, index) => (
                    <li key={index}>{warning}</li>
                  ))}
                </ul>
              </div>
            )}

            {imageResult.warnings?.length > 0 && (
              <div className="detail-section warning-section">
                <h3>Detection Warnings</h3>
                <ul>
                  {imageResult.warnings.map((warning, index) => (
                    <li key={index}>{warning}</li>
                  ))}
                </ul>
              </div>
            )}

          </div>
        )}



      </section>

      <footer>
        <span>🛡️ ThreadShield Security</span>
        <span>Scan. Detect. Stay Safe.</span>
      </footer>
    </main>
  );
}

export default App;