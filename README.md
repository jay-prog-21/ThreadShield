# ThreadShield 🛡️
### AI-Powered Phishing URL and Image Threat Detection

ThreadShield is an AI-powered cybersecurity application designed to help identify potentially malicious URLs and suspicious images. It combines machine learning, image analysis, and a Jira-integrated interface to make threat detection more accessible within development and issue-tracking workflows.

The project provides two independent detection systems:

- **Phishing URL Detection** – analyzes URLs to identify potentially malicious or phishing websites.
- **Image Threat Detection** – examines images for potential steganographic content and suspicious embedded data.

---

## 🚀 Project Objectives

- Detect potentially malicious and phishing URLs using a trained machine learning model.
- Identify suspicious images through image analysis and steganography detection techniques.
- Present detection results through a user-friendly interface.
- Integrate security scanning into Jira using Atlassian Forge.
- Provide understandable explanations of detection results.

## ✨ Key Features

### 1. Phishing URL Detection

The URL detection system uses a Transformer-based deep learning architecture to analyze URL patterns.

Key capabilities:
- URL tokenization and preprocessing.
- Machine learning-based URL classification.
- Tranco dataset-based training workflow.
- Classification into normal and potentially phishing URLs.
- Prediction scores and configurable classification thresholds.

### 2. Image Threat Detection

The image detection system analyzes images for potential hidden information and steganographic content.

Key capabilities:
- Image structure and metadata inspection.
- Detection of suspicious embedded data.
- LSB (Least Significant Bit) steganography analysis.
- 218-feature spatial analysis with a primary Extra Trees classifier.
- Combined structural and machine learning assessment.

### 3. Jira Integration

ThreadShield is designed as a Jira issue panel using Atlassian Forge.

The interface provides:
- Scan Link functionality.
- Scan Image functionality.
- Image selection and preview.
- Detection result presentation.
- Integration with backend detection services.

---

## 🏗️ System Architecture

```text
                    ThreadShield
                         |
             +-----------+-----------+
             |                       |
        Jira Interface          Express.js
        (Atlassian Forge)       Backend
             |                       |
             +-----------+-----------+
                         |
             +-----------+-----------+
             |                       |
       URL Detection            Image Detection
             |                       |
       Transformer Model       Image Analysis
             |                       |
       URL Classification     ML Classification
                                     |
                              Structural Analysis
                                     |
                              Detection Results
```

## 🧰 Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React, JavaScript, CSS |
| Jira Integration | Atlassian Forge |
| Backend | Node.js, Express.js |
| URL Detection | Python, PyTorch |
| URL Architecture | Transformer-based classifier |
| Image Detection | Python, scikit-learn, Pillow, NumPy |
| Production Image Model | Extra Trees Classifier |
| Version Control | Git, GitHub |

## 📂 Project Structure

```text
ThreadSheild/
│
├── backend/
│   ├── express.js
│   │
│   ├── url-det/
│   │   ├── api/
│   │   ├── model/
│   │   ├── tokenizer/
│   │   ├── training/
│   │   ├── inference/
│   │   ├── evaluation/
│   │   ├── configs/
│   │   └── models/
│   │
│   └── image_detector/
│       ├── api.py
│       ├── production_inference.py
│       ├── spatial_features.py
│       ├── image_analyzer.py
│       ├── feature_extractors.py
│       ├── advanced_features.py
│       ├── models/
│       ├── training/
│       ├── tests/
│       └── reports/
│
├── src/
│   ├── frontend/
│   │   ├── index.jsx
│   │   └── App.css
│   └── assets/
│
├── manifest.yml
├── package.json
├── package-lock.json
├── index.html
└── README.md
```

*Note: Training datasets, virtual environments, and non-production training artifacts are maintained separately. The compressed primary production model is bundled with the image detector.*

## ⚙️ Development Setup

### Prerequisites

- Node.js and npm
- Python 3.12 or compatible version
- Git
- Atlassian Forge CLI
- Python virtual environment support

### Clone the Repository

```bash
git clone https://github.com/jay-prog-21/ThreadShield.git
cd ThreadShield
```

### Install Frontend Dependencies

```bash
npm install
```

### Python Backend Setup

Set up the URL detection environment:

```bash
cd backend/url-det
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The image detection service has its own Python environment and dependencies. Refer to its project files for the required setup.

### Render deployment

The production image detector bundles the compressed primary model. Other large model artifacts and datasets remain excluded from Git:

- Image detector root directory: `backend/image_detector`
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn api:app --host 0.0.0.0 --port $PORT`
- The compressed `extra_trees_tuned_v1.joblib.gz` artifact is included in the image detector project; production startup does not download models or require `GITHUB_TOKEN`.
- `api.py` loads and validates only `extra_trees_tuned_v1` directly; production inference has no separate engine package.
- Production inference uses the standalone 218-feature and image-structure modules and accepts images up to 2,000,000 pixels.
- HTTP liveness path: `/health`; readiness path: `/ready`

The Express gateway needs `IMAGE_API_URL` and `URL_API_URL` set to the respective service base URLs. Its CORS policy permits HTTPS `*.atlassian.net` and `*.atlassian-dev.net` origins; set `CORS_ALLOWED_ORIGINS` to a comma-separated list if the Forge resource uses another origin.

### Jira Development

Authenticate with the Atlassian Forge CLI and use the project's Forge configuration to deploy the development app.

```bash
forge login
forge lint
forge deploy
```

Deployment and installation require an appropriately configured Atlassian developer environment.

---

## 🔬 Detection Approach

**URL Detection**

The URL classifier uses a Transformer-based architecture to learn patterns from URL sequences. Training and evaluation use a Tranco-based dataset workflow.

**Image Detection**

The image detection pipeline combines structural inspection with machine learning. It includes feature-based classifiers trained for identifying potential LSB steganography.

**Important:** Detection results are model predictions, not definitive proof that a URL or image is malicious or safe. Further investigation may be necessary.

## 🔒 Security and Data Handling

- Sensitive environment variables and credentials should not be committed.
- Training datasets and large model files are excluded from the source repository where appropriate.
- Local development environments should remain outside version control.
- Model predictions should