# 🔍 AI Code Review Assistant

An end-to-end GenAI system that fine-tunes a large language model to automatically review Python code — deployed as a production-ready API.

## 🌐 Live Demo
👉 [Try it here](https://huggingface.co/spaces/Swarnimm22HF/ai-code-review-assistant)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![HuggingFace](https://img.shields.io/badge/HuggingFace-TinyLlama-yellow)
![Docker](https://img.shields.io/badge/Docker-Ready-blue)
![MLflow](https://img.shields.io/badge/MLflow-Tracked-purple)

---

## 📌 Overview

This project fine-tunes **TinyLlama 1.1B** on 10,000 Python code-documentation pairs from the CodeSearchNet dataset using **LoRA (Low-Rank Adaptation)**. The fine-tuned model is served via a **FastAPI** backend, containerised with **Docker**, and accessible through a **Streamlit** frontend.

Every experiment is tracked end-to-end with **MLflow** — hyperparameters, loss curves, and evaluation metrics all logged in a single unified run.

---

## 🏗️ Architecture
```
User Input (Python function)
        ↓
Streamlit Frontend (localhost:8501)
        ↓
FastAPI Backend (localhost:8000)
        ↓
TinyLlama 1.1B + LoRA Adapters
(Hosted on Hugging Face Hub)
        ↓
Structured Code Review
```

---

## 📊 Results

| Metric | Base Model | Fine-Tuned Model | Improvement |
|--------|-----------|-----------------|-------------|
| ROUGE-L | 0.1541 | 0.5573 | **+261.6%** |
| BERTScore F1 | 0.8226 | 0.9265 | **+12.6%** |
| Validation Loss | — | 1.009 | Converged |

Training completed in **32 minutes** on Kaggle T4 GPU.

---

## 🧠 What I Learned & Built

### Fine-Tuning with LoRA
- Loaded TinyLlama 1.1B in float16 precision
- Applied LoRA adapters (rank=16, alpha=32) to all attention and MLP projection layers
- Only **0.58% of parameters** were trainable — the rest stayed frozen
- Trained on 10K instruction-formatted examples for 1 epoch

### Data Pipeline
- Loaded CodeSearchNet Python dataset (412K raw examples)
- Filtered to 255K quality examples based on code length and docstring quality
- Formatted into instruction-response pairs for supervised fine-tuning
- Sampled 10K train / 1K validation for efficient training

### Experiment Tracking with MLflow
- Logged all hyperparameters before training
- Tracked loss curves at every 25 steps
- Logged final evaluation metrics (ROUGE-L, BERTScore)
- Full experiment reproducible via run_id

### Production Deployment
- FastAPI inference endpoint with Pydantic request/response validation
- Health check endpoint for production monitoring
- Docker + docker-compose for containerised deployment
- GitHub Actions CI pipeline for automated testing on every push

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11
- Git

### Installation
```bash
# Clone the repo
git clone https://github.com/Swarnimm22/AI_Code_Review_Assistant.git
cd AI_Code_Review_Assistant

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run the API
```bash
cd api
uvicorn main:app --reload --port 8000
```

### Run the Frontend
```bash
# In a new terminal
streamlit run frontend/app.py
```

Open http://localhost:8501 in your browser.

### API Usage
```bash
curl -X POST "http://localhost:8000/review" \
  -H "Content-Type: application/json" \
  -d '{"code": "def divide(a, b):\n    return a / b"}'
```

### Docker
```bash
cd docker
docker-compose up --build
```

---

## 📁 Project Structure
```
AI_Code_Review_Assistant/
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions CI pipeline
├── api/
│   ├── main.py                 # FastAPI application and endpoints
│   └── model.py                # Model loading and inference logic
├── docker/
│   ├── Dockerfile              # API container definition
│   └── docker-compose.yml      # Multi-service orchestration
├── frontend/
│   └── app.py                  # Streamlit UI
├── requirements.txt
└── README.md
```

---

## 🔧 Tech Stack

| Component | Technology |
|-----------|-----------|
| Base Model | TinyLlama 1.1B |
| Fine-Tuning | LoRA via PEFT |
| Training Framework | Hugging Face TRL + Transformers |
| Experiment Tracking | MLflow |
| Evaluation | ROUGE-L, BERTScore |
| Backend API | FastAPI + Uvicorn |
| Frontend | Streamlit |
| Containerisation | Docker + Docker Compose |
| CI Pipeline | GitHub Actions |
| Model Hosting | Hugging Face Hub |

---

## 📈 Model on Hugging Face

The fine-tuned LoRA adapters are publicly available:
👉 [Swarnimm22HF/ai-code-review-tinyllama](https://huggingface.co/Swarnimm22HF/ai-code-review-tinyllama)

---

## 🔮 Future Improvements

- **Better dataset:** Microsoft CodeReviewer dataset with real PR review comments for more actionable feedback
- **Larger model:** Fine-tune Mistral 7B on cloud GPU for richer reviews  
- **RLHF/DPO:** Apply preference alignment to improve review quality
- **Cloud deployment:** Deploy API to AWS/GCP with auto-scaling

---

## 👤 Author

**Swarnim Mishra**  
[LinkedIn](www.linkedin.com/in/swarnim-mishra-84677b229) • [GitHub](https://github.com/Swarnimm22) • mswarnim04@gmail.com