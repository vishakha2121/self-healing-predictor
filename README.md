# 🧠 Self-Healing Predictor

> **A Self-Improving Machine Learning Prediction System that detects data drift, monitors its own accuracy, and automatically retrains itself using validated new data.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18%2B-61DAFB?logo=react)](https://reactjs.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-F7931E?logo=scikit-learn)](https://scikit-learn.org/)
[![TailwindCSS](https://img.shields.io/badge/Tailwind-3.0%2B-38B2AC?logo=tailwind-css)](https://tailwindcss.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📖 Table of Contents
1. [Introduction](#-introduction)
2. [The Problem We Solve](#-the-problem-we-solve)
3. [How It Works](#-how-it-works)
4. [Key Features](#-key-features)
5. [Tech Stack](#-tech-stack)
6. [System Architecture](#-system-architecture)
7. [Project Folder Structure](#-project-folder-structure)
8. [API Endpoints Documentation](#-api-endpoints-documentation)
9. [Machine Learning Pipeline](#-machine-learning-pipeline)
10. [Drift Detection Mechanism](#-drift-detection-mechanism)
11. [Auto-Retraining & Validation Gate](#-auto-retraining--validation-gate)
12. [AI Insights (Gemini Integration)](#-ai-insights-gemini-integration)
13. [Frontend Dashboard](#-frontend-dashboard)
14. [Installation & Setup Guide](#-installation--setup-guide)
15. [How to Run the Project](#-how-to-run-the-project)
16. [Simulating Data Drift (Live Demo)](#-simulating-data-drift-live-demo)
17. [Database Schema](#-database-schema)
18. [Future Roadmap](#-future-roadmap)
19. [Contributing](#-contributing)
20. [License](#-license)

---

## 🚀 Introduction

**Self-Healing Predictor** is an end-to-end Machine Learning system designed to solve one of the biggest problems in production ML: **Model Degradation over time.** 

Traditional ML models are trained once and deployed forever. However, real-world data is not static. Consumer behavior changes, market trends shift, and seasonal patterns evolve. This phenomenon is known as **Data Drift** or **Concept Drift**. When drift occurs, a model's predictions become stale and inaccurate.

This project implements a **closed-loop feedback system** where the model:
1. Predicts outcomes.
2. Monitors its own performance against actual ground truth.
3. Detects statistical drift in incoming data.
4. Automatically retrains itself using newly validated data.
5. Compares the new model with the old one (Champion-Challenger) before promoting it.

---

## ❌ The Problem We Solve

| Traditional ML System | Self-Healing Predictor |
| :--- | :--- |
| Trained once, deployed forever. | Continuously monitors and adapts. |
| Accuracy degrades silently. | Detects drift using statistical tests (PSI/KS-test). |
| Requires manual intervention to retrain. | Automates the retraining pipeline. |
| Blindly retrains on new data (risk of bad data). | Uses a strict **Validation Gate** before retraining. |
| No rollback mechanism. | **Champion-Challenger** pattern with one-click rollback. |

---

## ⚙️ How It Works (The Self-Healing Loop)

```text
[ User Input ] ➔ [ /predict API ] ➔ [ Model Prediction ]
                                           ⬇
[ Ground Truth Arrives ] ➔ [ /ground-truth API ] ➔ [ Save to DB ]
                                           ⬇
[ Monitoring Service ] ➔ Calculate Rolling MAE/RMSE/Accuracy
                                           ⬇
[ Drift Detection ] ➔ Run PSI & KS-Test (Old Data vs New Data)
                                           ⬇
[ Threshold Breached? ] ➔ YES ➔ [ Trigger Retraining Pipeline ]
                                           ⬇
[ Validation Gate ] ➔ Check for duplicates, outliers, schema
                                           ⬇
[ Train New Model (Challenger) ]
                                           ⬇
[ Compare Challenger vs Champion ] ➔ Better? 
                                           ⬇
[ Promote New Model / Rollback Old Model ]


# 🧠 Self-Healing Predictor

> **A Self-Improving Machine Learning Prediction System that detects data drift, monitors its own accuracy, and automatically retrains itself using validated new data.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18%2B-61DAFB?logo=react)](https://reactjs.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-F7931E?logo=scikit-learn)](https://scikit-learn.org/)
[![TailwindCSS](https://img.shields.io/badge/Tailwind-3.0%2B-38B2AC?logo=tailwind-css)](https://tailwindcss.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📖 Table of Contents
1. [Introduction](#-introduction)
2. [The Problem We Solve](#-the-problem-we-solve)
3. [How It Works](#-how-it-works)
4. [Key Features](#-key-features)
5. [Tech Stack](#-tech-stack)
6. [System Architecture](#-system-architecture)
7. [Project Folder Structure](#-project-folder-structure)
8. [API Endpoints Documentation](#-api-endpoints-documentation)
9. [Machine Learning Pipeline](#-machine-learning-pipeline)
10. [Drift Detection Mechanism](#-drift-detection-mechanism)
11. [Auto-Retraining & Validation Gate](#-auto-retraining--validation-gate)
12. [AI Insights (Gemini Integration)](#-ai-insights-gemini-integration)
13. [Frontend Dashboard](#-frontend-dashboard)
14. [Installation & Setup Guide](#-installation--setup-guide)
15. [How to Run the Project](#-how-to-run-the-project)
16. [Simulating Data Drift (Live Demo)](#-simulating-data-drift-live-demo)
17. [Database Schema](#-database-schema)
18. [Future Roadmap](#-future-roadmap)
19. [Contributing](#-contributing)
20. [License](#-license)

---

## 🚀 Introduction

**Self-Healing Predictor** is an end-to-end Machine Learning system designed to solve one of the biggest problems in production ML: **Model Degradation over time.** 

Traditional ML models are trained once and deployed forever. However, real-world data is not static. Consumer behavior changes, market trends shift, and seasonal patterns evolve. This phenomenon is known as **Data Drift** or **Concept Drift**. When drift occurs, a model's predictions become stale and inaccurate.

This project implements a **closed-loop feedback system** where the model:
1. Predicts outcomes.
2. Monitors its own performance against actual ground truth.
3. Detects statistical drift in incoming data.
4. Automatically retrains itself using newly validated data.
5. Compares the new model with the old one (Champion-Challenger) before promoting it.

---

## ❌ The Problem We Solve

| Traditional ML System | Self-Healing Predictor |
| :--- | :--- |
| Trained once, deployed forever. | Continuously monitors and adapts. |
| Accuracy degrades silently. | Detects drift using statistical tests (PSI/KS-test). |
| Requires manual intervention to retrain. | Automates the retraining pipeline. |
| Blindly retrains on new data (risk of bad data). | Uses a strict **Validation Gate** before retraining. |
| No rollback mechanism. | **Champion-Challenger** pattern with one-click rollback. |

---

## ⚙️ How It Works (The Self-Healing Loop)

```text
[ User Input ] ➔ [ /predict API ] ➔ [ Model Prediction ]
                                           ⬇
[ Ground Truth Arrives ] ➔ [ /ground-truth API ] ➔ [ Save to DB ]
                                           ⬇
[ Monitoring Service ] ➔ Calculate Rolling MAE/RMSE/Accuracy
                                           ⬇
[ Drift Detection ] ➔ Run PSI & KS-Test (Old Data vs New Data)
                                           ⬇
[ Threshold Breached? ] ➔ YES ➔ [ Trigger Retraining Pipeline ]
                                           ⬇
[ Validation Gate ] ➔ Check for duplicates, outliers, schema
                                           ⬇
[ Train New Model (Challenger) ]
                                           ⬇
[ Compare Challenger vs Champion ] ➔ Better? 
                                           ⬇
[ Promote New Model / Rollback Old Model ]

self-healing-predictor/
│
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI entry point
│   │   ├── config.py               # Environment variables & settings
│   │   ├── database.py             # SQLAlchemy setup
│   │   ├── models/                 # Database ORM models (Tables)
│   │   ├── schemas/                # Pydantic schemas (Request/Response)
│   │   ├── routers/                # API Route handlers
│   │   ├── services/               # Business logic (Drift, Retrain, Gemini)
│   │   ├── ml/                     # Training & Preprocessing scripts
│   │   └── utils/                  # Helper functions (Logger, Exceptions)
│   ├── data/                       # Datasets (Raw & Processed)
│   ├── models_store/               # Saved .pkl model files
│   ├── db/                         # SQLite database file
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── api/                    # Axios configuration
│   │   ├── components/             # Reusable UI components
│   │   ├── pages/                  # Dashboard, Predict, Drift Monitor, etc.
│   │   ├── hooks/                  # Custom React hooks
│   │   └── utils/                  # Formatters & Constants
│   ├── package.json
│   └── tailwind.config.js
│
├── docs/                           # Postman collections, screenshots
├── .gitignore
└── README.md


git clone https://github.com/vishakha2121/self-healing-predictor.git
cd self-healing-predictor

cd backend
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Setup environment variables
cp .env.example .env
# Open .env and add your GEMINI_API_KEY

# Initialize Database and Train Initial Model
python -m app.ml.train_initial

cd ../frontend
npm install

cd backend
uvicorn app.main:app --reload

cd frontend
npm run dev

cd backend
python scripts/simulate_drift.py