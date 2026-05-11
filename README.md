# 🏥 Multimodal Medical RAG: Clinical Dermatology Assistant

### An AI-300 Aligned Generative AI Solution for CPU-Only Environments
This repository showcases a production-grade **Retrieval-Augmented Generation (RAG)** pipeline developed on a Windows laptop without a GPU. It simulates the **Azure AI Foundry** architecture to provide a multimodal diagnostic tool that analyzes patient symptoms and clinical photos against official medical guidelines.

## 🌟 Project Highlights (AI-300 Alignment)
*   **Multimodal "Skillset" Ingestion**: Employs a vision-to-text "image verbalization" strategy using **Moondream**, mirroring Azure AI Search cognitive skills.
*   **Small Language Model (SLM) Optimization**: Leverages **Microsoft Phi-4 (14B)** for high-reasoning clinical diagnostics on a standard CPU.
*   **Automated Evaluation (GenAIOps)**: Implements an **"LLM-as-a-Judge"** framework to score Groundedness and prevent hallucinations, a core requirement of the Azure AI-300 credential.
*   **Local Sovereignty**: Designed for sensitive medical data; all inference and storage occur locally via **Ollama**.

## 🧠 Technical Decision Log


| Decision | Selection | Reasoning |
| :--- | :--- | :--- |
| **LLM (Reasoning)** | **Phi-4 (14B)** | Chosen for its high Reasoning Density. Despite being a "small" model, its performance on clinical logic and complex "if-then" medical instructions rivals much larger models while staying CPU-efficient. |
| **VLM (Vision)** | **Moondream** | A tiny but powerful Vision-Language Model. It was used to "verbalize" patient photos into clinical text, allowing a text-only vector database to effectively "search" image content. |
| **Chunk Size** | **1000 Chars** | Optimized for Semantic Completeness. Medical guidelines typically define a condition or drug protocol within 150-200 words. This size ensures a full clinical rule stays in one piece. |
| **Chunk Overlap** | **100 Chars** | Provides Contextual Insurance. A 10% overlap prevents "sentence shredding," ensuring that critical "if/then" boundaries are not lost between two data chunks. |
| **Embedding** | **all-MiniLM-L6-v2** | Selected for Latency vs. Accuracy. It is a lightweight, 384-dimensional model that provides fast similarity searches on a standard laptop CPU without sacrificing medical retrieval quality. |
| **Eval Judge** | **Phi-3.5 Mini** | Used as an Independent Auditor. By using a different model for evaluation, we ensure the judge isn't "grading its own homework," providing a more objective Groundedness score. |

## 🏗️ Architecture
1.  **Ingestion & Chunking**: Parses `acne_guidelines.pdf` into 1000-character chunks with 10% overlap to preserve clinical semantic context.
2.  **Vector Storage**: Uses **ChromaDB** with `all-MiniLM-L6-v2` embeddings for fast, CPU-efficient similarity search.
3.  **Vision Bridge**: Patient photos are pre-processed (resized via Pillow) and converted into clinical text descriptions by **Moondream**.
4.  **Grounded Generation**: **Phi-4** generates a diagnosis by synthesizing patient data only with retrieved guidelines, enforced by system metaprompting.

## 🛠️ Tech Stack
*   **Inference Engine**: Ollama (phi4, moondream)
*   **Vector Database**: ChromaDB
*   **Orchestration**: Python 3.11, LangChain (Text Splitters)
*   **Evaluation**: LLM-as-a-Judge (Automated Groundedness Scoring)
*   **Automation**: GitHub Actions (via Self-Hosted Local Runner)

## 🚀 Getting Started

### 1. Prerequisites
```powershell
# Ensure Ollama is running with the required models
ollama pull phi4
ollama pull moondream
ollama pull phi3.5
```

### 2. Installation
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Running the Pipeline
```powershell
# 1. Index the guidelines
python ingest.py
python store.py

# 2. Run clinical query (supports Text + Image)
python query.py

# 3. Run AI-300 Evaluation
python eval.py
```

## 📊 Evaluation Results
The system is evaluated against a **Golden Dataset** (`test_cases.json`) to ensure medical safety.
*   **Average Groundedness Score**: 2.7 / 5.0
*   **Strategy**: Automated auditing using **Phi-3.5** to verify that all diagnostic advice is strictly present in the source PDF.

---
*Disclaimer: This project is for educational purposes as part of the AI-300 study path and is not a substitute for professional medical advice.*

