🏥 Multimodal Medical RAG: Clinical Dermatology Assistant

An AI-300 Aligned Generative AI Solution for CPU-Only Environments

This repository showcases a production-grade Retrieval-Augmented Generation (RAG) pipeline developed on a Windows laptop without a GPU. It simulates the Azure AI Foundry architecture to provide a multimodal diagnostic tool that analyzes patient symptoms and clinical photos against official medical guidelines.

🌟 Project Highlights (AI-300 Alignment)

Multimodal "Skillset" Ingestion: Employs a vision-to-text "image verbalization" strategy using Moondream, mirroring Azure AI Search cognitive skills.
Small Language Model (SLM) Optimization: Leverages Microsoft Phi-4 (14B) for high-reasoning clinical diagnostics on a standard CPU.
Automated Evaluation (GenAIOps): Implements an "LLM-as-a-Judge" framework to score Groundedness and prevent hallucinations, a core requirement of the Azure AI-300 credential.
Local Sovereignty: Designed for sensitive medical data; all inference and storage occur locally via Ollama.

🏗️ Architecture

Ingestion & Chunking: Parses acne_guidelines.pdf into 1000-character chunks with 10% overlap to preserve clinical semantic context.
Vector Storage: Uses ChromaDB with all-MiniLM-L6-v2 embeddings for fast, CPU-efficient similarity search.
Vision Bridge: Patient photos are pre-processed (resized via Pillow) and converted into clinical text descriptions by Moondream.Grounded Generation: Phi-4 generates a diagnosis by synthesizing patient data only with retrieved guidelines, enforced by system metaprompting.

🛠️ Tech Stack

Inference Engine: Ollama (phi4:14b-q4_K_M, moondream)
Vector Database: ChromaDB
Orchestration: Python 3.11, LangChain (Text Splitters)
Evaluation: LLM-as-a-Judge (Automated Groundedness Scoring)
Automation: GitHub Actions (via Self-Hosted Local Runner)

🚀 Getting Started

1. Prerequisites
powershell
# Ensure Ollama is running with the required models
ollama pull phi3.5
ollama pull phi4:14b-q4_K_M
ollama pull moondream

2. Installation
python -m venv venv
.\venv\Scripts\Activate
pip install -r requirements.txt

3. Running the Pipeline
powershell
# 1. Index the guidelines
python ingest.py
python store.py

# 2. Run clinical query (supports Text + Image)
python query.py

# 3. Run AI-300 Evaluation
python eval.py

📊 Evaluation Results
The system is evaluated against a Golden Dataset (test_cases.json) to ensure medical safety.
Average Groundedness Score: 2.7 / 5.0
Strategy: Automated auditing using Phi-3.5 to verify that all diagnostic advice is strictly present in the source PDF.


### 🧠 Technical Decision Log

| Decision | Selection | Reasoning |
| :--- | :--- | :--- |
| **LLM (Reasoning)** | **Phi-4 (14B)** | High reasoning density for clinical logic on CPU. |
| **VLM (Vision)** | **Moondream** | Verbalizes photos into text for search compatibility. |
| **Chunk Size** | **1000 Chars** | Ensures clinical rules (150-200 words) stay intact. |
| **Chunk Overlap** | **100 Chars** | 10% overlap prevents "sentence shredding" of medical context. |
| **Embedding** | **all-MiniLM-L6-v2** | Lightweight, fast CPU-based similarity search. |
| **Eval Judge** | **Phi-3.5 Mini** | Acts as an independent auditor to prevent "self-grading." |
