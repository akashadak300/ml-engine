# 🤖 ML-Engine — Neural Mixture of Experts Backend

ML-Engine is a Python **FastAPI** microservice that powers the neural text transformation capabilities of the **Humanify** project. It utilizes an ensemble of **Masked Language Models (MLM)** based on Hugging Face's `RoBERTa` architecture, combined with **NLTK VADER sentiment analysis**, to generate context-aware, emotionally resonant synonym replacements.

---

## ✨ What It Does

When Humanify's Neural Mode is enabled, ML-Engine receives requests containing a sentence, a target word to replace, and a desired tone (e.g., *academic*, *formal*, *informal*, *positive*, *persuasive*, or *emphatic*).

The backend executes a multi-stage AI reasoning pipeline:
1. **🎭 Mixture of Experts (MoE)**: Loads specialized RoBERTa experts trained/fine-tuned on distinct corpora:
   - **`agnews` Expert**: Optimized for formal, structured news and analytical writing.
   - **`bbc` Expert**: Optimized for narrative and conversational journalism.
   - **`wiki10` Expert**: Optimized for academic, encyclopedic, and technical precision.
   - *Fallback*: If local fine-tuned weights aren't found in the `./models` directory, it automatically falls back to standard `roberta-base` weights.
2. **🎯 Masked Prediction**: Replaces the target token in the sentence with `<mask>` and queries all loaded expert models for probability distributions over potential replacements.
3. **📊 Dynamic Context-Aware Weighting**: Dynamically boosts the softmax scores of specific experts based on the requested tone (e.g., boosting `wiki10` by 1.5x for *academic* requests).
4. **💖 VADER Sentiment Boosting**: Analyzes candidate synonyms using the NLTK VADER lexicon. For positive or emphatic tones, words with high compound sentiment polarity scores are boosted up to 2x.
5. **🏆 Soft-Voting Scoreboard**: Combines weighted scores across all experts and returns the top 3 highest-ranked synonyms.

---

## 📥 Downloading the Fine-Tuned Models

To utilize the custom fine-tuned RoBERTa expert models (`humanify-roberta-agnews`, `humanify-roberta-bbc`, and `humanify-roberta-wiki10`), download the model weights from the official Google Drive link below:

🔗 **[Download ML-Engine Models (Google Drive)](https://drive.google.com/drive/folders/1g3x9jr7xrMNGzDqDqxp5wR8UL1Fdsu1k?usp=drive_link)**

After downloading, extract and place the downloaded folders directly inside the `models/` directory inside this project:
```text
ml-engine/
└── models/
    ├── humanify-roberta-agnews/
    ├── humanify-roberta-bbc/
    └── humanify-roberta-wiki10/
```
*(Note: If these folders are not present, the server will seamlessly default to downloading and using standard Hugging Face `roberta-base` weights online).*

---

## 🚀 How to Activate on Localhost

### Option A: ⚡ Automated One-Click Launch (`run_all.sh`)
An automated script, **`run_all.sh`**, is included directly inside this directory (and across every project folder). You can launch the entire setup effortlessly by running:
```bash
./run_all.sh
```
**By running this single script, it does the rest of the job automatically:**
1. **Creates Python Virtual Environments**: Automatically initializes `venv_humanify_ml` (and `venv_whisper` for the backend pair) if missing.
2. **Installs Modules & Dependencies**: Automatically runs `pip install -r requirements.txt` and `npm install` for all workspace apps.
3. **Sets Up Databases & Configs**: Automatically pushes the SQLite database schema for the playlist summarizer and generates missing `.env` files.
4. **Starts All Services**: Launches both Next.js frontends (`3000`, `3001`) and FastAPI backends (`8000`, `8001`) in background threads with clean log routing.

> [!IMPORTANT]
> **What You Need to Provide**:
> - **Fine-Tuned Models**: Download the neural weights from the [Google Drive Link](https://drive.google.com/drive/folders/1g3x9jr7xrMNGzDqDqxp5wR8UL1Fdsu1k?usp=drive_link) and place them inside `ml-engine/models/`.
> - **API Keys**: Ensure you enter your `YOUTUBE_API_KEY` in `playlist-summarizer/.env` and provide an **OpenRouter API key** directly on the web UI when summarizing playlists.

---

### Option B: Running Standalone (Manual Setup)
To run only ML-Engine manually on port `8000`:
```bash
cd path/to/Projects/ml-engine

# Create & activate virtual environment
python3 -m venv venv_humanify_ml
source venv_humanify_ml/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start server
python app.py
```
Or directly with uvicorn:
```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```
Once running, you can access:
- **API Health / Base**: `http://localhost:8000`
- **Interactive Swagger Documentation**: `http://localhost:8000/docs`

---

## 🔑 Environment Variables & Keys

ML-Engine is **100% self-contained and offline-capable**. It requires **NO external API keys** or cloud credentials. All neural network inference occurs locally on your machine's CPU/GPU.

---

## 🔌 API Endpoint Reference

### `POST /api/predict`
Generates synonym suggestions for a target word within a sentence.

#### Request Body (JSON):
```json
{
  "sentence": "Artificial intelligence is an important technology for the future.",
  "target_word": "important",
  "tone": "academic"
}
```

#### Response Body (JSON):
```json
{
  "original_sentence": "Artificial intelligence is an important technology for the future.",
  "masked_sentence": "Artificial intelligence is an <mask> technology for the future.",
  "target": "important",
  "tone_requested": "academic",
  "predictions": [
    "essential",
    "critical",
    "vital"
  ]
}
```

---

## 💡 Code Improvements Made for Easier Running
- **Automated Script Inclusion**: Added a self-configuring `run_all.sh` launcher directly inside this folder for instant execution.
- **CORS Support Enabled**: Added FastAPI `CORSMiddleware` with `allow_origins=["*"]` in `app.py`. Previously, browser-based requests from `http://localhost:3000` or API testing tools would fail due to Cross-Origin Resource Sharing restrictions. This modification ensures seamless communication with any client.
