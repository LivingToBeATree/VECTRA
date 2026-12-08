# VECTRA

Voice-based library assistant for Universitas Diponegoro.

Pipeline: speech-to-text (Faster-Whisper) → retrieval (Chroma) → structured
answer generation (Gemini) → text-to-speech (Supertonic).

## Backend

### Prerequisites

- Python 3.11+
- A Gemini API key

### Setup

```powershell
cd backend
python -m venv ..\.venv
..\.venv\Scripts\Activate.ps1
pip install -r requirement.txt -r requirement-dev.txt
Copy-Item .env.example .env
# Set GEMINI_API_KEY in backend\.env
```

### Load the knowledge base

```powershell
cd backend
python -m ingestion.load_qa --csv data/qa.csv --reset
```

The bundled `data/qa.csv` contains English question/answer pairs.

### Run the API

```powershell
cd backend
uvicorn service.main:app --reload
```

### Run the tests

```powershell
cd backend
python -m pytest
```

### Endpoints

- `GET /health`
- `POST /api/stt` — multipart upload, returns `{language, text}`
- `POST /api/answer` — `{question}` (or legacy `{text}`), returns
  `{confidence, text_answer, duration, audio_base64}`

See [`backend/docs/API.md`](backend/docs/API.md) for the full contract and
configuration table.
