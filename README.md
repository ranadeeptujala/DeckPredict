# DeckPredict

**A fun poker-style prediction side project** — train toy models on a standard 52-card deck, then call a tiny API: *“what card is this?”* and *“what’s left to deal next?”*

| Poker-ish idea | Endpoint | What it does |
|----------------|----------|----------------|
| Name a card from rank + suit | `POST /predict/card` | Classifier over all 52 cards |
| Cards already seen (flop, burnt, dealt) | `POST /predict/card/next` | Suggests a next card from what’s **not** in `history` |

This is **not** hand equity, GTO, or a casino tool — just XGBoost + FastAPI practice dressed up for poker night curiosity. Repo folder `xgboost-fastapi` is fine; the app title in **`/docs`** is **DeckPredict**.

**Architecture:** [diagram below](#architecture) (Mermaid + plain-text).

---

## Architecture

```mermaid
flowchart TB
  classDef client fill:#DBEAFE,stroke:#2563EB,stroke-width:2px,color:#1E40AF
  classDef ui fill:#E0E7FF,stroke:#4F46E5,stroke-width:2px,color:#312E81
  classDef serve fill:#D1FAE5,stroke:#059669,stroke-width:2px,color:#065F46
  classDef bundle fill:#CCFBF1,stroke:#0D9488,stroke-width:2px,color:#115E59
  classDef disk fill:#FFEDD5,stroke:#EA580C,stroke-width:2px,color:#9A3412
  classDef train fill:#EDE9FE,stroke:#7C3AED,stroke-width:2px,color:#5B21B6
  classDef cloud fill:#FCE7F3,stroke:#DB2777,stroke-width:2px,color:#9D174D
  classDef config fill:#F3F4F6,stroke:#6B7280,stroke-width:1px,color:#374151

  subgraph clients [Clients]
    direction LR
    SW["Swagger /docs"]
    RUI["React UI ui/"]
    API["curl and apps"]
  end

  subgraph serving [Request path]
    direction LR
    RS["run_server.py"]
    UV["Uvicorn"]
    MAIN["app/main.py FastAPI"]
    RS --> UV --> MAIN
  end

  subgraph bundles [Inference]
    direction LR
    CB["card_bundle"]
    NC["next_card_bundle"]
  end

  subgraph artifacts [Local artifacts]
    direction LR
    AC["artifacts/cards/model.joblib"]
    AN["artifacts/next_card/model.joblib"]
  end

  subgraph train_local [Train locally]
    direction LR
    TC["train_cards.py"]
    TN["train_next_card.py"]
  end

  subgraph train_cloud [AWS optional]
    direction LR
    CFG["aws_config.env"]
    LAUNCH["launch_cards_training_job.py"]
    SM["SageMaker XGBoost"]
    UP["upload_models_to_s3.py"]
    S3[("S3 models prefix")]
    CFG -.-> LAUNCH
    CFG -.-> UP
    LAUNCH --> SM
    SM -->|sync| AC
    AC --> UP
    AN --> UP
    UP --> S3
  end

  SW --> MAIN
  RUI -->|HTTP port 8000| MAIN
  API --> MAIN
  MAIN --> CB
  MAIN --> NC
  CB --> AC
  NC --> AN
  RS -.->|no card model| TC
  TC --> AC
  TN --> AN
  S3 -.->|LOAD_MODELS_FROM_S3| CB
  S3 -.->|LOAD_MODELS_FROM_S3| NC

  class SW,API client
  class RUI ui
  class RS,UV,MAIN serve
  class CB,NC bundle
  class AC,AN disk
  class TC,TN train
  class LAUNCH,SM,UP,S3 cloud
  class CFG config
```

| Flow | What happens |
|------|----------------|
| **React UI** | `npm run dev` in `ui/` (port **5173**) calls the API on **8000** via CORS (`/health`, `/predict/*`). |
| **Serve** | `run_server.py` may run `train_cards.py` once, then Uvicorn loads bundles from `artifacts/` (optionally refreshing from S3). |
| **Predict** | `POST /predict/card` uses 6 features; `POST /predict/card/next` uses up to 24 features from `history`. |
| **Cloud train** | SageMaker job writes the card pack; `--sync` copies into `artifacts/cards/`. Next-card is local-only today. |
| **S3** | `upload_models_to_s3.py` pushes both packs; enable download in `aws_config.env` before startup. |

Plain-text view (when Mermaid does not render):

```text
                         CLIENTS                    REQUEST PATH
                    ┌─────────────────┐    ┌──────────────────────────────┐
                    │ Swagger  /docs  │───▶│ run_server → Uvicorn → API   │
                    │ React UI :5173  │───▶│         (FastAPI :8000)        │
                    │ curl / apps     │    └──────────────┬───────────────┘
                    └─────────────────┘                   │
                                                          ▼
                       INFERENCE              ┌───────────────────────┐
                    ┌──────────┬──────────┐     │ card_bundle           │
                    │ 6 feat   │ 24 feat  │◀────│ next_card_bundle      │
                    └────┬─────┴────┬─────┘     └───────────────────────┘
                         ▼          ▼
                    ┌─────────────────────────┐
                    │ artifacts/cards         │
                    │ artifacts/next_card     │◀── train_cards.py / train_next_card.py
                    └───────────┬─────────────┘◀── SageMaker (--sync, cards only)
                                │
              upload_models_to_s3.py
                                ▼
                    ┌─────────────────────────┐
                    │ S3  xgboost-fastapi/    │─── LOAD_MODELS_FROM_S3 ──▶ bundles
                    │     models/             │
                    └─────────────────────────┘
                              ▲
                    aws_config.env (bucket, role, flags)
```

---

## Quick start

```bash
cd xgboost-fastapi
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_cards.py
python train_next_card.py    # optional, for /predict/card/next
python run_server.py
```

Open **http://127.0.0.1:8000/docs** or the **React UI** (below).

**macOS:** `brew install libomp` if XGBoost fails to load.

---

## React UI

Poker-themed frontend in **`ui/`** (Vite + React + TypeScript).

```bash
# Terminal 1 — API
python run_server.py

# Terminal 2 — UI
cd ui
npm install
npm run dev
```

Open **http://127.0.0.1:5173** — tabs for **Name a card** and **What’s next?** with probability bars.

Optional: set `VITE_API_BASE` in `ui/.env` if the API is not on `http://127.0.0.1:8000`.

---

## Run the server

Use **`run_server.py`** as the main entrypoint. It is the recommended way to start the API from a terminal, IDE, or notebook.

```bash
# from the project root, with .venv activated
python run_server.py
```

### What it does

1. **Card model check** — If `artifacts/cards/model.joblib` is missing, it runs `train_cards.py` once, then continues. It does **not** auto-train the next-card model; run `train_next_card.py` yourself if you need `POST /predict/card/next`.
2. **Starts Uvicorn** — Binds **`0.0.0.0:8000`** (reachable on your machine at `127.0.0.1:8000`).
3. **Prints URLs** — Interactive API docs and health:

| URL | Purpose |
|-----|---------|
| http://127.0.0.1:8000/docs | Swagger UI (try endpoints in the browser) |
| http://127.0.0.1:8000/health | Which models loaded (`card_model_loaded`, `next_card_model_loaded`) |

Stop the server with **Ctrl+C** in the same terminal.

### Models at startup

On boot, the app loads whatever is on disk under `artifacts/cards/` and `artifacts/next_card/`. Missing folders are OK: `/health` shows `false` for that model and the matching predict route returns an error until you train (or pull artifacts from SageMaker / S3).

Optional **S3 download on startup** (see [S3 model storage](#s3-model-storage)): set `LOAD_MODELS_FROM_S3=true` in `sm_training/aws_config.env` before running `run_server.py`.

### Alternative: Uvicorn directly

Equivalent if models already exist and you do not need the auto-train step:

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Change port with Uvicorn’s `--port` flag (there is no CLI flag on `run_server.py` today).

### Spyder / Jupyter

If you run `run_server.py` inside Spyder or Jupyter, an **async event loop is already running**, so the script starts Uvicorn in a **background subprocess** and prints its PID. Use that PID to stop the server (`kill <pid>` on macOS/Linux). Do **not** call `uvicorn.run(...)` interactively in the IPython console—it often fails there; always use `run_server.py`.

---

## Models

| Model | Train | Artifacts | API |
|-------|--------|-----------|-----|
| **Card classifier** | `train_cards.py` | `artifacts/cards/` | `POST /predict/card` |
| **Next card** | `train_next_card.py` | `artifacts/next_card/` | `POST /predict/card/next` |

**Card model:** 6 features → 52 classes (AH … KS) — e.g. “seven of hearts” in, card code out.  
**Next card:** 24 features from `history` → 52 classes — pass cards already on the table; already-seen ranks/suits are excluded from the prediction.

**Files:** `model.joblib` + `meta.json` (joblib/pickle-style serialization).

---

## API

| Method | Path | Body |
|--------|------|------|
| GET | `/health` | — |
| GET | `/meta/cards` | — |
| GET | `/meta/cards/next` | — |
| POST | `/predict/card` | `{"rank": "7", "suit": "hearts"}` |
| POST | `/predict/card/next` | `{"history": ["7H", "AS", "10D"]}` |

**Card codes in `history`:** `7H`, `AS`, `10D`, `KC` (rank + H/D/C/S) — think “cards already face-up or in the muck.”

**Example — three cards out, what gets dealt next?** (toy guess, not odds):

```bash
curl -s -X POST http://127.0.0.1:8000/predict/card/next \
  -H 'Content-Type: application/json' \
  -d '{"history": ["7H", "AS", "10D"]}'
```

**Example — classify a single card:**

```bash
curl -s -X POST http://127.0.0.1:8000/predict/card \
  -H 'Content-Type: application/json' \
  -d '{"rank": "A", "suit": "spades"}'
```

---

## AWS SageMaker (cards only)

```bash
pip install -r requirements-sagemaker.txt
cp sm_training/aws_config.env.example sm_training/aws_config.env
# Edit bucket + SAGEMAKER_ROLE_ARN (gitignored)

python sm_training/launch_cards_training_job.py --local
# Cloud (opt-in): UPLOAD_TRAINING_DATA_TO_S3=true in aws_config.env, then:
# python sm_training/launch_cards_training_job.py --aws --sync
```

By default everything stays **local**: `model.joblib` under `artifacts/`, `train.csv` under `sm_training/cards_data/`. SageMaker runs only with `--aws` or `UPLOAD_TRAINING_DATA_TO_S3=true`.

**IAM role:** `./sm_training/create_sagemaker_role.sh` (uses local `sm_training/iam/` — gitignored) or IAM Console → SageMaker **Training** role.

---

## S3 model storage (optional)

Defaults in `aws_config.env.example` keep **local** copies only:

```env
STORE_MODELS_LOCALLY=true
LOAD_MODELS_FROM_S3=false
UPLOAD_MODELS_TO_S3=false
UPLOAD_TRAINING_DATA_TO_S3=false
```

| File | Local path | S3 when opted in |
|------|------------|------------------|
| Card model | `artifacts/cards/model.joblib` | `upload_models_to_s3.py` |
| Next-card model | `artifacts/next_card/model.joblib` | same |
| Card training CSV | `sm_training/cards_data/train.csv` | SageMaker `--aws` job only |

To push joblib to S3:

```bash
# set UPLOAD_MODELS_TO_S3=true in aws_config.env
python upload_models_to_s3.py
```

Paths: `s3://<bucket>/xgboost-fastapi/models/{cards,next_card}/model.joblib`

To pull models at API startup:

```env
LOAD_MODELS_FROM_S3=true
MODEL_S3_PREFIX=xgboost-fastapi/models
```

---

## Project layout

| Path | Purpose |
|------|---------|
| `train_cards.py` | Local card training |
| `train_next_card.py` | Local next-card training |
| `run_server.py` | Train card model if needed, then start API ([details](#run-the-server)) |
| `ui/` | React UI for `/predict/card` and `/predict/card/next` |
| `sm_training/launch_cards_training_job.py` | SageMaker cards |
| `upload_models_to_s3.py` | Push joblib to S3 |

---

## Spyder

- Interpreter: **`.venv/bin/python`**
- Run **`run_server.py`** — see [Run the server](#run-the-server) (subprocess + PID behavior)
- SageMaker: `!pip install -r requirements-sagemaker.txt` from the project directory

---

## Push to GitHub safely

**Never commit:** `sm_training/aws_config.env`, `sm_training/iam/`, `.env`, keys, `artifacts/` (see `.gitignore`).

**Do not put in the repo or README:** real S3 bucket names, `arn:aws:…` role ARNs, access keys, or account IDs. Use placeholders in `aws_config.env.example` only; keep real values in **`aws_config.env`** on your machine.

CLI tools redact bucket names in logs by default. For local debugging only: `LOG_AWS_RESOURCES=true` in `aws_config.env`.

**API responses** never include AWS config — only predictions and model meta.

```bash
git init
git add .
git status   # no secrets, no artifacts
git commit -m "DeckPredict: fun poker-themed card prediction API"
```

---

## License

Fun / learning / demo only — not for real-money play or cheating at the table. Add a license if you open-source.