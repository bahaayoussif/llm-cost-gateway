# LLM Cost Gateway

**Portfolio role:** AI Solution Architect

A proxy in front of language models that routes each request to a cheap or expensive tier, caches repeated and reworded requests (exact match, then a Chroma semantic cache), and reports spend per product feature against an all-expensive baseline.

Stack: Python, FastAPI, React (Vite).

## Run it

Backend (Python 3.10+):

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Frontend (Node 18+), in a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The dev server forwards `/api` calls to the backend on port 8000.
Interactive API docs are at http://localhost:8000/docs.

Tests:

```bash
cd backend && pytest
```

## Run it with Docker

```bash
docker compose up --build
```

Open http://localhost:8080 (API docs at http://localhost:8000/docs). The
Docker files were written carefully but could not be built in the environment
that produced this project, so treat the first build as a test.

## How it works

- `app/gateway.py`: routing rules, exact-match cache with expiry, cost ledger, providers.
- `app/semantic_cache.py`: Chroma vector cache that reuses an answer when a new prompt is close in meaning to an earlier one.
- `prices.yaml`: tiers, prices, routing thresholds, cache settings (`cache.semantic`). `prices.ollama.yaml`: the same for open-source models.
- `app/main.py`: `POST /api/chat`, `GET /api/stats`, `POST /api/replay-sample`, `POST /api/reset`, `GET /api/config`.
- `scripts/replay.py`: replays a prompt file and prints the savings.

## Use real data

The project runs immediately on a small bundled sample. To switch to real data:

Open-source models through [Ollama](https://ollama.com):

```bash
ollama pull llama3.2:1b && ollama pull llama3.2
cd backend
PRICES_FILE=prices.ollama.yaml uvicorn app.main:app --reload
```

With Docker: `PRICES_FILE=prices.ollama.yaml docker compose --profile llm up --build`, then pull the two models with `docker compose exec ollama ollama pull ...`.

Local models have no per-token bill, so the prices in `prices.ollama.yaml` stand for your own compute cost and are **example values**: replace them with your estimate.

Semantic cache settings live under `cache.semantic` in the prices file: `embedding: minilm` (a small open-source model Chroma downloads once) or `hash` (no download, word overlap only), and `max_distance` (lower is stricter). Set `CHROMA_PATH` to keep the cache on disk, or `CHROMA_HOST` to use a Chroma server.

To measure on public prompts, export the first user message of each conversation from a set such as **LMSYS-Chat-1M** to a text file and run `python scripts/replay.py --prompts yourfile.txt --semantic minilm`.

## What is real and what is not

- Out of the box it uses a **mock model and example prices**. Every dollar figure is illustrative until you put real numbers in the prices file.
- **A semantic cache can return the answer to a subtly different question.** Tune `max_distance` on your own prompts before trusting it, and keep it off for anything where a wrong answer is costly.
- The semantic cache only handles single-turn prompts; conversations with history always go to the model or the exact cache.
- The tests use the `hash` embedder so nothing is downloaded. The default `minilm` embedder, the Ollama path and a Chroma server were not exercised here.
- Token counts are estimated at four characters per token. The exact cache and the ledger are in memory and reset on restart.
- Routing is keyword- and length-based.
