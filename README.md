# Portfolio chatbot backend

FastAPI service that answers visitor questions about Krishna using RAG:
local embeddings (Chroma's built-in ONNX MiniLM model) → Chroma vector
search → a Groq-hosted LLM (`GROQ_MODEL`, default `qwen/qwen3.8-27b`) for
generation. A `/contact` endpoint forwards visitor messages via Resend.

## 1. Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Fill in `.env`: `GROQ_API_KEY` (https://console.groq.com/keys),
`RESEND_API_KEY` (https://resend.com/api-keys) and `OWNER_EMAIL`. The server
refuses to start if any of these are missing. See `.env.example` for the
optional `GROQ_MODEL`, `FRONTEND_ORIGIN_REGEX` and `CONTACT_FROM`.

## 2. Build the vector index

Run this once, and again any time `data/portfolio_content.json` changes:

```bash
python ingest.py
```

This creates a `chroma_db/` folder on disk — that's your vector database,
no server required.

`data/portfolio_content.json` is a copy of what's in the React app's
`src/data/portfolioData.js`. Keep the two in sync by hand for now — if the
bio, skills, or projects change on the site, update this JSON and re-run
`ingest.py`, or write a small build step that generates the JSON from the
JS file automatically.

## 3. Run the server

```bash
uvicorn main:app --reload --port 8000
```

Test it:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What backend frameworks does Krishna know?"}'
```

You should get back `{"answer": "...", "sources": [...]}`.

## 4. Deploying

Render (matches the rest of your stack): create a new Web Service pointing
at this folder, build command `pip install -r requirements.txt && python
ingest.py`, start command `uvicorn main:app --host 0.0.0.0 --port $PORT`,
and set `GROQ_API_KEY`, `RESEND_API_KEY`, `OWNER_EMAIL` and
`FRONTEND_ORIGIN` (your deployed portfolio URL) as environment variables.
By default `FRONTEND_ORIGIN_REGEX` allows only this portfolio's own Vercel
deployments (`portfolio-*-krishna009.vercel.app`); override it if the Vercel
project moves. Python version
comes from `.python-version`.

Note: Render's free tier filesystem is ephemeral on redeploy, so the build
command re-runs `ingest.py` every deploy to rebuild `chroma_db/` — that's
fine here since indexing takes seconds, not something you'd want for a
large document store.

## Notes on the guardrails

- The system prompt in `rag.py` restricts answers to retrieved context only,
  and tells the model to say "I don't have that information" rather than
  guess — test this with a few off-topic questions before you ship it.
- `/chat` is rate-limited to 10 requests/minute per IP plus 100/minute
  overall, and `/contact` to 3/hour per IP plus 30/hour overall (`slowapi`).
  The visitor IP is read from `X-Forwarded-For` because the app runs behind
  Render's proxy.
- Messages are capped at 300 characters — enough for a real question,
  short enough to keep prompt-injection room limited and token costs low.

## Next step

The frontend chat widget (React component matching your portfolio's
"blueprint" theme) calls `POST /chat` with `{"message": "..."}` and renders
`answer`. Ask for that whenever you're ready to build it.
