import json
import logging
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr, Field
import resend
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

load_dotenv()

from rag import answer_question, retrieve  # noqa: E402  (needs .env loaded first for GROQ_MODEL)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

REQUIRED_ENV_VARS = ["GROQ_API_KEY", "RESEND_API_KEY", "OWNER_EMAIL"]
missing = [name for name in REQUIRED_ENV_VARS if not os.environ.get(name)]
if missing:
    raise RuntimeError(
        f"Missing required environment variables: {', '.join(missing)}. "
        "Copy .env.example to .env (locally) or set them in your host's dashboard."
    )

resend.api_key = os.environ["RESEND_API_KEY"]
OWNER_EMAIL = os.environ["OWNER_EMAIL"]
CONTACT_FROM = os.environ.get("CONTACT_FROM", "Portfolio Contact <onboarding@resend.dev>")

DATA_PATH = Path(__file__).parent / "data" / "portfolio_content.json"
PROFILE = json.loads(DATA_PATH.read_text(encoding="utf-8"))

FRONTEND_ORIGIN = os.environ.get("FRONTEND_ORIGIN", "http://localhost:5173")
# Regex for extra allowed origins: only this portfolio's own Vercel project
# ("portfolio" under the "krishna009" scope), i.e. the production alias, the
# per-deployment URLs (portfolio-<hash>-krishna009) and branch previews
# (portfolio-git-<branch>-krishna009). Any other *.vercel.app site is refused.
# Override with FRONTEND_ORIGIN_REGEX; set it to an empty value to disable.
DEFAULT_ORIGIN_REGEX = r"https://portfolio(-[a-z0-9]{9}|-git-[a-z0-9-]+)?-krishna009\.vercel\.app"
FRONTEND_ORIGIN_REGEX = os.environ.get("FRONTEND_ORIGIN_REGEX", DEFAULT_ORIGIN_REGEX) or None

configured_origins = [
    origin.strip().rstrip("/")
    for origin in FRONTEND_ORIGIN.split(",")
    if origin.strip()
]
for default_origin in ["http://localhost:5173", "http://127.0.0.1:5173"]:
    if default_origin not in configured_origins:
        configured_origins.append(default_origin)


def client_ip(request: Request) -> str:
    """Real visitor IP. Behind Render's proxy, request.client is the proxy,
    so every visitor would share a single rate-limit bucket."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return get_remote_address(request)


def global_key(request: Request) -> str:
    return "global"


limiter = Limiter(key_func=client_ip)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the vector index and embedding model before serving, so the first
    # visitor after a cold start doesn't pay for it inside their chat request.
    try:
        retrieve("warm up")
        logger.info("Embedding model and vector index loaded")
    except Exception:
        logger.exception("Warm-up failed; the first chat request will retry")
    yield


app = FastAPI(title="Portfolio Chatbot API", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=configured_origins,
    allow_origin_regex=FRONTEND_ORIGIN_REGEX,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=300)


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]


class ContactRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    email: EmailStr
    message: str = Field(min_length=1, max_length=1000)


class ContactResponse(BaseModel):
    status: str = "sent"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
@limiter.limit("10/minute")
# Overall cap across all visitors, so spoofed/rotating IPs can't drain the Groq quota.
@limiter.limit("100/minute", key_func=global_key)
def chat(request: Request, body: ChatRequest):
    try:
        return answer_question(
            question=body.message,
            profile_name=PROFILE["name"],
            profile_role=PROFILE["role"],
            profile_email=PROFILE["email"],
        )
    except Exception:
        logger.exception("Chat request failed")
        raise HTTPException(
            status_code=503,
            detail="The assistant is temporarily unavailable. Please try again shortly.",
        )


@app.post("/contact", response_model=ContactResponse)
@limiter.limit("3/hour")
@limiter.limit("30/hour", key_func=global_key)
def contact(request: Request, body: ContactRequest):
    # Sanitize name to prevent email header injection
    sanitized_name = re.sub(r"[\r\n]+", " ", body.name).strip()

    try:
        resend.Emails.send({
            "from": CONTACT_FROM,
            "to": [OWNER_EMAIL],
            "reply_to": body.email,
            "subject": f"Portfolio contact: message from {sanitized_name}",
            "text": f"From: {sanitized_name} <{body.email}>\n\n{body.message}",
        })
    except Exception:
        logger.exception("Resend delivery failed")
        raise HTTPException(
            status_code=502,
            detail="Failed to send message. Please try again later.",
        )

    return {"status": "sent"}
