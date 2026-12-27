"""
Groq, Resend and the embedding model are never called in tests. The variables
are set before the app is imported, and load_dotenv() never overrides them, so
a real .env is not used.
"""

import os
import sys
from pathlib import Path

os.environ.update({
    "GROQ_API_KEY": "test-key",
    "GROQ_MODEL": "qwen/test-model",
    "RESEND_API_KEY": "test-key",
    "OWNER_EMAIL": "owner@example.com",
    "CONTACT_FROM": "Portfolio <from@example.com>",
    "FRONTEND_ORIGIN": "https://site.example.com",
})
os.environ.pop("FRONTEND_ORIGIN_REGEX", None)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import resend
from fastapi.testclient import TestClient

import main
import rag


@pytest.fixture(autouse=True)
def no_outside_services(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("A test tried to reach an outside service")

    monkeypatch.setattr(resend.Emails, "send", blocked)
    monkeypatch.setattr(rag, "_get_groq_client", blocked)
    monkeypatch.setattr(rag, "_get_collection", blocked)
    main.limiter.reset()


@pytest.fixture
def client():
    return TestClient(main.app)   # not used as a context manager: the model warm-up must not run
