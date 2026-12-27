import pytest
import resend

import main

FORM = {"name": "Asha", "email": "asha@example.com", "message": "Hello there"}


@pytest.fixture
def outbox(monkeypatch):
    sent = []
    monkeypatch.setattr(resend.Emails, "send", sent.append)
    return sent


def test_contact_sends_one_email_to_the_owner(client, outbox):
    assert client.post("/contact", json=FORM).json() == {"status": "sent"}
    assert len(outbox) == 1
    assert outbox[0]["to"] == ["owner@example.com"]
    assert outbox[0]["reply_to"] == "asha@example.com"
    assert "Hello there" in outbox[0]["text"]


def test_contact_name_cannot_add_email_headers(client, outbox):
    client.post("/contact", json={**FORM, "name": "Asha\r\nBcc: other@example.com"})
    assert "\n" not in outbox[0]["subject"] and "\r" not in outbox[0]["subject"]


@pytest.mark.parametrize("change", [{"email": "not-an-email"}, {"name": ""}, {"message": "x" * 1001}])
def test_contact_rejects_bad_input(client, outbox, change):
    assert client.post("/contact", json={**FORM, **change}).status_code == 422
    assert outbox == []


def test_contact_reports_a_failed_delivery(client, monkeypatch):
    def fail(payload):
        raise RuntimeError("Resend is down")
    monkeypatch.setattr(resend.Emails, "send", fail)
    assert client.post("/contact", json=FORM).status_code == 502


def test_contact_is_limited_per_visitor(client, outbox):
    codes = [client.post("/contact", json=FORM, headers={"X-Forwarded-For": "1.1.1.1"}).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    assert client.post("/contact", json=FORM, headers={"X-Forwarded-For": "2.2.2.2"}).status_code == 200


def test_chat_returns_the_answer(client, monkeypatch):
    monkeypatch.setattr(main, "answer_question", lambda **kw: {"answer": kw["question"].upper(), "sources": ["About"]})
    assert client.post("/chat", json={"message": "hi"}).json() == {"answer": "HI", "sources": ["About"]}
    assert client.post("/chat", json={"message": "x" * 301}).status_code == 422


def test_chat_hides_the_error_when_the_ai_fails(client, monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("secret detail")
    monkeypatch.setattr(main, "answer_question", fail)
    response = client.post("/chat", json={"message": "hi"})
    assert response.status_code == 503
    assert "secret" not in response.text


@pytest.mark.parametrize("origin, allowed", [
    ("https://site.example.com", True),
    ("https://portfolio-krishna009.vercel.app", True),
    ("https://portfolio-git-main-krishna009.vercel.app", True),
    ("https://someone-else.vercel.app", False),
])
def test_only_the_portfolio_site_may_call_the_api(client, origin, allowed):
    response = client.get("/health", headers={"Origin": origin})
    assert ("access-control-allow-origin" in response.headers) is allowed
