import json
from types import SimpleNamespace

import ingest
import rag


class FakeCollection:
    def __init__(self, size):
        self.size = size

    def count(self):
        return self.size

    def query(self, query_texts, n_results):
        self.asked_for = n_results
        return {"documents": [["Knows Python."]], "metadatas": [[{"title": "Skills", "section": "skills"}]]}


def ask(monkeypatch, reply):
    calls = []

    def create(**params):
        calls.append(params)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

    groq = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(rag, "_get_groq_client", lambda: groq)
    monkeypatch.setattr(rag, "_get_collection", lambda: FakeCollection(5))
    return rag.answer_question("What does he know?", "Krishna", "Developer", "k@example.com"), calls[0]


def test_answer_is_grounded_in_the_retrieved_text(monkeypatch):
    result, params = ask(monkeypatch, "<think>hidden</think>Python.")
    assert result == {"answer": "Python.", "sources": ["Skills"]}
    assert "[Skills] Knows Python." in params["messages"][0]["content"]


def test_empty_answer_uses_the_fallback(monkeypatch):
    assert ask(monkeypatch, None)[0]["answer"] == rag.FALLBACK_ANSWER


def test_small_index_is_sent_whole_and_a_large_one_is_not(monkeypatch):
    for size, expected in [(20, 20), (100, rag.TOP_K)]:
        collection = FakeCollection(size)
        monkeypatch.setattr(rag, "_get_collection", lambda: collection)
        rag.retrieve("projects")
        assert collection.asked_for == expected


def test_every_project_in_the_data_file_gets_a_chunk():
    data = json.loads(ingest.DATA_PATH.read_text(encoding="utf-8"))
    chunks = ingest.build_chunks(data)
    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids))
    assert {p["id"] for p in data["projects"]} <= set(ids)
