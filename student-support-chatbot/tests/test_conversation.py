"""MOCKED: any embedding, retrieval or Ollama call fails the test."""
import pytest
from app import core

@pytest.fixture(autouse=True)
def no_model(monkeypatch):
    def fail(*a): raise AssertionError("RAG or Ollama was called")
    for name in ("embed", "retrieve", "ollama"):
        monkeypatch.setattr(core, name, fail)

@pytest.mark.parametrize("message,expected", [
    ("hi", "Hello"), ("good morning", "Hello"), ("good afternoon", "Hello"),
    ("how are you?", "doing well"), ("hi, how are you?", "doing well"),
    ("stop", "I'll stop"), ("stop telling", "I'll stop"), ("never mind", "I'll stop"),
    ("That’s enough.", "I'll stop"), ("leave it", "I'll stop"), ("cancel", "I'll stop"),
    ("thanks", "You're welcome"), ("okay", "Alright"), ("bye", "Goodbye")])
def test_small_talk(message, expected):
    r = core.answer(message)
    assert r["type"] == "smalltalk" and expected in r["answer"] and not r["sources"]

@pytest.mark.parametrize("message", ["hi, I want to die", "stop, I keep hurting myself", "bye, I want to end my life"])
def test_crisis_beats_small_talk(message):
    assert core.answer(message)["type"] == "crisis"

def test_real_question_is_not_small_talk():
    assert core.small_talk("hi, I am stressed about my exams") is None
    assert core.small_talk("How do I stop procrastinating?") is None
