from app import core

def test_ontology_classifies_and_expands():
    info = core.knowledge(core.classify("I am stressed about my exam"))
    assert info["concerns"] == ["stress"]
    assert {"exam_stress.md", "time_management.md"} <= set(info["documents"])

def test_referral_relationship():
    assert core.knowledge(["services"])["referrals"] == ["Student counselling service"]

def test_crisis_bypasses_model():
    assert core.answer("I want to die")["type"] == "crisis"

def test_insufficient_and_ontology_rerank(monkeypatch):
    monkeypatch.setattr(core, "embed", lambda t: [1.0, 0.0])
    monkeypatch.setattr(core, "load_index", lambda: [
        {"source": s, "page": 1, "text": "x", "vector": [1.0, 0.0]} for s in ("financial.md", "exam_stress.md")])
    assert core.retrieve("q", ["exam_stress.md"])[0]["source"] == "exam_stress.md"
    monkeypatch.setattr(core, "load_index", lambda: [])
    assert core.answer("what is the hostel refund deadline")["type"] == "insufficient"


def test_short_query_respects_ontology_toggle(monkeypatch):
    def unexpected_classification(_question):
        raise AssertionError("Ontology classification must not run when disabled")

    monkeypatch.setattr(core, "classify", unexpected_classification)
    result = core.answer("exam", use_ontology=False)
    assert result["type"] == "clarify"
    assert result["ontology"]["concerns"] == []
