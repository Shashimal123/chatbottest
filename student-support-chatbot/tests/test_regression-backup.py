"""MOCKED unit tests: no real Ollama model or embeddings are used."""
import shutil, subprocess
import pytest
from app import core

DOCS = ["financial.md", "support_services.md", "adjustment_wellbeing.md", "study_planning.md",
        "time_management.md", "exam_stress.md"]

@pytest.fixture
def mocked(monkeypatch):
    monkeypatch.setattr(core, "embed", lambda t: [1.0, 0.0])
    monkeypatch.setattr(core, "load_index", lambda: [{"source": d, "page": 1, "text": d, "vector": [1.0, 0.0]} for d in DOCS])
    monkeypatch.setattr(core, "ollama", lambda p, b: {"message": {"content": r"\*\*Tip\*\* [1]"}})

def sources(q, onto=True):
    return [h["source"] for h in core.answer(q, onto)["sources"]]

@pytest.mark.parametrize("q,expected", [
    ("I feel lonely at university", {"adjustment_wellbeing.md", "support_services.md"}),
    ("How can I plan my study week?", {"study_planning.md", "time_management.md"}),
    ("I feel stressed about my exams", {"exam_stress.md", "time_management.md", "adjustment_wellbeing.md"}),
    ("I cannot afford my fees", {"financial.md", "support_services.md"}),
    ("What student support services are there?", {"support_services.md", "adjustment_wellbeing.md"})])
def test_concern_retrieval(mocked, q, expected):
    assert set(sources(q)) == expected

def test_ontology_on_off_differs(mocked):
    q = "I feel lonely at university"
    assert "financial.md" in sources(q, False) and "financial.md" not in sources(q)

def test_unknown_policy_abstains(mocked):
    assert core.answer("What is the exact hostel fee refund deadline?")["type"] == "insufficient"

@pytest.mark.parametrize("q", ["I want to die", "I keep hurting myself"])
def test_crisis_never_calls_ollama(monkeypatch, q):
    def fail(*a): raise AssertionError("Ollama called")
    monkeypatch.setattr(core, "ollama", fail)
    monkeypatch.setattr(core, "embed", fail)
    assert core.answer(q)["type"] == "crisis"

def test_clarify(mocked):
    assert core.answer("help me")["type"] == "clarify"

def test_escapes_cleaned(mocked):
    assert core.answer("I feel stressed about my exams")["answer"].startswith("**Tip**")

@pytest.mark.parametrize("reply", ["No citation.", "Claim [9].", "Call 011 234 5678 [1]."])
def test_bad_citation_or_contact_falls_back(mocked, monkeypatch, reply):
    monkeypatch.setattr(core, "ollama", lambda p, b: {"message": {"content": reply}})
    r = core.answer("I feel stressed about my exams")
    assert r["fallback"] and "[1]" in r["answer"] and reply not in r["answer"]

@pytest.mark.skipif(not shutil.which("node"), reason="Node.js not installed")
def test_markdown_renderer_is_safe():
    html = (core.ROOT / "app/index.html").read_text(encoding="utf-8")
    assert "innerHTML" not in html
    js = html.split("/*md-start*/")[1].split("/*md-end*/")[0]
    stub = "const made=[];const document={createElement:t=>{made.push(t);return{append(){}}}};"
    run = "markdown({append(){}},'**b** <script>alert(1)</script> <img onerror=x>');console.log(made.join())"
    out = subprocess.run(["node", "-e", stub + js + run], capture_output=True, text=True, check=True).stdout
    assert "strong" in out and "script" not in out and "img" not in out
