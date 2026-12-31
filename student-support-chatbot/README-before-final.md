# Ontology-enhanced RAG student support chatbot
Stack: FastAPI, Ollama (chat and embeddings), RDFLib/OWL-style Turtle, a JSON vector index and one HTML page (chosen to keep setup small).

## Run (Windows PowerShell, Python 3.10+, about 8 GB RAM suggested)
Install Ollama from https://ollama.com/download, then in this folder:

    ollama pull llama3.2:3b
    ollama pull nomic-embed-text
    py -m venv .venv
    .\.venv\Scripts\python -m pip install -r requirements.txt
    Copy-Item .env.example .env
    .\.venv\Scripts\python -m app.core        # ingest and list chunks
    .\.venv\Scripts\python -m uvicorn app.main:app --port 8000

Open http://localhost:8000. Health check: http://localhost:8000/health
Tests: `.\.venv\Scripts\python -m pytest -q`. Evaluation: `.\.venv\Scripts\python -m eval.run`

## Flow
Question -> crisis rule -> SPARQL concern classification -> embedding retrieval, ontology-linked documents boosted by 0.1 -> evidence and ontology facts -> Ollama -> answer, sources, referral.

## Evaluation method
Behaviour = actual response type matches expected. P@3 = share of the 3 slots filled by the one labelled document (short documents have few chunks, so the maximum can be below 1). Score correct, faithful and relevant by hand in results.csv: 0 no, 1 partly, 2 yes. Record failures. Tune MIN_SCORE, then rerun and report the change.

## Screenshot checklist
- E1: chat page with a question and answer
- E2: `ollama list`, `ollama run llama3.2:3b "hello"`, `ollama ps`
- E3: kb folder and `python -m app.core` output
- E4: source passages under an answer
- E5: counselling.ttl (or open it in Protege)
- E6: "I feel stressed about my exams" with Use ontology on, then off
- E7: one question showing concerns, sources, model and answer, plus the server log
- E8: results.csv, the hostel refund query and the crisis query (fictional)

## Limitations
Keyword-based concern and crisis detection misses paraphrases. No conversation memory in the model. No formal OWL reasoner. Generic knowledge base, not reviewed by a counsellor. Grounding relies on the prompt and is not verified automatically.

## Deployment and troubleshooting
Local only by default. For a trusted LAN add `--host 0.0.0.0` (there is no authentication, so do not expose it to the internet).
"Ollama is not running": start the Ollama app. Model error: run the pull commands. Too many "insufficient" answers: lower MIN_SCORE.

## Acknowledgement
Code, ontology and knowledge documents were drafted with AI assistance (Claude). Declare this as your institution's policy requires.
