import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from . import core

app = FastAPI(title="Student Support Chatbot")

class Query(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    use_ontology: bool = True

@app.get("/")
def home():
    return FileResponse(core.ROOT / "app" / "index.html")

@app.get("/health")
def health():
    try:
        names = [m["name"] for m in httpx.get(core.URL + "/api/tags", timeout=5).json()["models"]]
    except Exception:
        return {"ollama": False, "models": [], "chunks": len(core.load_index())}
    return {"ollama": True, "models": names, "chunks": len(core.load_index())}

@app.post("/chat")
def chat(q: Query):
    try:
        if not core.load_index() and not (core.CRISIS.search(q.question) or core.small_talk(q.question)):
            raise HTTPException(503, "No index. Run: python -m app.core")
        return core.answer(q.question, q.use_ontology)
    except httpx.ConnectError:
        raise HTTPException(503, "Ollama is not running.")
    except httpx.TimeoutException:
        raise HTTPException(504, "The local model timed out.")
    except httpx.HTTPStatusError as e:
        raise HTTPException(502, f"Ollama error (is the model pulled?): {e.response.text}")
