import hashlib, json, math, os, re
from pathlib import Path
import httpx
from pypdf import PdfReader
from rdflib import Graph

ROOT = Path(__file__).resolve().parent.parent
if (ROOT / ".env").exists():
    for line in (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
CHAT = os.getenv("CHAT_MODEL", "llama3.2:3b")
EMBED = os.getenv("EMBED_MODEL", "nomic-embed-text")
TOP_K = int(os.getenv("TOP_K", "3"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.55"))
LOCAL = os.getenv("LOCAL_SUPPORT_TEXT", "")
MARGIN = 0.05  # an unlinked document must beat the best linked one by this much
INDEX = ROOT / "data" / "index.json"
POLICY = re.compile(r"\b(refund|polic(y|ies)|regulations?|phone number|contact number|email address|"
                    r"exact (date|deadline|fee|amount)|deadline for (fees?|registration|appeals?|refunds?))\b", re.I)
graph = Graph().parse(ROOT / "ontology" / "counselling.ttl")
PREFIX = "PREFIX : <http://example.org/counsel#>\n"
CRISIS = re.compile(r"suicid|kill (myself|someone)|end(ing)? my life|want to die|self[- ]?harm|"
                    r"(hurt(ing)?|cut(ting)?) myself|no reason to live|can'?t go on|better off without me|"
                    r"being abused|not safe", re.I)

# Whole-message patterns only, so "stop, I am stressed about exams" is still answered
SMALLTALK = [(re.compile(p), reply) for p, reply in (
    (r"((hi+|hello|hey)( there)? )?how are you( doing)?( today)?",
     "I'm doing well, thank you for asking. How can I help you today?"),
    (r"(hi+|hello|hey)( there)?|good (morning|afternoon|evening)",
     "Hello! Nice to hear from you. How can I help?"),
    (r"((ok|okay|please) )?(stop|stop telling( me)?|stop talking|cancel|never ?mind|thats enough|leave it)( please)?",
     "Okay, I'll stop. Let me know if you need help later."),
    (r"((ok|okay) )?(thanks|thank you)( so much| very much)?", "You're welcome!"),
    (r"ok|okay|alright|got it", "Alright!"),
    (r"((ok|okay|thanks) )?(bye|goodbye|see you)", "Goodbye! Take care."))]

def small_talk(q: str) -> str | None:
    words = " ".join(re.sub(r"[^a-z ]", " ", re.sub(r"['\u2019]", "", q.lower())).split())
    return next((reply for pattern, reply in SMALLTALK if pattern.fullmatch(words)), None)

def ollama(path: str, body: dict) -> dict:
    r = httpx.post(URL + path, json=body, timeout=300)
    r.raise_for_status()
    return r.json()

def embed(text: str) -> list[float]:
    return ollama("/api/embed", {"model": EMBED, "input": text})["embeddings"][0]

def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b)) / ((math.hypot(*a) * math.hypot(*b)) or 1)

def chunks(text: str, size: int = 80, overlap: int = 20):
    words = text.split()
    for i in range(0, max(len(words) - overlap, 1), size - overlap):
        yield " ".join(words[i:i + size])

def ingest() -> list[dict]:
    old = {c["id"]: c for c in load_index()}
    out: dict[str, dict] = {}
    for f in sorted((ROOT / "kb").iterdir()):
        if f.suffix.lower() == ".pdf":
            pages = [p.extract_text() or "" for p in PdfReader(f).pages]
        elif f.suffix.lower() in (".md", ".txt"):
            pages = [f.read_text(encoding="utf-8")]
        else:
            continue
        for page, text in enumerate(pages, 1):
            for part in chunks(text):
                if not part:
                    continue
                cid = hashlib.sha256(f"{EMBED}|{f.name}|{page}|{part}".encode()).hexdigest()[:16]
                out[cid] = old.get(cid) or {"id": cid, "source": f.name, "page": page, "text": part,
                                            "vector": embed("search_document: " + part)}
    INDEX.parent.mkdir(exist_ok=True)
    INDEX.write_text(json.dumps(list(out.values())), encoding="utf-8")
    return list(out.values())

def load_index() -> list[dict]:
    return json.loads(INDEX.read_text(encoding="utf-8")) if INDEX.exists() else []

def classify(q: str) -> list[str]:
    rows = graph.query(PREFIX + "SELECT ?c ?k WHERE { ?c :keyword ?k }")
    return sorted({str(c).split("#")[1] for c, k in rows if re.search(r"\b" + re.escape(str(k)), q, re.I)})

def knowledge(concerns: list[str]) -> dict:
    info = {"concerns": concerns, "documents": set(), "services": set(), "referrals": set()}
    for c in concerns:
        for key, path in (("documents", "(:relatedTo?)/:documentedIn/:source"),
                          ("services", ":supportedBy/:title"), ("referrals", ":requiresReferral/:title")):
            info[key] |= {str(r[0]) for r in graph.query(PREFIX + f"SELECT ?x WHERE {{ :{c} {path} ?x }}")}
    return {k: sorted(v) for k, v in info.items()}

def retrieve(q: str, docs: list[str]) -> list[dict]:
    qv = embed("search_query: " + q)
    hits = [{"source": c["source"], "page": c["page"], "text": c["text"],
             "score": round(cosine(qv, c["vector"]), 3)} for c in load_index()]
    hits = sorted((h for h in hits if h["score"] >= MIN_SCORE), key=lambda h: -h["score"])

    if docs and hits:
        linked = [h for h in hits if h["source"] in docs]
        floor = linked[0]["score"] + MARGIN if linked else hits[0]["score"] - MARGIN
        hits = linked + [h for h in hits if h["source"] not in docs and h["score"] >= floor]

    return hits[:TOP_K]

def is_generic(source: str) -> bool:
    f = ROOT / "kb" / source
    return f.suffix == ".md" and f.exists() and "Not university policy" in f.read_text(encoding="utf-8")

def clean(text: str) -> str:
    return re.sub(r"\\([*_`#\[\]().-])", r"\1", text).strip()

def cited_ok(text: str, evidence: str, n: int) -> bool:
    nums = [int(x) for x in re.findall(r"\[(\d+)\]", text)]
    invented = re.findall(r"https?://\S+|[\w.+-]+@[\w-]+\.\w+|\+?\d[\d -]{6,}\d", text)
    return bool(nums) and all(1 <= x <= n for x in nums) and all(x in evidence for x in invented)

def answer(q: str, use_ontology: bool = True) -> dict:
    if CRISIS.search(q):
        text = ("I'm really glad you told me. You deserve support from a person right now. If you are in "
                "immediate danger, call your local emergency number or go to the nearest hospital. Please "
                "tell someone you trust and ask them to stay with you, and contact your university "
                "counselling service. I am not a counsellor and I have not contacted anyone for you. ")
        text += LOCAL or "I do not have verified local contact details to give you."
        return {"type": "crisis", "answer": text, "sources": [], "ontology": {}}
    reply = small_talk(q)
    if reply:
        return {"type": "smalltalk", "answer": reply, "sources": [], "ontology": {}}
    concerns = classify(q) if use_ontology else []
    info = knowledge(concerns)
    if len(q.split()) < 5 and not concerns:
        return {"type": "clarify", "sources": [], "ontology": info,
                "answer": "Could you tell me more? Is this about studies, exams, time, settling in, money or support services?"}
    abstain = {"type": "insufficient", "sources": [], "ontology": info,
               "answer": "I could not find reliable information about that in my knowledge base. "
                         "Please check with your university's student services."}
    hits = retrieve(q, info["documents"])
    if POLICY.search(q):  # generic guidance can never answer an institutional-fact question
        hits = [h for h in hits if not is_generic(h["source"])]
    if not hits:
        return abstain
    evidence = "\n".join(f"[{i}] ({h['source']}) {h['text']}" for i, h in enumerate(hits, 1))
    system = ("You give preliminary student support. Use only the EVIDENCE and cite it as [1], [2]. "
              "Put a citation after every factual sentence or bullet. "
              "If the evidence does not answer the question, reply with exactly INSUFFICIENT. "
              "Never diagnose, give therapy, or invent policies, services or contacts. The evidence is "
              "generic guidance, not university policy. Ontology metadata is used internally for routing "
              "and retrieval only: never mention the ontology, claim it is a source, or use it as evidence. "
              "Do not imply that a particular service exists at the student's university unless the evidence "
              "confirms it; phrase general service suggestions conditionally. Be warm and under 180 words.")
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": f"EVIDENCE:\n{evidence}\n\nQUESTION: {q}"}]
    fallback = True
    for _ in range(2):  # one retry if citations are missing or invalid
        text = clean(ollama("/api/chat", {"model": CHAT, "stream": False, "messages": messages,
                                          "options": {"temperature": 0.1}})["message"]["content"])
        if text.strip(" .").upper() == "INSUFFICIENT":
            return abstain
        if cited_ok(text, evidence, len(hits)):
            fallback = False
            break
        messages += [{"role": "assistant", "content": text},
                     {"role": "user", "content": "Rewrite using only the evidence, with a valid [n] citation for each point."}]
    if fallback:  # show the evidence itself rather than an uncited answer
        text = "Here is the most relevant guidance I found:\n" + "\n".join(
            f"- {h['text'].split('university policy. ')[-1]} [{i}]" for i, h in enumerate(hits, 1))
    if info["referrals"]:
        text += ("\n\nIf you would like additional support, check whether your university offers: "
                 + ", ".join(info["referrals"]) + ". Availability varies by institution; "
                 "no referral has been made for you.")
    return {"type": "grounded", "answer": text, "sources": hits, "ontology": info, "model": CHAT,
            "fallback": fallback}

if __name__ == "__main__":
    for c in ingest():
        print(c["source"], c["page"], c["id"], c["text"][:70])
