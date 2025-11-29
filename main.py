import os
import json
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import openai
import httpx

# Load env
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")  # options: "openai", "local", "heuristic"
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4")   # adjust as needed

if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY

app = FastAPI(title="Mini AI Interview Screener (Backend Only)")

class EvaluateRequest(BaseModel):
    text: str  # "Candidate says: <their answer>"

class EvaluateResponse(BaseModel):
    score: int            # 1-5
    summary: str          # one-line
    improvement: str      # one improvement suggestion

class RankRequest(BaseModel):
    candidates: List[str]

class RankedCandidate(BaseModel):
    text: str
    score: int
    summary: str
    improvement: str

class RankResponse(BaseModel):
    ranked: List[RankedCandidate]


# Prompt template sent to LLM. Instructs the model to reply with exact JSON only.
LLM_PROMPT = """You are an interview grader. Input: {input_text}

Score the answer on a 1-5 integer scale where:
1 = very poor (doesn't answer question / irrelevant)
2 = weak (partial / wrong)
3 = acceptable (some correct points but shallow)
4 = strong (clear, specific, measurable)
5 = excellent (complete, concrete impact, examples, tradeoffs)

Return **only** a compact JSON object (no extra text) with these keys:
{{"score": <int 1-5>, "summary": "<one-line summary>", "improvement": "<one specific improvement suggestion>"}}

Make `summary` one concise sentence (no newlines). `improvement` should be a single short recommendation.
Be literal — produce valid JSON only.
"""

def clamp_score(n: int) -> int:
    return max(1, min(5, n))

def heuristic_score_and_text(answer: str):
    # deterministic fallback when LLM not available — simple, explainable rules
    s = answer.lower()
    # features
    length = len(answer.split())
    keywords = 0
    for k in ["impact", "result", "delivered", "reduced", "increased", "led", "designed", "implemented", "tested", "scaled"]:
        if k in s:
            keywords += 1
    numbers = any(ch.isdigit() for ch in answer)
    uses_examples = ("for example" in s) or ("e.g." in s) or ("i " in s)
    # score heuristic
    score = 1
    if length > 120 and keywords >= 2 and numbers:
        score = 5
    elif length > 80 and (keywords >= 1 or uses_examples):
        score = 4
    elif length > 40:
        score = 3
    elif length > 15:
        score = 2
    else:
        score = 1
    summary = (answer.strip().replace("\n"," "))[:160]
    improvement = "Be more specific: add measurable outcomes or a concrete example."
    return {"score": score, "summary": summary, "improvement": improvement}

def call_openai_sync(input_text: str, model: str = OPENAI_MODEL, timeout: int = 20) -> EvaluateResponse:
    prompt = LLM_PROMPT.format(input_text=input_text)
    try:
        # ChatCompletion style
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role":"system", "content":"You are a helpful and literal JSON generator that scores interview answers."},
                {"role":"user", "content": prompt}
            ],
            max_tokens=150,
            temperature=0.0,
            top_p=1.0,
        )
        raw = resp["choices"][0]["message"]["content"].strip()
        # Some models might wrap JSON inside markdown — sanitize:
        # find first { and last }
        first = raw.find("{")
        last = raw.rfind("}")
        if first == -1 or last == -1:
            raise ValueError("No JSON object detected in model response.")
        json_text = raw[first:last+1]
        parsed = json.loads(json_text)
        score = clamp_score(int(parsed.get("score", 1)))
        summary = str(parsed.get("summary", "")).strip()
        improvement = str(parsed.get("improvement", "")).strip()
        return EvaluateResponse(score=score, summary=summary, improvement=improvement)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM error: {e}")

@app.post("/evaluate-answer", response_model=EvaluateResponse)
def evaluate_answer(req: EvaluateRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text cannot be empty")
    # Route based on provider
    if LLM_PROVIDER == "openai" and OPENAI_API_KEY:
        return call_openai_sync(text)
    elif LLM_PROVIDER == "local":
        # Example: call a local LLM HTTP API conforming to /generate (user must adapt)
        try:
            local_url = os.getenv("LOCAL_LLM_URL", "http://localhost:8001/generate")
            payload = {"prompt": LLM_PROMPT.format(input_text=text), "max_new_tokens":150}
            r = httpx.post(local_url, json=payload, timeout=15)
            r.raise_for_status()
            raw = r.text
            first = raw.find("{")
            last = raw.rfind("}")
            if first == -1 or last == -1:
                raise ValueError("No JSON found in local LLM response")
            parsed = json.loads(raw[first:last+1])
            score = clamp_score(int(parsed.get("score", 1)))
            return EvaluateResponse(score=score, summary=parsed.get("summary",""), improvement=parsed.get("improvement",""))
        except Exception as e:
            # fallback
            return EvaluateResponse(**heuristic_score_and_text(text))
    else:
        # heuristic fallback
        return EvaluateResponse(**heuristic_score_and_text(text))


@app.post("/rank-candidates", response_model=RankResponse)
def rank_candidates(req: RankRequest):
    results = []
    for candidate_text in req.candidates:
        # reuse evaluate flow but avoid raising on single failure
        try:
            resp = evaluate_answer(EvaluateRequest(text=candidate_text))
            results.append(RankedCandidate(
                text=candidate_text,
                score=resp.score,
                summary=resp.summary,
                improvement=resp.improvement
            ))
        except Exception as e:
            # on error, give heuristic fallback
            h = heuristic_score_and_text(candidate_text)
            results.append(RankedCandidate(
                text=candidate_text,
                score=h["score"],
                summary=h["summary"],
                improvement=h["improvement"]
            ))
    # sort descending by score (and keep stable order inside same score)
    results_sorted = sorted(results, key=lambda r: r.score, reverse=True)
    return RankResponse(ranked=results_sorted)


# Simple health endpoint
@app.get("/health")
def health():
    return {"status": "ok", "provider": LLM_PROVIDER}
