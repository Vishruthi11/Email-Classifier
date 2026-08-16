import os
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from heuristics import analyze_heuristics

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.joblib")

app = FastAPI(title="Email Spam Classifier API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_bundle = None


def get_bundle():
    global _bundle
    if _bundle is None:
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError(
                "model.joblib not found. Run `python train_model.py` first."
            )
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)


class AnalyzeResponse(BaseModel):
    label: str
    ml_probability: float
    heuristic_score: float
    risk_score: float
    signals: list
    highlighted_spans: list
    top_keywords: list


def top_keywords_for_text(text, vectorizer, model, top_n=6):
    """Words in this specific message that most pushed the ML score toward spam."""
    feature_names = vectorizer.get_feature_names_out()
    vec = vectorizer.transform([text])
    nonzero_idx = vec.nonzero()[1]

    # log P(word|spam) - log P(word|ham); higher = more spam-indicative
    spam_log_prob = model.feature_log_prob_[1]
    ham_log_prob = model.feature_log_prob_[0]
    scores = spam_log_prob - ham_log_prob

    scored = [(feature_names[i], float(scores[i])) for i in nonzero_idx]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [{"word": w, "score": round(s, 3)} for w, s in scored[:top_n] if s > 0]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    try:
        bundle = get_bundle()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    vectorizer = bundle["vectorizer"]
    model = bundle["model"]

    vec = vectorizer.transform([req.text])
    ml_probability = float(model.predict_proba(vec)[0][1])  # P(spam)

    h = analyze_heuristics(req.text)

    # Weighted blend: ML model + rule-based signals feed one final risk score
    risk_score = round(0.65 * ml_probability + 0.35 * h["heuristic_score"], 3)
    label = "spam" if risk_score >= 0.5 else "ham"

    top_keywords = top_keywords_for_text(req.text, vectorizer, model)

    return AnalyzeResponse(
        label=label,
        ml_probability=round(ml_probability, 3),
        heuristic_score=h["heuristic_score"],
        risk_score=risk_score,
        signals=h["signals"],
        highlighted_spans=h["highlighted_spans"],
        top_keywords=top_keywords,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
