# Signal — Email Spam Classifier (full stack + explainability)

A spam/ham classifier with a FastAPI backend and a standalone HTML/JS frontend,
plus one special feature layered on top of the base project brief:

## Special feature: explainable risk breakdown

Instead of a single spam/ham label, the API returns *why* a message looks
suspicious:

- A **TF-IDF + Naive Bayes model** gives a spam probability.
- A **rule-based signal layer** (`heuristics.py`) separately scores four
  categories: urgency/pressure language, money/prize bait, credential
  requests, and shouty formatting.
- The two scores are blended into one **risk score**, and every matched
  phrase is returned with its character offsets so the frontend can
  **underline the exact trigger words directly in the message text**,
  color-coded by category — plus the top ML keywords that pushed the
  prediction toward spam.

This turns a black-box classifier into something a person can audit at a
glance, and degrades gracefully on a small training set since the rules
don't depend on having seen a phrase during training.

## Structure

```
backend/
  dataset.csv       curated spam/ham training examples
  train_model.py     trains TF-IDF + MultinomialNB, saves model.joblib
  heuristics.py       rule-based signal detector (the special feature)
  main.py             FastAPI app, POST /analyze
  requirements.txt
frontend/
  index.html           dark-themed single-file UI, no build step
```

## Run it

```bash
cd backend
pip install -r requirements.txt
python train_model.py        # trains and saves model.joblib
uvicorn main:app --reload    # serves http://localhost:8000
```

Then open `frontend/index.html` directly in a browser (it calls
`http://localhost:8000` — edit the `API_BASE` constant near the top of the
`<script>` tag if you deploy the backend elsewhere).

## API

`POST /analyze`
```json
{ "text": "URGENT!!! You have WON a $5000 gift card..." }
```

Returns label, ml_probability, heuristic_score, risk_score, per-category
signals with matched phrases, character-offset highlight spans, and the
top ML-driven keywords for that message.

## Notes

- The training set is a small, hand-curated CSV (~100 examples) so the
  model trains instantly with no external downloads. For production use,
  swap in a larger corpus like the UCI SMS Spam Collection dataset and
  re-run `train_model.py`.
- CORS is open (`allow_origins=["*"]`) for local demo convenience — lock
  this down before deploying anywhere public.
