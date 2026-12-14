"""Classify drug pairs with the fine-tuned PubMedBERT, or a dummy until it's ready."""
import os

MODEL_ID = os.getenv("MODEL_ID")  # e.g. "your-hf-username/druglink-pubmedbert"
LABELS = ["mechanism", "effect", "advise", "int", "none"]
_tok = _model = None


def mark(sentence, e1, e2):
    """Wrap the two drugs in <e1>/<e2> tags, as in training (e1 comes first)."""
    return (sentence[:e1[0]] + "<e1>" + sentence[e1[0]:e1[1]] + "</e1>"
            + sentence[e1[1]:e2[0]] + "<e2>" + sentence[e2[0]:e2[1]] + "</e2>"
            + sentence[e2[1]:])


def _load():
    global _tok, _model
    if _model is None:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        _tok = AutoTokenizer.from_pretrained(MODEL_ID)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).eval()


def classify(hits):
    """Return one {label, confidence} per sentence."""
    texts = [mark(h["sentence"], h["e1_span"], h["e2_span"]) for h in hits]
    if not MODEL_ID:  # dummy until the real model is on Hugging Face
        return [{"label": "none", "confidence": 0.0} for _ in texts]
    import torch
    _load()
    enc = _tok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(_model(**enc).logits, -1)
    out = []
    for row in probs:
        i = int(row.argmax())
        out.append({"label": _model.config.id2label[i], "confidence": float(row[i])})
    return out