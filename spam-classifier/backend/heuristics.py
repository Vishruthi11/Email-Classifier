"""
Rule-based signal detection layered on top of the ML model.

This is the "special feature": instead of a black-box spam/ham label,
the API returns WHY a message looks suspicious - which phrases triggered
which category of signal, plus character offsets so the frontend can
highlight them directly in the original text.
"""
import re

SIGNAL_GROUPS = {
    "urgency": {
        "label": "Urgency / pressure",
        "color": "urgency",
        "weight": 0.30,
        "patterns": [
            r"\burgent\b", r"\bimmediately\b", r"\bact now\b", r"\bact fast\b",
            r"\blimited time\b", r"\bexpires?\b", r"\bfinal notice\b",
            r"\bhurry\b", r"\blast chance\b", r"\bwithin \d+ hours?\b",
            r"\bclick here\b", r"\bdon'?t miss\b", r"\bbefore it expires\b",
        ],
    },
    "money": {
        "label": "Money / prize bait",
        "color": "money",
        "weight": 0.30,
        "patterns": [
            r"\bfree\b", r"\bwin\b", r"\bwon\b", r"\bwinner\b", r"\bprize\b",
            r"\bcash\b", r"\breward\b", r"\bgift card\b", r"\bguaranteed\b",
            r"\bmillion\b", r"\bloan\b", r"\$\s?\d+", r"\bcredit score\b",
            r"\b0% (interest|apr)\b", r"\brefund\b", r"\binheritance\b",
        ],
    },
    "credential_bait": {
        "label": "Credential / identity request",
        "color": "credential",
        "weight": 0.25,
        "patterns": [
            r"\bbank details?\b", r"\bsocial security\b", r"\bpassword\b",
            r"\bverify your (account|identity|details)\b",
            r"\bconfirm your identity\b", r"\bupdate your (payment|billing)\b",
            r"\bsuspended\b", r"\blocked\b", r"\bapple id\b", r"\bpaypal\b",
        ],
    },
    "formatting": {
        "label": "Suspicious formatting",
        "color": "formatting",
        "weight": 0.15,
        "patterns": [
            r"!{2,}",
        ],
        # matched case-sensitively so we only catch genuine ALL-CAPS shouting
        "case_sensitive_patterns": [
            r"\b[A-Z]{4,}\b",
        ],
    },
}


def _find_matches(text):
    """Return list of (start, end, group_key) for every heuristic hit."""
    matches = []
    for key, group in SIGNAL_GROUPS.items():
        for pattern in group["patterns"]:
            for m in re.finditer(pattern, text, flags=re.IGNORECASE):
                matches.append((m.start(), m.end(), key))
        for pattern in group.get("case_sensitive_patterns", []):
            for m in re.finditer(pattern, text):
                matches.append((m.start(), m.end(), key))
    # remove overlapping duplicates, keep first occurrence order
    matches.sort(key=lambda x: x[0])
    deduped = []
    occupied = set()
    for start, end, key in matches:
        span = set(range(start, end))
        if span & occupied:
            continue
        occupied |= span
        deduped.append((start, end, key))
    return deduped


def analyze_heuristics(text):
    matches = _find_matches(text)

    per_group_hits = {k: [] for k in SIGNAL_GROUPS}
    for start, end, key in matches:
        per_group_hits[key].append(text[start:end])

    signals = []
    heuristic_score = 0.0
    for key, group in SIGNAL_GROUPS.items():
        hits = per_group_hits[key]
        if hits:
            contribution = min(len(hits) * group["weight"], group["weight"] * 2)
            heuristic_score += contribution
            signals.append({
                "type": key,
                "label": group["label"],
                "color": group["color"],
                "matches": hits[:6],
                "weight": round(contribution, 3),
            })

    heuristic_score = min(heuristic_score, 1.0)

    highlighted_spans = [
        {"start": start, "end": end, "type": key, "color": SIGNAL_GROUPS[key]["color"]}
        for start, end, key in matches
    ]

    return {
        "heuristic_score": round(heuristic_score, 3),
        "signals": signals,
        "highlighted_spans": highlighted_spans,
    }
