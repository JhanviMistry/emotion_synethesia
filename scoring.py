import numpy as np
from dataclasses import dataclass
from typing import Dict, List
from config import EMOTION_COLORS, SENTENCE_SPLIT_RE
from models import get_classifier

@dataclass
class SentenceEmotion:
    sentence: str
    scores: Dict[str, float]
    top_label: str
    top_conf: float

def score_text(text: str, smoothing: int = 1) -> List[SentenceEmotion]:
    """Classify emotions per sentence, apply optional smoothing."""
    clf = get_classifier()
    sents = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s and s.strip()]
    if not sents:
        return []

    raw = clf(sents)
    result = []
    for sent, scores in zip(sents, raw):
        mapped = {d['label'].lower(): float(d['score']) for d in scores}
        for k in EMOTION_COLORS:  # ensure all emotions present
            mapped.setdefault(k, 0.0)
        total = sum(mapped.values())
        if total > 0:
            mapped = {k: v / total for k, v in mapped.items()}
        top_label = max(mapped, key=lambda k: mapped[k])
        result.append(SentenceEmotion(sent, mapped, top_label, mapped[top_label]))

    # Moving average smoothing
    if smoothing > 1 and len(result) > 1:
        arr = np.array([[se.scores[e] for e in EMOTION_COLORS] for se in result])
        pad = smoothing // 2
        arr_padded = np.pad(arr, ((pad, pad), (0, 0)), mode='edge')
        kernel = np.ones((smoothing, 1)) / smoothing
        smooth = np.apply_along_axis(lambda m: np.convolve(m, kernel[:, 0], mode='valid'), 0, arr_padded)
        for i, se in enumerate(result):
            se.scores = {e: float(smooth[i, j]) for j, e in enumerate(EMOTION_COLORS)}
            se.top_label = max(se.scores, key=lambda k: se.scores[k])
            se.top_conf = se.scores[se.top_label]

    return result
