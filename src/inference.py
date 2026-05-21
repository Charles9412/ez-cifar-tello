from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PredictionResult:
    top_index: int
    top_confidence: float
    top_k: list[tuple[str, float]]


def predict_top_k(model, batch: np.ndarray, class_names: list[str], top_k: int) -> PredictionResult:
    probabilities = model.predict(batch, verbose=0)[0]
    top_indices = np.argsort(probabilities)[::-1][:top_k]
    ranked = [(class_names[index], float(probabilities[index])) for index in top_indices]

    return PredictionResult(
        top_index=int(top_indices[0]),
        top_confidence=float(probabilities[top_indices[0]]),
        top_k=ranked,
    )
