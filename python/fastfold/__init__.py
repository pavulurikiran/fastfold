"""Fold a fastText classifier into per-feature class scores: same labels, far smaller file."""
import numpy as np
from ._fastfold import Model as _Model, fold as _fold

__all__ = ["fold", "load", "Model"]


def fold(src, dst):
    """Write a folded copy of the fastText model `src` to `dst` and return the size change."""
    before, after, classes, dim = _fold(str(src), str(dst))
    return {"before": before, "after": after, "classes": classes, "dim": dim}


class Model:
    def __init__(self, path):
        self._m = _Model(str(path))
        self.labels = self._m.labels

    def intact(self):
        """Check the file against its checksum. Reads all of it, so loading does not do this."""
        return self._m.intact()

    def probs(self, texts, threads=0):
        """(documents, classes) probabilities. threads=0 uses every core. Newlines count as spaces."""
        if isinstance(texts, str):
            raise TypeError("probs() takes a list of strings; use predict() for a single text")
        return self._m.probs(list(texts), threads).reshape(-1, len(self.labels))

    def predict(self, text, k=1, threshold=0.0):
        """Like fasttext's predict(), for a string or a list of strings; k=-1 returns every label."""
        if k == 0 or k < -1:
            raise ValueError("k must be positive, or -1 for all labels")
        one = isinstance(text, str)
        p = self.probs([text] if one else text)
        k = len(self.labels) if k < 0 else min(k, len(self.labels))
        if k == 1:  # among exactly equal scores fastText keeps the last label
            top = (p.shape[1] - 1 - np.argmax(p[:, ::-1], axis=1))[:, None]
        else:
            top = np.argsort(-p, axis=1, kind="stable")[:, :k]
        # fastText reports p + 1e-5 but compares p itself with the threshold
        rows = [[(self.labels[j], p[i, j] + np.float32(1e-5)) for j in t if p[i, j] >= threshold] for i, t in enumerate(top)]
        labels = [tuple(name for name, _ in r) for r in rows]
        values = [np.array([v for _, v in r], np.float32) for r in rows]
        return (labels[0], values[0]) if one else (labels, values)


load = Model
