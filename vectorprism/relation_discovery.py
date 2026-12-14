"""Relation nomination, never evidence verification."""
import numpy as np
from vectorprism.tensor_contract import PSMTensorContract as C

class RelationDiscovery:
    def __init__(self, checkpoint, *, max_distance, min_margin):
        if not checkpoint.get("enabled_channels", {}).get("relational"):
            raise ValueError("relational channel unavailable")
        table, vocab = checkpoint.get("relation_table"), checkpoint.get("relation_vocab")
        if table is None or vocab is None:
            raise ValueError("relation table and vocabulary required")
        self.labels = tuple(vocab.itos)
        self.weights = table.table.weight.detach().cpu().numpy().copy()
        if not self.labels or len(set(self.labels)) != len(self.labels) or self.weights.shape != (len(self.labels), C.RELATIONAL.length) or not np.isfinite(self.weights).all():
            raise ValueError("invalid relation table")
        if not np.isfinite([max_distance, min_margin]).all() or min(max_distance, min_margin) < 0:
            raise ValueError("invalid calibration")
        self.max_distance, self.min_margin = max_distance, min_margin
        self.model_version = checkpoint["model_version"]

    def nominate(self, subject_tensor, object_tensor):
        """Inputs must be encoded with the same checkpoint; caller owns provenance."""
        s, o = (np.asarray(x, dtype=np.float64) for x in (subject_tensor, object_tensor))
        if s.shape != (1024,) or o.shape != (1024,):
            raise ValueError("expected full PSM tensors")
        s, o = (x[C.RELATIONAL.start:C.RELATIONAL.end] for x in (s,o))
        if not np.isfinite([s,o]).all():
            raise ValueError("nonfinite relational slice")
        distances = np.linalg.norm(s + self.weights - o, ord=1, axis=1)
        order = sorted(range(len(self.labels)), key=lambda i: (distances[i], self.labels[i]))
        i = order[0]
        margin = float(distances[order[1]] - distances[i]) if len(order)>1 else None
        if distances[i] > self.max_distance or margin is None or margin <= self.min_margin:
            return None
        return dict(relation=self.labels[i], distance=float(distances[i]), margin=margin,
                    model_version=self.model_version, status="unverified_candidate",
                    reasoning_admission=False)
