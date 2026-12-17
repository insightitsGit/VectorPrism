"""CPU-only relation nomination experiment, not evidence extraction or production promotion.

Resume CPU-LLM's deployed adapter, freeze all but the relational projection,
and fit its existing TransE table on FewRel's labeled Wikipedia examples.
Entity pairs (including names and IDs) cannot cross the three splits.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F

from vectorprism.base_encoder import SentenceTransformerEncoder
from vectorprism.channel_datasets import RelationVocab
from vectorprism.checkpointing import load_checkpoint, save_checkpoint
from vectorprism.ingest_pipeline import VectorPrismIngestPipeline
from vectorprism.relation_discovery import RelationDiscovery
from vectorprism.tensor_contract import PSMTensorContract as C
from vectorprism.training import RelationEmbeddingTable
from vectorprism.losses import transe_margin_loss

SEED = 37
DATA_REVISION = "278a2315d2138810a379cd8d5718914dc56e2582"
PREFERRED = ("P57", "P58", "P86", "P50", "P161", "P170", "P175",
             "P19", "P20", "P17", "P27", "P36", "P131")
SIZES = {"test": 16, "calibration": 12, "train": 40}
ENCODER = "sentence-transformers/all-mpnet-base-v2"


@dataclass(frozen=True)
class Triple:
    subject: str
    object: str
    subject_id: str
    object_id: str
    label: str
    sentence: str

    @property
    def keys(self):
        return {("id", self.subject_id), ("id", self.object_id),
                ("name", self.subject.casefold()), ("name", self.object.casefold())}

    @property
    def pair(self):
        return self.subject_id, self.object_id


def read_examples(root):
    names = json.loads((root / "pid2name.json").read_text())
    rows, known = defaultdict(list), defaultdict(set)
    for filename in ("train_wiki.json", "val_wiki.json"):
        for pid, examples in json.loads((root / filename).read_text()).items():
            for e in examples:
                h, t = e["h"], e["t"]
                if not all((h[0], h[1], t[0], t[1])) or h[1] == t[1]:
                    continue
                x = Triple(h[0], t[0], h[1], t[1], pid,
                           " ".join(e["tokens"]))
                known[x.pair].add(pid)
                rows[pid].append(x)
    eligible = [pid for pid in PREFERRED if len(rows[pid]) >= sum(SIZES.values())]
    labels = eligible[:6]
    if len(labels) < 3:
        raise ValueError(f"Too few requested relations available: {eligible}")
    result = {}
    for pid in labels:
        unique = {}
        for x in rows[pid]:
            if len(known[x.pair]) == 1 and x.subject.casefold() != x.object.casefold():
                unique.setdefault(x.pair, x)
        result[pid] = list(unique.values())
    return result, known, {pid: names[pid][0] for pid in labels}


def split_examples(rows):
    rng = random.Random(SEED)
    for values in rows.values():
        rng.shuffle(values)
    used, split = set(), {}
    for name, count in SIZES.items():
        current = []
        for pid, values in rows.items():
            selected = [x for x in values if not (x.keys & used)][:count]
            if len(selected) != count:
                raise ValueError(f"Insufficient entity-disjoint {name} rows for {pid}: {len(selected)}")
            current.extend(selected)
        split[name] = current
        used.update(k for x in current for k in x.keys)
    for a in split:
        for b in split:
            if a != b:
                assert not ({k for x in split[a] for k in x.keys}
                            & {k for x in split[b] for k in x.keys})
    return split


def corrupted_objects(rows, known):
    """Same-label object swaps, excluding every positive pair known to FewRel."""
    neg = []
    for x in rows:
        options = [y for y in rows if y.label == x.label and
                   y.object_id not in (x.subject_id, x.object_id) and
                   (x.subject_id, y.object_id) not in known and
                   y.object.casefold() not in (x.subject.casefold(), x.object.casefold())]
        if not options:
            raise ValueError(f"No valid constructed negative for {x.pair}")
        neg.append(options[0].object)
    return neg


def fit(checkpoint, encoder, rows, known, vocab, epochs):
    adapter = checkpoint["adapter"]
    before = {k: v.detach().clone() for k, v in adapter.state_dict().items()}
    adapter.requires_grad_(False)
    adapter.head_relational.requires_grad_(True)
    table = RelationEmbeddingTable(vocab.size, C.RELATIONAL.length)
    negative = corrupted_objects(rows, known)
    texts = sorted({x.subject for x in rows} | {x.object for x in rows} | set(negative))
    embeddings = encoder.encode(texts)
    cache = dict(zip(texts, embeddings))
    s = torch.stack([cache[x.subject] for x in rows])
    o = torch.stack([cache[x.object] for x in rows])
    n = torch.stack([cache[x] for x in negative])
    ids = torch.tensor([vocab.encode(x.label) for x in rows], dtype=torch.long)
    head = adapter.head_relational
    with torch.no_grad():
        offsets = head(o) - head(s)
        for i in range(vocab.size):
            table.table.weight[i].copy_(offsets[ids == i].mean(dim=0))
    optimizer = torch.optim.AdamW([*head.parameters(), *table.parameters()], lr=0.001)
    history = []
    for epoch in range(epochs):
        total = 0.0
        for ix in torch.randperm(len(rows)).split(32):
            a, b, bad = head(s[ix]), head(o[ix]), head(n[ix])
            rel = table(ids[ix])
            # Existing TransE geometry plus explicit competition among relation labels.
            distances = torch.linalg.vector_norm(a[:, None] + table.table.weight[None] - b[:, None], dim=-1)
            loss = transe_margin_loss(a, rel, b, bad)
            loss = loss + F.cross_entropy(-distances, ids[ix]) + 0.05 * distances.gather(1, ids[ix, None]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(ix)
        history.append(total / len(rows))
    for k, v in adapter.state_dict().items():
        if not k.startswith("head_relational."):
            assert torch.equal(before[k], v), f"Unexpected change in {k}"
    assert not torch.equal(before["head_relational.weight"], head.weight)
    adapter.eval()
    return table, history


def examples(rows, known):
    out = [(x.subject, x.object, x.label, "positive", x.sentence) for x in rows]
    out += [(x.object, x.subject, None, "reversed", x.sentence) for x in rows
            if (x.object_id, x.subject_id) not in known]
    out += [(x.subject, n, None, "object_swap", "") for x, n in zip(rows, corrupted_objects(rows, known))]
    return out


def evaluate_inputs(pipe, table, vocab, samples):
    texts = sorted({t for s, o, *_ in samples for t in (s, o)})
    tensors = pipe.encode_texts(texts, timestamp=0)
    cache = dict(zip(texts, tensors))
    weight = table.table.weight.detach().cpu().numpy()
    result = []
    for s, o, expected, kind, source in samples:
        a, b = cache[s], cache[o]
        d = np.linalg.norm(a[C.RELATIONAL.start:C.RELATIONAL.end].astype(np.float64)
                           + weight - b[C.RELATIONAL.start:C.RELATIONAL.end], axis=1)
        ix = np.argsort(d)
        result.append(dict(subject=s, object=o, expected=expected, kind=kind, source=source,
                           top=vocab.itos[ix[0]], distance=float(d[ix[0]]),
                           margin=float(d[ix[1]] - d[ix[0]])))
    return result, cache


def metrics(rows, max_distance, min_margin):
    pos = [r for r in rows if r["kind"] == "positive"]
    accepted = [r for r in rows if r["distance"] <= max_distance and r["margin"] > min_margin]
    correct = sum(r["expected"] == r["top"] for r in accepted)
    neg = [r for r in rows if r["kind"] != "positive"]
    false = sum(r["kind"] != "positive" for r in accepted)
    return dict(positive_count=len(pos), control_count=len(neg), accepted=len(accepted),
                correct=correct, raw_top1=sum(r["expected"] == r["top"] for r in pos)/len(pos),
                precision=correct/len(accepted) if accepted else None,
                correct_recall=correct/len(pos), control_acceptance=false/len(neg),
                control_by_kind={kind: {"count": sum(r["kind"] == kind for r in neg),
                                       "accepted": sum(r["kind"] == kind for r in accepted)}
                                 for kind in ("reversed", "object_swap")})


def calibrate(rows):
    # No held-out test values or test predictions enter this selection.
    distances = [0.0] + np.quantile([r["distance"] for r in rows], np.linspace(0, 1, 21)).tolist()
    margins = [0.0] + np.quantile([r["margin"] for r in rows], np.linspace(0, 1, 21)).tolist()
    best = None
    for d in distances:
        for m in margins:
            scores = metrics(rows, d, m)
            if (scores["precision"] or 0) >= 0.8 and scores["control_acceptance"] <= 0.1:
                objective = (scores["correct_recall"], scores["precision"], -scores["control_acceptance"])
                if best is None or objective > best[0]:
                    best = (objective, dict(max_distance=float(d), min_margin=float(m)))
    return best[1] if best else dict(max_distance=0.0, min_margin=0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    assert checkpoint["meta"].get("encoder") == ENCODER
    original_flags = dict(checkpoint["enabled_channels"])
    assert not original_flags.get("relational"), "Expected the shipped dense-only checkpoint"
    try:
        RelationDiscovery(checkpoint, max_distance=1.0, min_margin=0.0)
    except ValueError as exc:
        print("Shipped checkpoint refuses relation nomination:", exc, flush=True)
    else:
        raise AssertionError("Disabled relational channel must not nominate")
    rows, known, names = read_examples(args.data)
    split = split_examples(rows)
    vocab = RelationVocab.from_relations(list(rows))
    print("Selected labels:", names, "split counts:", {k: len(v) for k, v in split.items()}, flush=True)
    encoder = SentenceTransformerEncoder(ENCODER, device="cpu")
    table, history = fit(checkpoint, encoder, split["train"], known, vocab, args.epochs)
    enabled = {**original_flags, "relational": True}
    version = checkpoint["model_version"] + 1
    pipe = VectorPrismIngestPipeline(encoder, checkpoint["adapter"], None,
                                    model_version=version, enabled_channels=enabled)
    cal, _ = evaluate_inputs(pipe, table, vocab, examples(split["calibration"], known))
    thresholds = calibrate(cal)
    report = dict(source="FewRel labeled Wikipedia examples (custom entity-disjoint split, not official few-shot protocol)",
                  source_revision=DATA_REVISION, dataset_labels=names,
                  encoder=ENCODER, seed=SEED, split_counts={k: dict(Counter(x.label for x in v)) for k,v in split.items()},
                  checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  baseline_enabled_channels=original_flags, original_head_unchanged_except_relational=True,
                  experimental_enabled_channels=enabled, training_loss_first=history[0], training_loss_last=history[-1],
                  thresholds=thresholds, calibration=metrics(cal, **thresholds),
                  limitations=["No sentence context enters pair nomination; negated or quoted assertions cannot be distinguished.",
                               "Corrupted/reversed controls are not verified real-world negatives.",
                               "Labels are closed-vocabulary; no proof of relation extraction, HotpotQA improvement, or production readiness."])
    meta = dict(checkpoint["meta"], encoder=ENCODER, research_only=True, last_channel="relational",
                calibration=thresholds, training_data_revision=DATA_REVISION,
                training_objective="TransE margin loss + relation-label cross entropy + positive distance penalty",
                base_checkpoint_sha256=report["checkpoint_sha256"])
    output_ckpt = args.out / "experimental-vectorprism.pt"
    save_checkpoint(output_ckpt, checkpoint["adapter"], version, table, vocab, enabled, meta)
    loaded = load_checkpoint(output_ckpt)
    discovery = RelationDiscovery(loaded, **thresholds)
    test_pipe = VectorPrismIngestPipeline(encoder, loaded["adapter"], None,
                                         model_version=version, enabled_channels=enabled)
    test, cache = evaluate_inputs(test_pipe, loaded["relation_table"], loaded["relation_vocab"],
                                  examples(split["test"], known))
    for r in test:
        result = discovery.nominate(cache[r["subject"]], cache[r["object"]])
        expected_accept = r["distance"] <= thresholds["max_distance"] and r["margin"] > thresholds["min_margin"]
        assert bool(result) == expected_accept
        if result:
            assert result["relation"] == r["top"] and result["reasoning_admission"] is False
        r["nomination"] = result
    report["test"] = metrics(test, **thresholds)
    scores = report["test"]
    report["pilot_gate_passed"] = bool((scores["precision"] or 0) >= 0.8 and
                                       scores["correct_recall"] >= 0.3 and
                                       scores["control_acceptance"] <= 0.1)
    report["gate"] = "Held-out: precision >= 0.80, correct recall >= 0.30, constructed control acceptance <= 0.10"
    report["prediction_examples"] = test[:3]
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    (args.out / "test-predictions.json").write_text(json.dumps(test, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    if not report["pilot_gate_passed"]:
        raise SystemExit("Held-out pilot quality gate not met; do not promote this checkpoint.")


if __name__ == "__main__":
    main()
