"""Exploratory source-context ablation of the existing VectorPrism relational head.

The same 1024d format / MPNet / TransE geometry is used, but the object
representation includes the original source sentence and ordered pair.
This is occurrence-level encoding, not a global word identity embedding.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fewrel_relation_pilot import (SEED, DATA_REVISION, ENCODER, read_examples,
                                    split_examples, corrupted_objects, metrics)
from vectorprism.base_encoder import SentenceTransformerEncoder
from vectorprism.channel_datasets import RelationVocab
from vectorprism.checkpointing import load_checkpoint, save_checkpoint
from vectorprism.ingest_pipeline import VectorPrismIngestPipeline
from vectorprism.relation_discovery import RelationDiscovery
from vectorprism.tensor_contract import PSMTensorContract as C
from vectorprism.training import RelationEmbeddingTable

NEGATION = {
    "train": "It is false that the following statement is true: ",
    "calibration": "The following statement is not true: ",
    "test": "The claim below is incorrect: ",
}


def pair_inputs(s, o, source):
    pair = f"Subject: {s}; Object: {o}."
    return pair, f"{pair} Source: {source}"


def sample_groups(rows, known, split):
    groups = []
    for x, swap in zip(rows, corrupted_objects(rows, known)):
        positive = (x.subject, x.object, x.label, "positive", x.sentence)
        controls = [(x.subject, swap, None, "object_swap", x.sentence),
                    (x.subject, x.object, None, "negated", NEGATION[split] + x.sentence)]
        if (x.object_id, x.subject_id) not in known:
            controls.append((x.object, x.subject, None, "reversed", x.sentence))
        groups.append((positive, controls))
    return groups


def fit(checkpoint, encoder, groups, vocab, epochs):
    adapter = checkpoint["adapter"]
    before = {k: v.detach().clone() for k, v in adapter.state_dict().items()}
    adapter.requires_grad_(False)
    head = adapter.head_relational
    head.requires_grad_(True)
    table = RelationEmbeddingTable(vocab.size, C.RELATIONAL.length)
    examples = [x for pos, neg in groups for x in [pos, *neg]]
    texts = sorted({t for s, o, _, _, source in examples for t in pair_inputs(s, o, source)})
    cache = dict(zip(texts, encoder.encode(texts)))

    def emb(x):
        a,b = pair_inputs(x[0],x[1],x[4])
        return cache[a],cache[b]

    positives = [emb(pos) for pos, neg in groups]
    s,o = (torch.stack([x[i] for x in positives]) for i in (0,1))
    ids = torch.tensor([vocab.encode(pos[2]) for pos, neg in groups], dtype=torch.long)
    # Pad the small number of known reversed positives with a different
    # already-present constructed negative, not an actual known positive.
    negatives = [[emb(x) for x in neg + ([neg[0]] if len(neg) == 2 else [])]
                 for _, neg in groups]
    ns,no = (torch.stack([torch.stack([x[i] for x in group]) for group in negatives]) for i in (0,1))
    with torch.no_grad():
        offsets = head(o) - head(s)
        for i in range(vocab.size):
            table.table.weight[i].copy_(offsets[ids == i].mean(dim=0))
    optimizer = torch.optim.AdamW([*head.parameters(), *table.parameters()], lr=0.001)
    history = []
    for epoch in range(epochs):
        total = 0.0
        for ix in torch.randperm(len(groups)).split(32):
            a,b = head(s[ix]),head(o[ix])
            positive = head(s[ix])[:,None] + table.table.weight[None] - b[:,None]
            d = torch.linalg.vector_norm(positive, dim=-1)
            correct = d.gather(1, ids[ix,None])
            na,nb = head(ns[ix]),head(no[ix])
            nd = torch.linalg.vector_norm(na[:,:,None] + table.table.weight[None,None] - nb[:,:,None],dim=-1)
            # Contrast each supported statement against same-pair negation,
            # same-source wrong object, and reversed direction.
            loss = F.cross_entropy(-d, ids[ix]) + F.relu(1 + correct - nd.min(dim=-1).values).mean() + 0.1 * correct.mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()*len(ix)
        history.append(total/len(groups))
    for k,v in adapter.state_dict().items():
        if not k.startswith("head_relational."):
            assert torch.equal(before[k], v), f"Unexpected change in {k}"
    assert not torch.equal(before["head_relational.weight"],head.weight)
    adapter.eval()
    return table,history


def evaluate(pipe, table, vocab, groups):
    samples = [x for pos, neg in groups for x in [pos,*neg]]
    texts = sorted({t for s,o,_,_,source in samples for t in pair_inputs(s,o,source)})
    cache = dict(zip(texts,pipe.encode_texts(texts,timestamp=0)))
    weight = table.table.weight.detach().cpu().numpy()
    rows = []
    for s,o,label,kind,source in samples:
        a,b = (cache[x][C.RELATIONAL.start:C.RELATIONAL.end].astype(np.float64) for x in pair_inputs(s,o,source))
        d = np.linalg.norm(a + weight - b,axis=1)
        ix = np.argsort(d)
        rows.append(dict(subject=s,object=o,expected=label,kind=kind,source=source,
                         top=vocab.itos[ix[0]],distance=float(d[ix[0]]),margin=float(d[ix[1]]-d[ix[0]])))
    return rows,cache


def summarize(rows, thresholds):
    result = metrics(rows,**thresholds)
    negated = [r for r in rows if r["kind"] == "negated"]
    accepted = sum(r["distance"] <= thresholds["max_distance"] and r["margin"] > thresholds["min_margin"] for r in negated)
    result["control_by_kind"]["negated"] = dict(count=len(negated),accepted=accepted)
    return result


def calibrate(rows):
    distances = [0.0] + np.quantile([r["distance"] for r in rows], np.linspace(0, 1, 21)).tolist()
    margins = [0.0] + np.quantile([r["margin"] for r in rows], np.linspace(0, 1, 21)).tolist()
    best = None
    for d in distances:
        for m in margins:
            config = dict(max_distance=float(d), min_margin=float(m))
            scores = summarize(rows, config)
            neg = scores["control_by_kind"]["negated"]
            if ((scores["precision"] or 0) >= 0.8 and scores["control_acceptance"] <= 0.1
                    and neg["accepted"]/neg["count"] <= 0.1):
                objective = (scores["correct_recall"], scores["precision"], -scores["control_acceptance"])
                if best is None or objective > best[0]:
                    best = (objective, config)
    return best[1] if best else dict(max_distance=0.0, min_margin=0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--epochs",type=int,default=100)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    checkpoint = load_checkpoint(args.checkpoint)
    assert checkpoint["meta"].get("encoder") == ENCODER and not checkpoint["enabled_channels"].get("relational")
    rows,known,names = read_examples(args.data)
    splits = split_examples(rows)
    groups = {name: sample_groups(xs,known,name) for name,xs in splits.items()}
    vocab = RelationVocab.from_relations(list(rows))
    encoder = SentenceTransformerEncoder(ENCODER,device="cpu")
    table,history = fit(checkpoint,encoder,groups["train"],vocab,args.epochs)
    enabled = {**checkpoint["enabled_channels"],"relational": True}
    version = checkpoint["model_version"] + 2
    pipe = VectorPrismIngestPipeline(encoder,checkpoint["adapter"],None,model_version=version,enabled_channels=enabled)
    cal,_ = evaluate(pipe,table,vocab,groups["calibration"])
    thresholds = calibrate(cal)
    sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    output = args.out / "contextual-experimental-vectorprism.pt"
    meta = dict(checkpoint["meta"],encoder=ENCODER,research_only=True,last_channel="relational",
                calibration=thresholds,context_representation="ordered pair plus original source sentence",
                training_data_revision=DATA_REVISION,base_checkpoint_sha256=sha)
    save_checkpoint(output,checkpoint["adapter"],version,table,vocab,enabled,meta)
    loaded = load_checkpoint(output)
    discovery = RelationDiscovery(loaded,**thresholds)
    test_pipe = VectorPrismIngestPipeline(encoder,loaded["adapter"],None,model_version=version,enabled_channels=enabled)
    test,cache = evaluate(test_pipe,loaded["relation_table"],loaded["relation_vocab"],groups["test"])
    for r in test:
        a,b = pair_inputs(r["subject"],r["object"],r["source"])
        result = discovery.nominate(cache[a],cache[b])
        accept = r["distance"] <= thresholds["max_distance"] and r["margin"] > thresholds["min_margin"]
        assert bool(result) == accept
        if result:
            assert result["relation"] == r["top"] and result["reasoning_admission"] is False
        r["nomination"] = result
    scores = summarize(test,thresholds)
    scores["by_label"] = {}
    for label in vocab.itos:
        subset = [r for r in test if r["expected"] == label]
        scores["by_label"][label] = dict(count=len(subset), raw_correct=sum(r["top"] == label for r in subset),
                                            calibrated_correct=sum(bool(r["nomination"]) and r["top"] == label for r in subset))
    neg = scores["control_by_kind"]["negated"]
    gate = bool((scores["precision"] or 0) >= 0.8 and scores["correct_recall"] >= 0.3
                and scores["control_acceptance"] <= 0.1 and neg["accepted"]/neg["count"] <= 0.1)
    report = dict(source_revision=DATA_REVISION,encoder=ENCODER,seed=SEED,dataset_labels=names,
                  split_counts={k:dict(Counter(x.label for x in v)) for k,v in splits.items()},
                  checkpoint_sha256=sha,original_head_unchanged_except_relational=True,
                  context_representation=meta["context_representation"],
                  training_loss_first=history[0],training_loss_last=history[-1],thresholds=thresholds,
                  calibration=summarize(cal,thresholds),test=scores,pilot_gate_passed=gate,
                  gate="Held-out precision >= 0.80, correct recall >= 0.30, control and negation acceptance <= 0.10",
                  limitations=["Exploratory paired ablation reuses the previously measured FewRel split, not a fresh final test.",
                               "FewRel labels may not be entailed by every source sentence; no full relation extraction is measured.",
                               "Swaps, reversal, and negation wrappers are constructed controls, not naturally annotated negatives.",
                               "Requires a separately extracted entity pair and original source sentence; not safe for deterministic reasoning."])
    (args.out/"report.json").write_text(json.dumps(report,indent=2))
    (args.out/"test-predictions.json").write_text(json.dumps(test,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    if not gate:
        raise SystemExit("Contextual pilot quality gate not met; do not promote")


if __name__ == "__main__":
    main()
