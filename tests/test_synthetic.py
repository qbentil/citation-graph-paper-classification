"""Offline checks that do not download ogbn-arxiv."""

from __future__ import annotations

import os
import random
from pathlib import Path

os.environ.setdefault("OUTDATED_IGNORE", "1")

import torch

from src.baselines import TextMLP, majority_heuristic_rank, majority_subject, shuffle_features
from src.data import ArxivGraph
from src.evaluate import classification_metrics, hits_at_k
from src.model import DualHeadModel, GraphSAGEClassifier, QTYPE_TO_IDX
from src.qa_templates import generate_for_seed, sample_candidates


def tiny_graph() -> ArxivGraph:
    # 0 cites 1,2; 1 cites 3; 2 cites 3,4; 3 cites 5. Subjects: 0,1,1,2,2,2
    edge_index = torch.tensor([[0, 0, 1, 2, 2, 3], [1, 2, 3, 3, 4, 5]], dtype=torch.long)
    undirected = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    y = torch.tensor([[0], [1], [1], [2], [2], [2]], dtype=torch.long)
    cites = [[1, 2], [3], [3, 4], [5], [], []]
    cited_by = [[] for _ in range(6)]
    for s, d in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        cited_by[d].append(s)
    return ArxivGraph(
        x=torch.randn(6, 8),
        y=y,
        edge_index=edge_index,
        undirected_edge_index=undirected,
        split_idx={
            "train": torch.tensor([0, 1, 2]),
            "valid": torch.tensor([3]),
            "test": torch.tensor([4, 5]),
        },
        num_classes=3,
        label_names=["cs.AI", "cs.LG", "cs.CV"],
        paper_ids=list(range(6)),
        titles=[f"Paper {i}" for i in range(6)],
        abstracts=[""] * 6,
        cites=cites,
        cited_by=cited_by,
        num_nodes=6,
        root=Path("."),
        has_text=True,
        metadata={"num_edges": 6, "num_features": 8, "split_sizes": {"train": 3, "valid": 1, "test": 2}},
    )


def test_heads_forward() -> None:
    g = tiny_graph()
    cls = GraphSAGEClassifier(8, 16, 3, num_layers=2, dropout=0.0)
    out = cls(g.x, g.undirected_edge_index)
    assert out.shape == (6, 3)
    assert torch.isfinite(out).all()

    mlp = TextMLP(8, 16, 3, num_layers=2, dropout=0.0)
    assert mlp(g.x).shape == (6, 3)

    dual = DualHeadModel(8, 16, 3, num_layers=2, dropout=0.0)
    h = dual.classifier.encode(g.x, g.undirected_edge_index)
    q = dual.qa_head.question_repr(h[0], QTYPE_TO_IDX["1hop"], 1)
    scores = dual.qa_head.score(q, h[[1, 2, 3]])
    assert scores.shape == (3,)


def test_templates_and_hits() -> None:
    g = tiny_graph()
    rng = random.Random(0)
    items = generate_for_seed(g, 0, "train", rng)
    types = {i["q_type"] for i in items}
    assert "1hop" in types
    assert "majority" in types
    assert majority_subject(g, 0) == 1

    item = next(i for i in items if i["q_type"] == "1hop")
    cands = sample_candidates(g, item, 8, rng)
    assert item["gold_node"] in cands
    ranked = majority_heuristic_rank(g, item["seed"], cands, item["q_type"], item["target_subject"])
    assert hits_at_k(ranked, item["gold_node"])["hits@1"] in (0.0, 1.0)


def test_shuffle_and_metrics() -> None:
    g = tiny_graph()
    xs = shuffle_features(g.x, 0)
    assert xs.shape == g.x.shape
    pred = g.y_flat()
    m = classification_metrics(g.y_flat(), pred, g.split_idx["train"])
    assert m["acc"] == 1.0
    assert m["macro_f1"] == 1.0


if __name__ == "__main__":
    test_heads_forward()
    test_templates_and_hits()
    test_shuffle_and_metrics()
    print("synthetic tests passed")
