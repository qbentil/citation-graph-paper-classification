"""Text-only MLP, shuffled-feature GraphSAGE, and majority-subject QA heuristic."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.data import ArxivGraph, neighbor_label_counts
from src.model import GraphSAGEClassifier


class TextMLP(nn.Module):
    """Feature-only MLP (official OGB ogbn-arxiv MLP baseline)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_classes: int,
        num_layers: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.lins = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.lins.append(nn.Linear(in_channels, hidden_channels))
        self.bns.append(nn.BatchNorm1d(hidden_channels))
        for _ in range(max(0, num_layers - 2)):
            self.lins.append(nn.Linear(hidden_channels, hidden_channels))
            self.bns.append(nn.BatchNorm1d(hidden_channels))
        self.lins.append(nn.Linear(hidden_channels, num_classes))

    def reset_parameters(self) -> None:
        for lin in self.lins:
            lin.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, lin in enumerate(self.lins[:-1]):
            x = lin(x)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return F.log_softmax(self.lins[-1](x), dim=-1)


def shuffle_features(x: torch.Tensor, seed: int) -> torch.Tensor:
    """Permute node feature rows so the GNN sees structure without aligned text."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    perm = torch.randperm(x.size(0), generator=g)
    return x[perm]


def build_shuffled_classifier(
    in_channels: int,
    hidden_channels: int,
    num_classes: int,
    num_layers: int = 2,
    dropout: float = 0.5,
) -> GraphSAGEClassifier:
    return GraphSAGEClassifier(in_channels, hidden_channels, num_classes, num_layers, dropout)


def majority_subject(graph: ArxivGraph, seed: int) -> int | None:
    counts = neighbor_label_counts(graph, seed)
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]


def majority_heuristic_rank(
    graph: ArxivGraph,
    seed: int,
    candidates: list[int],
    q_type: str,
    target_subject: int | None,
) -> list[int]:
    """Rank candidates without a learned model.

    1-hop / 2-hop: prefer nodes whose gold label matches the target subject.
    majority: prefer nodes whose label matches the neighbourhood majority subject.
    Ties broken by higher citation degree (more cited), then node id.
    """
    y = graph.y_flat()
    subject = target_subject if q_type != "majority" else majority_subject(graph, seed)

    def key(v: int) -> tuple:
        label = int(y[v])
        match = 0 if (subject is not None and label == subject) else 1
        degree = -(len(graph.cited_by[v]) + len(graph.cites[v]))
        return (match, degree, v)

    return sorted(candidates, key=key)
