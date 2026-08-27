"""GraphSAGE encoder plus subject (Head A) and template-QA (Head B) heads."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import SAGEConv

QTYPES = ("1hop", "2hop", "majority")
QTYPE_TO_IDX = {name: i for i, name in enumerate(QTYPES)}
NUM_QTYPES = len(QTYPES)


class GraphSAGEEncoder(nn.Module):
    """Two-layer (by default) GraphSAGE encoder based on the official OGB example."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_layers: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        self.num_layers = num_layers
        self.dropout = dropout
        self.hidden_channels = hidden_channels

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        self.bns.append(nn.BatchNorm1d(hidden_channels))
        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
            self.bns.append(nn.BatchNorm1d(hidden_channels))

    def reset_parameters(self) -> None:
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class SubjectHead(nn.Module):
    """Head A: linear classifier over GraphSAGE embeddings."""

    def __init__(self, hidden_channels: int, num_classes: int) -> None:
        super().__init__()
        self.lin = nn.Linear(hidden_channels, num_classes)

    def reset_parameters(self) -> None:
        self.lin.reset_parameters()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(self.lin(h), dim=-1)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.lin(h)


class GraphSAGEClassifier(nn.Module):
    """Encoder + Head A (subject classification)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_classes: int,
        num_layers: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.encoder = GraphSAGEEncoder(in_channels, hidden_channels, num_layers, dropout)
        self.head = SubjectHead(hidden_channels, num_classes)
        self.num_classes = num_classes
        self.hidden_channels = hidden_channels

    def reset_parameters(self) -> None:
        self.encoder.reset_parameters()
        self.head.reset_parameters()

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, edge_index)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x, edge_index))


class QAHead(nn.Module):
    """Head B: score candidate nodes for a template question + seed paper."""

    def __init__(
        self,
        emb_dim: int,
        num_classes: int,
        hidden: int = 256,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.num_classes = num_classes
        q_dim = emb_dim + NUM_QTYPES + num_classes
        self.mlp = nn.Sequential(
            nn.Linear(q_dim + emb_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def reset_parameters(self) -> None:
        for module in self.mlp:
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()

    def question_repr(
        self,
        seed_emb: torch.Tensor,
        q_type_idx: int | torch.Tensor,
        subject_idx: int | None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Build [seed_emb; q_type one-hot; subject one-hot]. Subject is zero for majority."""
        if seed_emb.dim() == 1:
            seed_emb = seed_emb.unsqueeze(0)
        device = device or seed_emb.device
        batch = seed_emb.size(0)

        if isinstance(q_type_idx, int):
            type_idx = torch.full((batch,), q_type_idx, device=device, dtype=torch.long)
        else:
            type_idx = q_type_idx.to(device=device, dtype=torch.long)

        type_oh = F.one_hot(type_idx, NUM_QTYPES).float()
        subj_oh = torch.zeros(batch, self.num_classes, device=device)
        if subject_idx is not None:
            if isinstance(subject_idx, int):
                subj_idx = torch.full((batch,), subject_idx, device=device, dtype=torch.long)
            else:
                subj_idx = subject_idx.to(device=device, dtype=torch.long)
            # majority questions keep a zero subject vector (no label leak)
            use = type_idx != QTYPE_TO_IDX["majority"]
            if use.any():
                subj_oh[use] = F.one_hot(subj_idx[use], self.num_classes).float()
        return torch.cat([seed_emb, type_oh, subj_oh], dim=-1)

    def score(self, q_repr: torch.Tensor, cand_emb: torch.Tensor) -> torch.Tensor:
        """Score each candidate. q_repr: [Q], cand_emb: [C, D] → [C]."""
        if q_repr.dim() == 2:
            q_repr = q_repr.squeeze(0)
        n = cand_emb.size(0)
        q = q_repr.unsqueeze(0).expand(n, -1)
        return self.mlp(torch.cat([q, cand_emb], dim=-1)).squeeze(-1)

    def forward(self, q_repr: torch.Tensor, cand_emb: torch.Tensor) -> torch.Tensor:
        return self.score(q_repr, cand_emb)


class DualHeadModel(nn.Module):
    """Shared GraphSAGE encoder with subject and QA heads."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_classes: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        qa_hidden: int = 256,
    ) -> None:
        super().__init__()
        self.classifier = GraphSAGEClassifier(
            in_channels, hidden_channels, num_classes, num_layers, dropout
        )
        self.qa_head = QAHead(hidden_channels, num_classes, qa_hidden, dropout)

    @property
    def encoder(self) -> GraphSAGEEncoder:
        return self.classifier.encoder

    def reset_parameters(self) -> None:
        self.classifier.reset_parameters()
        self.qa_head.reset_parameters()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.classifier(x, edge_index)
