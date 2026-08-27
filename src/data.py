"""Load ogbn-arxiv, official splits, label names, and optional titles."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.utils import to_undirected

from src.utils import project_root

TITLEABS_URL = "https://snap.stanford.edu/ogb/data/misc/ogbn_arxiv/titleabs.tsv.gz"
LABEL_MAP_CANDIDATES = (
    "labelidx2arxivcategeory.csv.gz",  # official OGB filename (typo preserved)
    "labelidx2arxivcategory.csv.gz",
)


@dataclass
class ArxivGraph:
    x: torch.Tensor
    y: torch.Tensor
    edge_index: torch.Tensor
    undirected_edge_index: torch.Tensor
    split_idx: dict[str, torch.Tensor]
    num_classes: int
    label_names: list[str]
    paper_ids: list[int]
    titles: list[str]
    abstracts: list[str]
    cites: list[list[int]]
    cited_by: list[list[int]]
    num_nodes: int
    root: Path
    has_text: bool = False
    metadata: dict = field(default_factory=dict)

    def y_flat(self) -> torch.Tensor:
        return self.y.view(-1)


def _data_root(root: str | Path) -> Path:
    root = Path(root)
    if not root.is_absolute():
        root = project_root() / root
    root.mkdir(parents=True, exist_ok=True)
    return root


def _dataset_dir(root: Path) -> Path:
    return root / "ogbn_arxiv"


def _read_label_names(mapping_dir: Path, num_classes: int) -> list[str]:
    path = None
    for name in LABEL_MAP_CANDIDATES:
        candidate = mapping_dir / name
        if candidate.exists():
            path = candidate
            break
    if path is None:
        return [f"class_{i}" for i in range(num_classes)]

    df = pd.read_csv(path)
    cols = [c.lower().strip() for c in df.columns]
    df.columns = cols
    idx_col = next((c for c in cols if "label" in c or "idx" in c), cols[0])
    name_col = next((c for c in cols if c != idx_col), cols[-1])
    names = [f"class_{i}" for i in range(num_classes)]
    for _, row in df.iterrows():
        idx = int(row[idx_col])
        raw = str(row[name_col])
        names[idx] = _pretty_arxiv_category(raw) if idx < num_classes else raw
    return names


def _pretty_arxiv_category(raw: str) -> str:
    """Turn 'arxiv cs na' into 'cs.NA'."""
    parts = raw.replace("arxiv", "").strip().split()
    if len(parts) >= 2:
        return f"{parts[0]}.{parts[1].upper()}"
    return raw.strip()


def _read_paper_ids(mapping_dir: Path, num_nodes: int) -> list[int]:
    path = mapping_dir / "nodeidx2paperid.csv.gz"
    ids = list(range(num_nodes))
    if not path.exists():
        return ids
    df = pd.read_csv(path)
    cols = [c.lower().strip() for c in df.columns]
    df.columns = cols
    node_col = next((c for c in cols if c.startswith("node")), cols[0])
    paper_col = next((c for c in cols if "paper" in c), cols[-1] if cols[-1] != node_col else cols[0])
    node_idx = df[node_col].to_numpy()
    paper_idx = df[paper_col].to_numpy()
    for n, p in zip(node_idx, paper_idx):
        n = int(n)
        if 0 <= n < num_nodes:
            ids[n] = int(p)
    return ids


def _build_adjacency(edge_index: torch.Tensor, num_nodes: int) -> tuple[list[list[int]], list[list[int]]]:
    cites: list[list[int]] = [[] for _ in range(num_nodes)]
    cited_by: list[list[int]] = [[] for _ in range(num_nodes)]
    src = edge_index[0].tolist()
    dst = edge_index[1].tolist()
    for i, j in zip(src, dst):
        cites[i].append(j)
        cited_by[j].append(i)
    return cites, cited_by


def titleabs_path(root: str | Path) -> Path:
    return _dataset_dir(_data_root(root)) / "titleabs.tsv.gz"


def extract_titleabs(root: str | Path) -> Path | None:
    """OGB ships titleabs as a .tar.gz named .tsv.gz. Return the inner TSV path."""
    import tarfile

    archive = titleabs_path(root)
    dest_dir = _dataset_dir(_data_root(root))
    tsv = dest_dir / "titleabs.tsv"
    if tsv.exists() and tsv.stat().st_size > 0:
        return tsv
    if not archive.exists():
        return None
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive, "r:gz") as tar:
            try:
                tar.extractall(dest_dir, filter="data")
            except TypeError:
                tar.extractall(dest_dir)
        if tsv.exists():
            return tsv
    return archive


def load_titleabs(
    root: str | Path,
    paper_ids: list[int],
) -> tuple[list[str], list[str], bool]:
    """Map MAG paper ids to titles/abstracts if titleabs.tsv.gz is present."""
    n = len(paper_ids)
    titles = [f"Paper {i}" for i in range(n)]
    abstracts = [""] * n
    path = extract_titleabs(root)
    if path is None or not path.exists():
        return titles, abstracts, False

    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["pid", "title", "abstract"],
        dtype={"pid": str, "title": str, "abstract": str},
    )
    df = df[pd.to_numeric(df["pid"], errors="coerce").notna()].copy()
    df["pid"] = df["pid"].astype(int)
    lookup = {
        int(row.pid): (str(row.title) if pd.notna(row.title) else "", str(row.abstract) if pd.notna(row.abstract) else "")
        for row in df.itertuples(index=False)
    }
    hit = 0
    for i, pid in enumerate(paper_ids):
        text = lookup.get(int(pid))
        if text:
            titles[i], abstracts[i] = text
            hit += 1
    return titles, abstracts, hit > 0


def load_arxiv(
    root: str | Path = "data",
    load_text: bool = True,
) -> ArxivGraph:
    """Download (if needed) and load ogbn-arxiv with mappings."""
    from ogb.nodeproppred import PygNodePropPredDataset

    root = _data_root(root)
    dataset = PygNodePropPredDataset(name="ogbn-arxiv", root=str(root))
    data = dataset[0]
    split_idx = dataset.get_idx_split()
    num_nodes = int(data.num_nodes)
    y = data.y.long()
    if y.dim() == 1:
        y = y.unsqueeze(1)

    undirected = to_undirected(data.edge_index, num_nodes=num_nodes)
    cites, cited_by = _build_adjacency(data.edge_index, num_nodes)

    mapping_dir = _dataset_dir(root) / "mapping"
    label_names = _read_label_names(mapping_dir, dataset.num_classes)
    paper_ids = list(range(num_nodes))
    titles = [f"Paper {i}" for i in range(num_nodes)]
    abstracts = [""] * num_nodes
    has_text = False
    if load_text:
        paper_ids = _read_paper_ids(mapping_dir, num_nodes)
        titles, abstracts, has_text = load_titleabs(root, paper_ids)

    return ArxivGraph(
        x=data.x.float(),
        y=y,
        edge_index=data.edge_index.long(),
        undirected_edge_index=undirected.long(),
        split_idx={k: v.long() for k, v in split_idx.items()},
        num_classes=int(dataset.num_classes),
        label_names=label_names,
        paper_ids=paper_ids,
        titles=titles,
        abstracts=abstracts,
        cites=cites,
        cited_by=cited_by,
        num_nodes=num_nodes,
        root=root,
        has_text=has_text,
        metadata={
            "num_edges": int(data.edge_index.size(1)),
            "num_features": int(data.num_features),
            "split_sizes": {k: int(v.numel()) for k, v in split_idx.items()},
        },
    )


def k_hop_nodes(
    seed: int,
    cites: list[list[int]],
    cited_by: list[list[int]] | None,
    k: int,
    undirected: bool = True,
    exclude_seed: bool = True,
) -> dict[int, int]:
    """BFS hop distance from seed. Returns {node: hop}."""
    dist = {seed: 0}
    frontier = [seed]
    for hop in range(1, k + 1):
        nxt: list[int] = []
        for u in frontier:
            nbrs = list(cites[u])
            if undirected and cited_by is not None:
                nbrs.extend(cited_by[u])
            for v in nbrs:
                if v not in dist:
                    dist[v] = hop
                    nxt.append(v)
        frontier = nxt
        if not frontier:
            break
    if exclude_seed:
        dist.pop(seed, None)
    return dist


def induced_subgraph(
    nodes: list[int],
    cites: list[list[int]],
) -> list[tuple[int, int]]:
    """Directed citation edges among `nodes`."""
    allowed = set(nodes)
    edges: list[tuple[int, int]] = []
    for u in nodes:
        for v in cites[u]:
            if v in allowed:
                edges.append((u, v))
    return edges


def split_mask(graph: ArxivGraph, split: str) -> set[int]:
    return set(graph.split_idx[split].tolist())


def neighbor_label_counts(graph: ArxivGraph, seed: int) -> dict[int, int]:
    counts: dict[int, int] = defaultdict(int)
    y = graph.y_flat()
    for v in graph.cites[seed]:
        counts[int(y[v])] += 1
    return dict(counts)
