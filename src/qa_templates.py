"""Generate template 1-hop / 2-hop / majority questions from the citation graph."""

from __future__ import annotations

import argparse
import json
import random
from collections import deque
from pathlib import Path
from typing import Any, Iterable

from src.data import ArxivGraph, k_hop_nodes, load_arxiv, neighbor_label_counts
from src.model import QTYPE_TO_IDX
from src.utils import load_config, resolve_path, set_seed

QUESTION_TEXT = {
    "1hop": "Which paper cited by {seed} has subject {subject}?",
    "2hop": "Which paper cited by a paper cited by {seed} has subject {subject}?",
    "majority": "Which cited neighbour of {seed} has the majority subject among its citations?",
}


def _label_name(graph: ArxivGraph, idx: int) -> str:
    if 0 <= idx < len(graph.label_names):
        return graph.label_names[idx]
    return f"class_{idx}"


def _paper_title(graph: ArxivGraph, node: int) -> str:
    return graph.titles[node] if 0 <= node < len(graph.titles) else f"Paper {node}"


def render_question(graph: ArxivGraph, item: dict[str, Any]) -> str:
    seed = int(item["seed"])
    seed_name = f'[{seed}] "{_paper_title(graph, seed)}"'
    if item["q_type"] == "majority":
        return QUESTION_TEXT["majority"].format(seed=seed_name)
    subject = _label_name(graph, int(item["target_subject"]))
    return QUESTION_TEXT[item["q_type"]].format(seed=seed_name, subject=subject)


def find_path(cites: list[list[int]], src: int, dst: int, max_hops: int = 3) -> list[int]:
    """Shortest directed citation path src → … → dst (src cites along the path)."""
    if src == dst:
        return [src]
    prev: dict[int, int] = {src: -1}
    q: deque[int] = deque([src])
    depth = {src: 0}
    while q:
        u = q.popleft()
        if depth[u] >= max_hops:
            continue
        for v in cites[u]:
            if v in prev:
                continue
            prev[v] = u
            depth[v] = depth[u] + 1
            if v == dst:
                path = [dst]
                cur = dst
                while prev[cur] != -1:
                    cur = prev[cur]
                    path.append(cur)
                path.reverse()
                return path
            q.append(v)
    return [src, dst]


def two_hop_nodes(graph: ArxivGraph, seed: int) -> dict[int, int]:
    """Map 2-hop cited-of-cited node → a 1-hop intermediate."""
    first = set(graph.cites[seed])
    mid_of: dict[int, int] = {}
    for mid in graph.cites[seed]:
        for v in graph.cites[mid]:
            if v == seed or v in first or v in mid_of:
                continue
            mid_of[v] = mid
    return mid_of


def _eligible_seeds(graph: ArxivGraph, split: str) -> list[int]:
    allowed = set(graph.split_idx[split].tolist())
    return [n for n in allowed if len(graph.cites[n]) >= 2]


def _make_item(
    graph: ArxivGraph,
    q_type: str,
    seed: int,
    gold: int,
    target_subject: int | None,
    hop: int,
    path: list[int],
    split: str,
    qid: str,
) -> dict[str, Any]:
    return {
        "qid": qid,
        "q_type": q_type,
        "q_type_idx": QTYPE_TO_IDX[q_type],
        "seed": int(seed),
        "gold_node": int(gold),
        "target_subject": None if target_subject is None else int(target_subject),
        "hop": hop,
        "path": [int(p) for p in path],
        "split": split,
        "seed_title": _paper_title(graph, seed),
        "gold_title": _paper_title(graph, gold),
        "subject_name": None if target_subject is None else _label_name(graph, target_subject),
    }


def generate_for_seed(
    graph: ArxivGraph,
    seed: int,
    split: str,
    rng: random.Random,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    y = graph.y_flat()
    cited = graph.cites[seed]
    if len(cited) < 2:
        return items

    # 1-hop: pick a cited paper; question asks for that paper's subject
    gold_1 = rng.choice(cited)
    subj_1 = int(y[gold_1])
    items.append(
        _make_item(
            graph,
            "1hop",
            seed,
            gold_1,
            subj_1,
            hop=1,
            path=[seed, gold_1],
            split=split,
            qid=f"{split}-{seed}-1hop",
        )
    )

    # 2-hop: cited-of-cited paper with a target subject
    mid_of = two_hop_nodes(graph, seed)
    if mid_of:
        gold_2 = rng.choice(list(mid_of.keys()))
        mid = mid_of[gold_2]
        subj_2 = int(y[gold_2])
        items.append(
            _make_item(
                graph,
                "2hop",
                seed,
                gold_2,
                subj_2,
                hop=2,
                path=[seed, mid, gold_2],
                split=split,
                qid=f"{split}-{seed}-2hop",
            )
        )

    # majority neighbourhood subject → a cited paper that has that subject
    counts = neighbor_label_counts(graph, seed)
    if counts:
        maj = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        maj_nodes = [v for v in cited if int(y[v]) == maj]
        if maj_nodes:
            gold_m = rng.choice(maj_nodes)
            items.append(
                _make_item(
                    graph,
                    "majority",
                    seed,
                    gold_m,
                    maj,
                    hop=1,
                    path=[seed, gold_m],
                    split=split,
                    qid=f"{split}-{seed}-majority",
                )
            )
    return items


def generate_questions(
    graph: ArxivGraph,
    split: str,
    max_items: int,
    seed: int = 42,
    types: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Generate template questions. `split` restricts seed papers (leakage rule)."""
    split_salt = {"train": 0, "valid": 1, "test": 2}.get(split, 3)
    rng = random.Random(seed + split_salt * 1009)
    seeds = _eligible_seeds(graph, split)
    rng.shuffle(seeds)
    wanted = set(types) if types else set(QTYPE_TO_IDX)
    per_type = max(1, max_items // max(len(wanted), 1))
    buckets: dict[str, list[dict[str, Any]]] = {t: [] for t in wanted}

    for s in seeds:
        if all(len(buckets[t]) >= per_type for t in wanted):
            break
        for item in generate_for_seed(graph, s, split, rng):
            t = item["q_type"]
            if t in buckets and len(buckets[t]) < per_type:
                buckets[t].append(item)

    items: list[dict[str, Any]] = []
    for t in wanted:
        items.extend(buckets[t])
    rng.shuffle(items)
    return items[:max_items]


def sample_candidates(
    graph: ArxivGraph,
    item: dict[str, Any],
    max_candidates: int,
    rng: random.Random,
) -> list[int]:
    """Sample a k-hop neighbourhood, always including the gold node."""
    seed = int(item["seed"])
    gold = int(item["gold_node"])
    q_type = item["q_type"]

    if q_type == "1hop" or q_type == "majority":
        pool = [v for v in graph.cites[seed] if v != seed]
    else:
        pool = list(two_hop_nodes(graph, seed).keys())
        if len(pool) < 8:
            extra = k_hop_nodes(seed, graph.cites, graph.cited_by, k=2, undirected=False)
            pool = list({*pool, *extra.keys()})

    pool = [v for v in pool if v != seed]
    if gold not in pool:
        pool.append(gold)

    if len(pool) <= max_candidates:
        rng.shuffle(pool)
        return pool

    others = [v for v in pool if v != gold]
    rng.shuffle(others)
    chosen = [gold] + others[: max_candidates - 1]
    rng.shuffle(chosen)
    return chosen


def pick_demo_question(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Prefer a 2-hop item with a 3-node path for the class demo."""
    twohop = [q for q in items if q["q_type"] == "2hop" and len(q.get("path", [])) == 3]
    if twohop:
        twohop.sort(key=lambda q: q["seed"])
        return twohop[0]
    return items[0] if items else None


def write_jsonl(items: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def generate_and_save(cfg: dict[str, Any] | None = None) -> dict[str, Path]:
    cfg = cfg or load_config()
    set_seed(int(cfg["qa"]["seed"]))
    graph = load_arxiv(cfg["data"]["root"], load_text=True)
    qa_dir = resolve_path(cfg, "qa")
    qa_dir.mkdir(parents=True, exist_ok=True)

    train_items = generate_questions(
        graph, "train", int(cfg["qa"]["max_train"]), seed=int(cfg["qa"]["seed"])
    )
    valid_items = generate_questions(
        graph, "valid", int(cfg["qa"]["max_eval"]), seed=int(cfg["qa"]["seed"]) + 1
    )
    test_items = generate_questions(
        graph, "test", int(cfg["qa"]["max_eval"]), seed=int(cfg["qa"]["seed"]) + 2
    )

    paths = {
        "train": qa_dir / "train.jsonl",
        "valid": qa_dir / "valid.jsonl",
        "test": qa_dir / "test.jsonl",
    }
    write_jsonl(train_items, paths["train"])
    write_jsonl(valid_items, paths["valid"])
    write_jsonl(test_items, paths["test"])

    demo = pick_demo_question(test_items) or pick_demo_question(valid_items)
    if demo:
        demo = dict(demo)
        demo["question"] = render_question(graph, demo)
        (qa_dir / "demo.json").write_text(json.dumps(demo, indent=2), encoding="utf-8")
        paths["demo"] = qa_dir / "demo.json"

    print(
        f"Wrote {len(train_items)} train, {len(valid_items)} valid, "
        f"{len(test_items)} test questions → {qa_dir}"
    )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate template QA items")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    generate_and_save(load_config(args.config) if args.config else load_config())


if __name__ == "__main__":
    main()
