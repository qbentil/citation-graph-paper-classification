"""Classification (acc, macro-F1) and QA Hits@k evaluation."""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from sklearn.metrics import f1_score

from src.baselines import TextMLP, majority_heuristic_rank, shuffle_features
from src.data import ArxivGraph, load_arxiv
from src.model import DualHeadModel, GraphSAGEClassifier
from src.qa_templates import read_jsonl, sample_candidates
from src.utils import get_device, load_checkpoint, load_config, load_json, resolve_path, save_json

_OGB_EVAL = None


def _ogb_evaluator():
    global _OGB_EVAL
    if _OGB_EVAL is None:
        from ogb.nodeproppred import Evaluator

        _OGB_EVAL = Evaluator(name="ogbn-arxiv")
    return _OGB_EVAL


def classification_metrics(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    idx: torch.Tensor,
) -> dict[str, float]:
    y_true = y_true.view(-1).cpu()
    y_pred = y_pred.view(-1).cpu()
    idx = idx.cpu()
    yt = y_true[idx]
    yp = y_pred[idx]
    acc = float(
        _ogb_evaluator().eval({"y_true": yt.unsqueeze(1), "y_pred": yp.unsqueeze(1)})["acc"]
    )
    macro_f1 = float(f1_score(yt.numpy(), yp.numpy(), average="macro", zero_division=0))
    return {"acc": acc, "macro_f1": macro_f1}


def hits_at_k(ranked: list[int], gold: int, ks: tuple[int, ...] = (1, 3)) -> dict[str, float]:
    return {f"hits@{k}": float(gold in ranked[:k]) for k in ks}


@torch.no_grad()
def rank_with_qa_head(
    qa_head,
    emb: torch.Tensor,
    item: dict[str, Any],
    candidates: list[int],
    device: torch.device,
) -> list[int]:
    seed_emb = emb[item["seed"]]
    cand_emb = emb[candidates]
    q_repr = qa_head.question_repr(
        seed_emb, int(item["q_type_idx"]), item.get("target_subject"), device=device
    )
    scores = qa_head.score(q_repr, cand_emb)
    order = torch.argsort(scores, descending=True).tolist()
    return [candidates[i] for i in order]


def evaluate_qa(
    qa_head,
    emb: torch.Tensor,
    graph: ArxivGraph,
    items: list[dict[str, Any]],
    max_candidates: int,
    seed: int,
    heuristic: bool = False,
) -> dict[str, Any]:
    rng = random.Random(seed)
    device = emb.device if emb is not None and torch.is_tensor(emb) else torch.device("cpu")
    by_type: dict[str, list[dict[str, float]]] = defaultdict(list)

    for item in items:
        cands = sample_candidates(graph, item, max_candidates, rng)
        if item["gold_node"] not in cands:
            continue
        if heuristic or qa_head is None:
            ranked = majority_heuristic_rank(
                graph, item["seed"], cands, item["q_type"], item.get("target_subject")
            )
        else:
            ranked = rank_with_qa_head(qa_head, emb, item, cands, device)
        scores = hits_at_k(ranked, item["gold_node"])
        by_type[item["q_type"]].append(scores)
        by_type["overall"].append(scores)

    def _avg(rows: list[dict[str, float]]) -> dict[str, float]:
        if not rows:
            return {"hits@1": 0.0, "hits@3": 0.0, "n": 0}
        return {
            "hits@1": sum(r["hits@1"] for r in rows) / len(rows),
            "hits@3": sum(r["hits@3"] for r in rows) / len(rows),
            "n": len(rows),
        }

    return {k: _avg(v) for k, v in by_type.items()}


def _load_cls_model(kind: str, graph: ArxivGraph, cfg: dict, ckpt: Path, device: torch.device):
    m = cfg["model"]
    if kind == "mlp_text":
        model = TextMLP(graph.x.size(-1), m["hidden_channels"], graph.num_classes, m["num_layers"], m["dropout"])
    else:
        model = GraphSAGEClassifier(
            graph.x.size(-1), m["hidden_channels"], graph.num_classes, m["num_layers"], m["dropout"]
        )
    blob = load_checkpoint(ckpt, map_location=device)
    model.load_state_dict(blob["model"])
    return model.to(device).eval()


@torch.no_grad()
def eval_checkpoint_classifier(
    kind: str,
    graph: ArxivGraph,
    cfg: dict,
    device: torch.device,
) -> dict[str, Any] | None:
    ckpt = resolve_path(cfg, "checkpoints") / f"{kind}.pt"
    if not ckpt.exists():
        return None
    model = _load_cls_model(kind, graph, cfg, ckpt, device)
    x = graph.x
    if kind == "graphsage_shuffled":
        x = shuffle_features(graph.x, int(cfg["seed"]))
    if kind == "mlp_text":
        out = model(x.to(device))
    else:
        out = model(x.to(device), graph.undirected_edge_index.to(device))
    pred = out.argmax(dim=-1).cpu()
    return {
        split: classification_metrics(graph.y_flat(), pred, graph.split_idx[split])
        for split in ("train", "valid", "test")
    }


def write_ablation(cfg: dict) -> dict[str, Any]:
    """Assemble text vs graph vs both from per-model metric files."""
    metrics_dir = resolve_path(cfg, "metrics")
    mapping = {
        "text": "mlp_text",
        "graph": "graphsage_shuffled",
        "both": "graphsage",
    }
    ablation: dict[str, Any] = {"classification": {}, "note": "text = MLP on features; graph = GraphSAGE + shuffled features; both = GraphSAGE + text features"}
    for label, fname in mapping.items():
        path = metrics_dir / f"{fname}.json"
        if path.exists():
            blob = load_json(path)
            ablation["classification"][label] = {
                "model": fname,
                **blob.get("metrics", {}).get("test", {}),
            }
    qa_path = metrics_dir / "qa.json"
    if qa_path.exists():
        ablation["qa"] = load_json(qa_path)
    save_json(ablation, metrics_dir / "ablation.json")
    print(f"Wrote {metrics_dir / 'ablation.json'}")
    return ablation


def run_eval(cfg: dict, device: torch.device, skip_qa: bool = False) -> dict[str, Any]:
    graph = load_arxiv(cfg["data"]["root"], load_text=False)
    out: dict[str, Any] = {"classification": {}}
    for kind in ("mlp_text", "graphsage", "graphsage_shuffled"):
        metrics = eval_checkpoint_classifier(kind, graph, cfg, device)
        if metrics:
            out["classification"][kind] = metrics
            save_json({"name": kind, "metrics": metrics}, resolve_path(cfg, "metrics") / f"{kind}.json")
            print(kind, metrics["test"])

    if not skip_qa:
        qa_ckpt = resolve_path(cfg, "checkpoints") / "qa.pt"
        test_path = resolve_path(cfg, "qa") / "test.jsonl"
        if qa_ckpt.exists() and test_path.exists():
            mcfg = cfg["model"]
            model = DualHeadModel(
                graph.x.size(-1),
                mcfg["hidden_channels"],
                graph.num_classes,
                mcfg["num_layers"],
                mcfg["dropout"],
                mcfg.get("qa_hidden", 256),
            ).to(device)
            blob = load_checkpoint(qa_ckpt, map_location=device)
            model.classifier.load_state_dict(blob["classifier"])
            model.qa_head.load_state_dict(blob["qa_head"])
            model.eval()
            with torch.no_grad():
                emb = model.classifier.encode(
                    graph.x.to(device), graph.undirected_edge_index.to(device)
                )
            items = read_jsonl(test_path)
            max_c = int(cfg["qa"]["max_candidates"])
            learned = evaluate_qa(model.qa_head, emb, graph, items, max_c, cfg["qa"]["seed"] + 11)
            heuristic = evaluate_qa(None, emb, graph, items, max_c, cfg["qa"]["seed"] + 11, heuristic=True)
            out["qa"] = {"learned": learned, "majority_heuristic": heuristic}
            save_json({"name": "qa", "test": learned, "majority_heuristic": heuristic}, resolve_path(cfg, "metrics") / "qa.json")
            print("QA learned", learned)
            print("QA heuristic", heuristic)

    write_ablation(cfg)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved checkpoints")
    parser.add_argument("--config", default=None)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--skip-qa", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = get_device(True) if args.device == "auto" else torch.device(args.device)
    run_eval(cfg, device, skip_qa=args.skip_qa)


if __name__ == "__main__":
    main()
