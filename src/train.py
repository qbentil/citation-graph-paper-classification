"""Train Head A (subject classification) and Head B (template QA)."""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F
from torch.optim import Adam

from src.baselines import TextMLP, shuffle_features
from src.data import ArxivGraph, load_arxiv
from src.evaluate import classification_metrics, evaluate_qa, write_ablation
from src.model import DualHeadModel, GraphSAGEClassifier
from src.qa_templates import generate_and_save, read_jsonl, sample_candidates
from src.utils import get_device, load_checkpoint, load_config, resolve_path, save_json, set_seed


def _ckpt_dir(cfg: dict) -> Path:
    path = resolve_path(cfg, "checkpoints")
    path.mkdir(parents=True, exist_ok=True)
    return path


@torch.no_grad()
def _cls_scores(model, graph: ArxivGraph, x: torch.Tensor, device: torch.device):
    model.eval()
    if isinstance(model, TextMLP):
        out = model(x.to(device))
    else:
        out = model(x.to(device), graph.undirected_edge_index.to(device))
    pred = out.argmax(dim=-1).cpu()
    return pred


def train_classifier(
    model: torch.nn.Module,
    graph: ArxivGraph,
    x: torch.Tensor,
    cfg: dict,
    device: torch.device,
    name: str,
) -> dict:
    epochs = int(cfg["train"]["epochs"])
    lr = float(cfg["train"]["lr"])
    log_steps = int(cfg["train"]["log_steps"])
    y = graph.y_flat().to(device)
    train_idx = graph.split_idx["train"].to(device)
    x_dev = x.to(device)
    edge = graph.undirected_edge_index.to(device)
    is_mlp = isinstance(model, TextMLP)

    model = model.to(device)
    model.reset_parameters()
    opt = Adam(model.parameters(), lr=lr)
    history: list[dict] = []
    best = {"valid_acc": -1.0, "state": None}

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        out = model(x_dev) if is_mlp else model(x_dev, edge)
        loss = F.nll_loss(out[train_idx], y[train_idx])
        loss.backward()
        opt.step()

        if epoch % log_steps == 0 or epoch == epochs:
            pred = _cls_scores(model, graph, x, device)
            metrics = {
                split: classification_metrics(graph.y_flat(), pred, graph.split_idx[split])
                for split in ("train", "valid", "test")
            }
            row = {
                "epoch": epoch,
                "loss": float(loss.item()),
                "train_acc": metrics["train"]["acc"],
                "valid_acc": metrics["valid"]["acc"],
                "test_acc": metrics["test"]["acc"],
                "test_macro_f1": metrics["test"]["macro_f1"],
            }
            history.append(row)
            print(
                f"[{name}] epoch {epoch:03d}  loss={row['loss']:.4f}  "
                f"train={row['train_acc']:.4f}  valid={row['valid_acc']:.4f}  "
                f"test={row['test_acc']:.4f}  f1={row['test_macro_f1']:.4f}"
            )
            if row["valid_acc"] >= best["valid_acc"]:
                best = {"valid_acc": row["valid_acc"], "state": {k: v.cpu().clone() for k, v in model.state_dict().items()}, "metrics": metrics}

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    ckpt = _ckpt_dir(cfg) / f"{name}.pt"
    torch.save({"model": model.state_dict(), "name": name, "config": cfg["model"]}, ckpt)
    print(f"Saved {ckpt}")

    pred = _cls_scores(model, graph, x, device)
    final = {split: classification_metrics(graph.y_flat(), pred, graph.split_idx[split]) for split in ("train", "valid", "test")}
    result = {"name": name, "checkpoint": str(ckpt), "metrics": final, "history": history}
    save_json(result, resolve_path(cfg, "metrics") / f"{name}.json")
    return result


def _build_classifier(cfg: dict, in_channels: int, num_classes: int, kind: str) -> torch.nn.Module:
    m = cfg["model"]
    if kind == "mlp":
        return TextMLP(in_channels, m["hidden_channels"], num_classes, m["num_layers"], m["dropout"])
    return GraphSAGEClassifier(
        in_channels, m["hidden_channels"], num_classes, m["num_layers"], m["dropout"]
    )


def train_qa(cfg: dict, graph: ArxivGraph, device: torch.device) -> dict:
    qa_dir = resolve_path(cfg, "qa")
    train_path = qa_dir / "train.jsonl"
    if not train_path.exists():
        generate_and_save(cfg)

    train_items = read_jsonl(qa_dir / "train.jsonl")
    valid_items = read_jsonl(qa_dir / "valid.jsonl") if (qa_dir / "valid.jsonl").exists() else []
    test_items = read_jsonl(qa_dir / "test.jsonl") if (qa_dir / "test.jsonl").exists() else []

    mcfg = cfg["model"]
    model = DualHeadModel(
        graph.x.size(-1),
        mcfg["hidden_channels"],
        graph.num_classes,
        mcfg["num_layers"],
        mcfg["dropout"],
        mcfg.get("qa_hidden", 256),
    ).to(device)

    sage_ckpt = _ckpt_dir(cfg) / "graphsage.pt"
    if sage_ckpt.exists():
        blob = load_checkpoint(sage_ckpt, map_location=device)
        model.classifier.load_state_dict(blob["model"])
        print(f"Loaded encoder/Head A from {sage_ckpt}")
    else:
        print("No graphsage.pt — training Head A first")
        train_classifier(model.classifier, graph, graph.x, cfg, device, "graphsage")

    for p in model.classifier.parameters():
        p.requires_grad = False
    model.qa_head.reset_parameters()
    model.qa_head.train()

    model.eval()
    with torch.no_grad():
        emb = model.classifier.encode(graph.x.to(device), graph.undirected_edge_index.to(device))
    emb = emb.detach()

    opt = Adam(model.qa_head.parameters(), lr=float(cfg["train"]["lr"]))
    rng = __import__("random").Random(int(cfg["qa"]["seed"]))
    max_c = int(cfg["qa"]["max_candidates"])
    batch_size = int(cfg["train"].get("qa_batch_size", 32))
    qa_epochs = int(cfg["train"]["qa_epochs"])

    def run_epoch(items: list, train: bool) -> float:
        total = 0.0
        n = 0
        if train:
            model.qa_head.train()
            rng.shuffle(items)
        else:
            model.qa_head.eval()
        for i in range(0, len(items), batch_size):
            batch = items[i : i + batch_size]
            losses = []
            for item in batch:
                cands = sample_candidates(graph, item, max_c, rng)
                if item["gold_node"] not in cands:
                    continue
                gold_pos = cands.index(item["gold_node"])
                seed_emb = emb[item["seed"]]
                cand_emb = emb[cands]
                q_repr = model.qa_head.question_repr(
                    seed_emb,
                    int(item["q_type_idx"]),
                    item["target_subject"],
                    device=device,
                )
                scores = model.qa_head.score(q_repr, cand_emb)
                losses.append(F.cross_entropy(scores.unsqueeze(0), torch.tensor([gold_pos], device=device)))
            if not losses:
                continue
            loss = torch.stack(losses).mean()
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += float(loss.item()) * len(losses)
            n += len(losses)
        return total / max(n, 1)

    history = []
    best = {"valid_hits1": -1.0, "state": None}
    for epoch in range(1, qa_epochs + 1):
        tr_loss = run_epoch(train_items, train=True)
        val_stats = evaluate_qa(model.qa_head, emb, graph, valid_items, max_c, cfg["qa"]["seed"] + 7) if valid_items else {}
        hits1 = val_stats.get("overall", {}).get("hits@1", 0.0)
        history.append({"epoch": epoch, "train_loss": tr_loss, "valid_hits@1": hits1})
        print(f"[qa] epoch {epoch:03d}  loss={tr_loss:.4f}  valid Hits@1={hits1:.4f}")
        if hits1 >= best["valid_hits1"]:
            best = {"valid_hits1": hits1, "state": {k: v.cpu().clone() for k, v in model.qa_head.state_dict().items()}}

    if best["state"] is not None:
        model.qa_head.load_state_dict(best["state"])

    ckpt = _ckpt_dir(cfg) / "qa.pt"
    torch.save(
        {
            "qa_head": model.qa_head.state_dict(),
            "classifier": model.classifier.state_dict(),
            "config": mcfg,
        },
        ckpt,
    )
    print(f"Saved {ckpt}")

    test_stats = evaluate_qa(model.qa_head, emb, graph, test_items, max_c, cfg["qa"]["seed"] + 11) if test_items else {}
    heuristic = evaluate_qa(None, emb, graph, test_items, max_c, cfg["qa"]["seed"] + 11, heuristic=True) if test_items else {}
    result = {
        "name": "qa",
        "checkpoint": str(ckpt),
        "valid_hits@1": best["valid_hits1"],
        "test": test_stats,
        "majority_heuristic": heuristic,
        "history": history,
    }
    save_json(result, resolve_path(cfg, "metrics") / "qa.json")
    return result


def run(cfg: dict, models: list[str], device: torch.device) -> None:
    set_seed(int(cfg["seed"]))
    graph = load_arxiv(cfg["data"]["root"], load_text=False)
    print(
        f"ogbn-arxiv: {graph.num_nodes} nodes, {graph.metadata['num_edges']} edges, "
        f"{graph.num_classes} classes, text={graph.has_text}, device={device}"
    )

    cls_results = []
    if "mlp" in models:
        model = _build_classifier(cfg, graph.x.size(-1), graph.num_classes, "mlp")
        cls_results.append(train_classifier(model, graph, graph.x, cfg, device, "mlp_text"))
    if "graphsage" in models:
        model = _build_classifier(cfg, graph.x.size(-1), graph.num_classes, "sage")
        cls_results.append(train_classifier(model, graph, graph.x, cfg, device, "graphsage"))
    if "shuffled" in models:
        x_shuf = shuffle_features(graph.x, int(cfg["seed"]))
        model = _build_classifier(cfg, graph.x.size(-1), graph.num_classes, "sage")
        cls_results.append(train_classifier(model, graph, x_shuf, cfg, device, "graphsage_shuffled"))
    if "qa" in models:
        train_qa(cfg, graph, device)

    write_ablation(cfg)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train GraphSAGE / MLP / QA heads")
    p.add_argument("--config", default=None)
    p.add_argument(
        "--model",
        default="all",
        help="graphsage | mlp | shuffled | qa | all | a comma-separated subset",
    )
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--qa-epochs", type=int, default=None)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.qa_epochs is not None:
        cfg["train"]["qa_epochs"] = args.qa_epochs
    if args.seed is not None:
        cfg["seed"] = args.seed

    if args.device == "auto":
        device = get_device(True)
    else:
        device = torch.device(args.device)

    if args.model == "all":
        models = ["mlp", "graphsage", "shuffled", "qa"]
    else:
        models = [m.strip() for m in args.model.split(",") if m.strip()]
    run(cfg, models, device)


if __name__ == "__main__":
    main()
