#!/usr/bin/env python3
"""Export print-ready architecture / ablation / QA figures for the CVPR report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / "outputs" / "metrics"
FIGS = ROOT / "report" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)


def _load(name: str) -> dict:
    path = METRICS / name
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.55))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    boxes = [
        (0.15, 1.35, 2.35, 1.55, "ogbn-arxiv\n128-d text\n+ citations"),
        (3.05, 1.35, 2.55, 1.55, "2-layer\nGraphSAGE\nencoder"),
        (6.25, 2.45, 2.45, 1.35, "Head A\nMLP / 40 MAG\nsubjects"),
        (6.25, 0.35, 2.45, 1.35, "Head B\ncandidate\nscorer"),
        (9.35, 2.45, 2.55, 1.35, "Acc. +\nmacro-F1"),
        (9.35, 0.35, 2.55, 1.35, "Hits@1 / @3\nby hop"),
    ]
    for x, y, w, h, text in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.04,rounding_size=0.12",
                linewidth=1.1,
                edgecolor="#1f2937",
                facecolor="#f3f4f6",
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)

    arrows = [
        ((2.55, 2.12), (3.05, 2.12)),
        ((5.60, 2.12), (6.25, 3.12)),
        ((5.60, 2.12), (6.25, 1.02)),
        ((8.70, 3.12), (9.35, 3.12)),
        ((8.70, 1.02), (9.35, 1.02)),
    ]
    for (x0, y0), (x1, y1) in arrows:
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>",
                mutation_scale=10,
                linewidth=1.15,
                color="#111827",
            )
        )
    fig.tight_layout(pad=0.15)
    fig.savefig(FIGS / "architecture.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "architecture.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def ablation() -> None:
    blob = _load("ablation.json")
    cls = blob.get("classification", {})
    order = [
        ("text", "Text only\n(MLP)"),
        ("graph", "Graph only\n(shuffled feat.)"),
        ("both", "Text + graph\n(GraphSAGE)"),
    ]
    labels, acc, f1 = [], [], []
    for key, lab in order:
        row = cls.get(key, {})
        labels.append(lab)
        acc.append(100.0 * float(row.get("acc", 0.0)))
        f1.append(100.0 * float(row.get("macro_f1", 0.0)))

    x = range(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(5.4, 2.7))
    b1 = ax.bar([i - width / 2 for i in x], acc, width, label="Test acc.", color="#1d4ed8")
    b2 = ax.bar([i + width / 2 for i in x], f1, width, label="Macro-F1", color="#f59e0b")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Percent", fontsize=9)
    ax.set_ylim(0, max(acc + [60]) * 1.18)
    ax.legend(fontsize=8, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                h + 0.8,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    fig.tight_layout()
    fig.savefig(FIGS / "ablation.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "ablation.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def qa_hits() -> None:
    blob = _load("qa.json")
    learned = blob.get("test") or blob.get("learned") or {}
    heur = blob.get("majority_heuristic") or {}
    keys = ["1hop", "2hop", "majority", "overall"]
    labs = ["1-hop", "2-hop", "Majority", "Overall"]

    def series(src, metric):
        return [100.0 * float(src.get(k, {}).get(metric, 0.0)) for k in keys]

    l1, l3 = series(learned, "hits@1"), series(learned, "hits@3")
    h1, h3 = series(heur, "hits@1"), series(heur, "hits@3")

    x = list(range(len(labs)))
    w = 0.2
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    ax.bar([i - 1.5 * w for i in x], l1, w, label="Head B Hits@1", color="#1d4ed8")
    ax.bar([i - 0.5 * w for i in x], l3, w, label="Head B Hits@3", color="#93c5fd")
    ax.bar([i + 0.5 * w for i in x], h1, w, label="Heuristic Hits@1", color="#b45309")
    ax.bar([i + 1.5 * w for i in x], h3, w, label="Heuristic Hits@3", color="#fbbf24")
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylabel("Percent", fontsize=9)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=7, ncol=2, frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "qa_hits.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "qa_hits.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    architecture()
    missing = []
    if (METRICS / "ablation.json").exists():
        ablation()
    else:
        missing.append("ablation.json")
    if (METRICS / "qa.json").exists():
        qa_hits()
    else:
        missing.append("qa.json")
    print(f"Wrote figures to {FIGS}")
    if missing:
        print("Skipped (missing metrics):", ", ".join(missing), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
