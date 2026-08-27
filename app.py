"""Streamlit demo: subject prediction, template QA, and citation paths."""

from __future__ import annotations

import random

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch

from src.baselines import TextMLP, majority_heuristic_rank
from src.data import ArxivGraph, induced_subgraph, k_hop_nodes, load_arxiv
from src.evaluate import rank_with_qa_head
from src.model import DualHeadModel, GraphSAGEClassifier
from src.qa_templates import (
    generate_questions,
    pick_demo_question,
    read_jsonl,
    render_question,
    sample_candidates,
)
from src.utils import load_checkpoint, load_config, load_json, resolve_path

st.set_page_config(
    page_title="Citation-Graph QA",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = ("Overview", "Paper explorer", "Template QA", "Metrics")


def _label(graph: ArxivGraph, idx: int) -> str:
    if 0 <= idx < len(graph.label_names):
        return graph.label_names[idx]
    return f"class_{idx}"


def _title(graph: ArxivGraph, node: int, limit: int = 90) -> str:
    t = graph.titles[node] if 0 <= node < len(graph.titles) else f"Paper {node}"
    return t if len(t) <= limit else t[: limit - 1] + "…"


@st.cache_resource
def get_config():
    return load_config()


@st.cache_resource
def get_graph(_cfg: dict) -> ArxivGraph:
    return load_arxiv(_cfg["data"]["root"], load_text=True)


@st.cache_resource
def get_models(_cfg: dict, _num_features: int, _num_classes: int):
    device = torch.device("cpu")
    ckpt_dir = resolve_path(_cfg, "checkpoints")
    m = _cfg["model"]
    sage = GraphSAGEClassifier(
        _num_features, m["hidden_channels"], _num_classes, m["num_layers"], m["dropout"]
    )
    loaded = {"graphsage": False, "mlp": False, "qa": False, "emb": None, "dual": None}

    sage_path = ckpt_dir / "graphsage.pt"
    if sage_path.exists():
        blob = load_checkpoint(sage_path, map_location=device)
        sage.load_state_dict(blob["model"])
        sage.eval()
        loaded["graphsage"] = True

    mlp = TextMLP(_num_features, m["hidden_channels"], _num_classes, m["num_layers"], m["dropout"])
    mlp_path = ckpt_dir / "mlp_text.pt"
    if mlp_path.exists():
        blob = load_checkpoint(mlp_path, map_location=device)
        mlp.load_state_dict(blob["model"])
        mlp.eval()
        loaded["mlp"] = True

    dual = DualHeadModel(
        _num_features,
        m["hidden_channels"],
        _num_classes,
        m["num_layers"],
        m["dropout"],
        m.get("qa_hidden", 256),
    )
    qa_path = ckpt_dir / "qa.pt"
    if qa_path.exists():
        blob = load_checkpoint(qa_path, map_location=device)
        dual.classifier.load_state_dict(blob["classifier"])
        dual.qa_head.load_state_dict(blob["qa_head"])
        dual.eval()
        loaded["qa"] = True
        loaded["dual"] = dual
        loaded["graphsage"] = True
        sage = dual.classifier

    return sage, mlp, loaded


@st.cache_resource
def get_embeddings(_cfg: dict, _x: torch.Tensor, _edge: torch.Tensor, _num_classes: int):
    sage, _, loaded = get_models(_cfg, int(_x.size(-1)), _num_classes)
    if not loaded["graphsage"]:
        return None
    with torch.no_grad():
        return sage.encode(_x, _edge).cpu()


@st.cache_data
def get_predictions(_cfg: dict, _x: torch.Tensor, _edge: torch.Tensor, _num_classes: int):
    sage, mlp, loaded = get_models(_cfg, int(_x.size(-1)), _num_classes)
    out = {"sage": None, "mlp": None, "sage_prob": None}
    with torch.no_grad():
        if loaded["graphsage"]:
            logp = sage(_x, _edge)
            out["sage"] = logp.argmax(dim=-1).cpu()
            out["sage_prob"] = logp.exp().cpu()
        if loaded["mlp"]:
            out["mlp"] = mlp(_x).argmax(dim=-1).cpu()
    return out


def _metrics_blob(cfg: dict, name: str) -> dict | None:
    path = resolve_path(cfg, "metrics") / name
    return load_json(path) if path.exists() else None


def neighborhood_figure(
    graph: ArxivGraph,
    seed: int,
    preds: torch.Tensor | None,
    path_nodes: list[int] | None = None,
    k: int = 1,
    max_nodes: int = 36,
) -> go.Figure:
    dist = k_hop_nodes(seed, graph.cites, graph.cited_by, k=k, undirected=True, exclude_seed=False)
    nodes = [seed] + sorted((n for n in dist if n != seed), key=lambda n: (dist[n], n))
    nodes = nodes[:max_nodes]
    edges = induced_subgraph(nodes, graph.cites)
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    pos = nx.spring_layout(G, seed=42, k=1.2 / max(len(nodes), 1) ** 0.5)

    path_set = set(path_nodes or [])
    path_edges = set()
    if path_nodes and len(path_nodes) >= 2:
        path_edges = {(path_nodes[i], path_nodes[i + 1]) for i in range(len(path_nodes) - 1)}

    y = graph.y_flat()
    edge_x, edge_y, path_x, path_y = [], [], [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        if (u, v) in path_edges:
            path_x += [x0, x1, None]
            path_y += [y0, y1, None]
        else:
            edge_x += [x0, x1, None]
            edge_y += [y0, y1, None]

    traces = [
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=0.7, color="#94a3b8"),
            hoverinfo="none",
            name="citation",
        )
    ]
    if path_x:
        traces.append(
            go.Scatter(
                x=path_x,
                y=path_y,
                mode="lines",
                line=dict(width=3.5, color="#ea580c"),
                hoverinfo="none",
                name="supporting path",
            )
        )

    xs, ys, colors, texts, sizes = [], [], [], [], []
    for n in nodes:
        xs.append(pos[n][0])
        ys.append(pos[n][1])
        pred = int(preds[n]) if preds is not None else int(y[n])
        colors.append(pred)
        gold = int(y[n])
        role = []
        if n == seed:
            role.append("SEED")
        if n in path_set:
            role.append("PATH")
        texts.append(
            f"#{n}  {_title(graph, n, 70)}<br>"
            f"gold: {_label(graph, gold)}"
            + (f"<br>pred: {_label(graph, pred)}" if preds is not None else "")
            + (f"<br>{' · '.join(role)}" if role else "")
        )
        sizes.append(22 if n == seed else 16 if n in path_set else 11)

    traces.append(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers",
            marker=dict(
                size=sizes,
                color=colors,
                colorscale="Turbo",
                cmin=0,
                cmax=max(graph.num_classes - 1, 1),
                line=dict(width=1.2, color="#0f172a"),
            ),
            text=texts,
            hoverinfo="text",
            name="papers",
        )
    )
    fig = go.Figure(traces)
    fig.update_layout(
        height=520,
        margin=dict(l=10, r=10, t=30, b=10),
        showlegend=True,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="rgba(0,0,0,0)",
        title=f"{k}-hop citation neighbourhood of paper {seed} ({len(nodes)} nodes shown)",
    )
    return fig


def page_overview(cfg: dict, graph: ArxivGraph) -> None:
    st.title("Citation-graph classification and template multi-hop QA")
    st.caption("CSCD 618 / DSCD 604 · ogbn-arxiv · GraphSAGE + Streamlit demo")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Papers", f"{graph.num_nodes:,}")
    c2.metric("Citations", f"{graph.metadata['num_edges']:,}")
    c3.metric("MAG subjects", graph.num_classes)
    c4.metric("Node features", graph.metadata["num_features"])

    st.markdown(
        """
Scientific papers form a **citation graph**, but a text-only classifier treats each paper
as isolated. This project tests whether a **two-layer GraphSAGE** encoder on official
ogbn-arxiv word2vec features plus citations improves:

1. MAG subject classification (Head A)
2. Template 1-hop / 2-hop / majority-neighbourhood answer selection (Head B)
        """
    )

    splits = graph.metadata["split_sizes"]
    st.write(
        f"Official OGB time split — train **{splits['train']:,}**, "
        f"valid **{splits['valid']:,}**, test **{splits['test']:,}**."
    )

    ablation = _metrics_blob(cfg, "ablation.json")
    ref = _metrics_blob(cfg, "ogb_reference.json")
    chart_rows = []
    if ablation and ablation.get("classification"):
        labels = {"text": "Text only (MLP)", "graph": "Graph only (shuffled features)", "both": "Text + graph (GraphSAGE)"}
        for key, row in ablation["classification"].items():
            chart_rows.append((labels.get(key, key), row.get("acc", 0.0) * 100, "This run (2-layer)"))
    if ref:
        cls = ref.get("classification", {})
        if "mlp_text" in cls:
            chart_rows.append(("Text only (MLP)", cls["mlp_text"]["test_acc"] * 100, "OGB paper (reference)"))
        if "graphsage" in cls:
            chart_rows.append(("Text + graph (GraphSAGE)", cls["graphsage"]["test_acc"] * 100, "OGB paper (reference)"))

    if chart_rows:
        df = pd.DataFrame(chart_rows, columns=["Setting", "Test accuracy (%)", "Source"])
        st.subheader("Ablation: text vs graph vs both")
        fig = px.bar(
            df,
            x="Setting",
            y="Test accuracy (%)",
            color="Source",
            barmode="group",
            range_y=[0, 80],
        )
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)
        if not (ablation and ablation.get("classification")):
            st.info("Local bars appear after `python -m src.train --model all`. Grey/reference numbers are from Hu et al. 2020 (3-layer models).")
    else:
        st.info("Train models to populate the ablation chart: `python -m src.train --model all`")

    st.markdown(
        "**Demo contract from the proposal:** a paper id with predicted subject, "
        "one stored 2-hop question, and the supporting citation path — see **Template QA**."
    )


def page_explorer(cfg: dict, graph: ArxivGraph) -> None:
    st.title("Paper explorer")
    preds = get_predictions(cfg, graph.x, graph.undirected_edge_index, graph.num_classes)
    sage_pred = preds["sage"]
    sage_prob = preds["sage_prob"]

    left, right = st.columns([1, 2])
    with left:
        query = st.text_input("Search title or paste a node id", placeholder="e.g. 12345 or graph neural")
        node = None
        if query.strip().isdigit():
            nid = int(query.strip())
            if 0 <= nid < graph.num_nodes:
                node = nid
            else:
                st.warning(f"Node id must be in [0, {graph.num_nodes - 1}]")
        elif query.strip() and graph.has_text:
            q = query.strip().lower()
            hits = [i for i, t in enumerate(graph.titles) if q in t.lower()][:40]
            if hits:
                choice = st.selectbox(
                    "Matches",
                    hits,
                    format_func=lambda i: f"[{i}] {_title(graph, i)}",
                )
                node = int(choice)
            else:
                st.warning("No title matches. Download titles with `python scripts/download_text.py`.")
        elif query.strip() and not graph.has_text:
            st.warning("Titles are not loaded. Run `python scripts/download_text.py` or enter a numeric node id.")

        if node is None:
            node = 0
            st.caption("Showing paper 0 until you search.")

        hop = st.slider("Neighbourhood hops", 1, 2, 1)
        gold = int(graph.y_flat()[node])
        st.markdown(f"### [{node}] {_title(graph, node, 140)}")
        st.write(f"**Gold MAG subject:** `{_label(graph, gold)}`")
        if sage_pred is not None:
            pred = int(sage_pred[node])
            conf = float(sage_prob[node, pred]) if sage_prob is not None else None
            ok = pred == gold
            st.write(f"**GraphSAGE prediction:** `{_label(graph, pred)}`" + (f" ({conf:.1%})" if conf else ""))
            st.success("Correct on this paper") if ok else st.error("Disagrees with the gold MAG label")
        else:
            st.info("Train Head A to see a prediction: `python -m src.train --model graphsage`")

        st.write(f"Cites **{len(graph.cites[node])}** papers · cited by **{len(graph.cited_by[node])}**")
        if graph.has_text and graph.abstracts[node]:
            with st.expander("Abstract"):
                st.write(graph.abstracts[node])

    with right:
        st.plotly_chart(
            neighborhood_figure(graph, node, sage_pred, k=hop),
            use_container_width=True,
        )


@st.cache_resource
def _load_qa_items(_cfg: dict, _graph: ArxivGraph) -> list[dict]:
    qa_dir = resolve_path(_cfg, "qa")
    items: list[dict] = []
    for name in ("test.jsonl", "valid.jsonl", "train.jsonl"):
        path = qa_dir / name
        if path.exists():
            items.extend(read_jsonl(path))
            break
    if not items:
        items = generate_questions(_graph, "test", max_items=60, seed=int(_cfg["qa"]["seed"]) + 2)
    for item in items:
        item.setdefault("question", render_question(_graph, item))
    return items


def page_qa(cfg: dict, graph: ArxivGraph) -> None:
    st.title("Template multi-hop QA")
    items = _load_qa_items(cfg, graph)
    demo_path = resolve_path(cfg, "qa") / "demo.json"
    demo = load_json(demo_path) if demo_path.exists() else pick_demo_question(items)

    labels = []
    default_idx = 0
    for i, item in enumerate(items):
        labels.append(f"{item['q_type']} · seed {item['seed']} · gold {item['gold_node']}")
        if demo and item.get("qid") == demo.get("qid"):
            default_idx = i

    use_demo = st.toggle("Lock the proposal demo (one stored 2-hop question)", value=True)
    if use_demo and demo:
        item = next((q for q in items if q.get("qid") == demo.get("qid")), demo)
        if "question" not in item:
            item["question"] = render_question(graph, item)
    else:
        idx = st.selectbox("Stored question", range(len(items)), index=default_idx, format_func=lambda i: labels[i])
        item = items[idx]

    sage, _, loaded = get_models(cfg, graph.x.size(-1), graph.num_classes)
    emb = get_embeddings(cfg, graph.x, graph.undirected_edge_index, graph.num_classes)
    preds = get_predictions(cfg, graph.x, graph.undirected_edge_index, graph.num_classes)
    rng = random.Random(int(cfg["qa"]["seed"]) + 11)
    cands = sample_candidates(graph, item, int(cfg["qa"]["max_candidates"]), rng)

    if loaded["qa"] and emb is not None:
        dual = loaded["dual"]
        ranked = rank_with_qa_head(dual.qa_head, emb, item, cands, torch.device("cpu"))
        ranker = "learned Head B"
    else:
        ranked = majority_heuristic_rank(
            graph, item["seed"], cands, item["q_type"], item.get("target_subject")
        )
        ranker = "majority-subject heuristic (train Head B for the learned ranker)"

    gold = int(item["gold_node"])
    hit1 = gold == ranked[0] if ranked else False
    hit3 = gold in ranked[:3]

    st.markdown(f"**Question.** {item.get('question', render_question(graph, item))}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Type", item["q_type"])
    m2.metric("Hop", item["hop"])
    m3.metric("Hits@1", "yes" if hit1 else "no")
    m4.metric("Hits@3", "yes" if hit3 else "no")
    st.caption(f"Ranker: {ranker}")

    path = [int(p) for p in item.get("path", [item["seed"], gold])]
    st.subheader("Supporting citation path")
    st.write(" → ".join(f"**[{n}]** {_title(graph, n, 60)}" for n in path))

    pred_t = preds["sage"]
    st.plotly_chart(
        neighborhood_figure(graph, int(item["seed"]), pred_t, path_nodes=path, k=2, max_nodes=40),
        use_container_width=True,
    )

    seed_gold = int(graph.y_flat()[item["seed"]])
    seed_pred = int(pred_t[item["seed"]]) if pred_t is not None else None
    cols = st.columns(2)
    with cols[0]:
        st.markdown("**Seed paper**")
        st.write(f"[{item['seed']}] {_title(graph, item['seed'])}")
        st.write(f"Gold subject: `{_label(graph, seed_gold)}`")
        if seed_pred is not None:
            st.write(f"Predicted subject: `{_label(graph, seed_pred)}`")
    with cols[1]:
        st.markdown("**Gold answer**")
        st.write(f"[{gold}] {_title(graph, gold)}")
        st.write(f"Subject: `{_label(graph, int(graph.y_flat()[gold]))}`")

    st.subheader("Ranked candidates")
    rows = []
    for rank, n in enumerate(ranked[:12], start=1):
        rows.append(
            {
                "rank": rank,
                "node": n,
                "title": _title(graph, n, 80),
                "gold_subject": _label(graph, int(graph.y_flat()[n])),
                "is_gold": n == gold,
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)


def page_metrics(cfg: dict, graph: ArxivGraph) -> None:
    st.title("Evaluation")
    st.markdown(
        "Classification uses the official OGB evaluator (accuracy) plus macro-F1. "
        "QA is Hits@1 and Hits@3, broken out by template type."
    )

    ablation = _metrics_blob(cfg, "ablation.json")
    qa = _metrics_blob(cfg, "qa.json")
    ref = _metrics_blob(cfg, "ogb_reference.json")

    st.subheader("Classification")
    rows = []
    mapping = [
        ("mlp_text", "Text only (MLP)"),
        ("graphsage_shuffled", "Graph only (shuffled features)"),
        ("graphsage", "Text + graph (GraphSAGE)"),
    ]
    for key, name in mapping:
        blob = _metrics_blob(cfg, f"{key}.json")
        if not blob:
            continue
        test = blob.get("metrics", {}).get("test") or blob.get("test") or {}
        if "acc" in test:
            rows.append(
                {
                    "model": name,
                    "test_acc": round(test["acc"], 4),
                    "test_macro_f1": round(test.get("macro_f1", 0.0), 4),
                }
            )
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.info("No local classification metrics yet. Run `python -m src.train --model mlp,graphsage,shuffled`.")

    if ref:
        st.caption(
            "OGB paper reference (3-layer, 10 runs): "
            f"MLP {ref['classification']['mlp_text']['test_acc']:.3f} · "
            f"GraphSAGE {ref['classification']['graphsage']['test_acc']:.3f}"
        )

    st.subheader("Template QA")
    if qa:
        learned = qa.get("test") or qa.get("learned") or {}
        heur = qa.get("majority_heuristic") or {}
        table = []
        keys = ["overall", "1hop", "2hop", "majority"]
        for src, blob in (("Head B", learned), ("Majority heuristic", heur)):
            for k in keys:
                if k in blob:
                    table.append(
                        {
                            "system": src,
                            "split": k,
                            "hits@1": round(blob[k]["hits@1"], 4),
                            "hits@3": round(blob[k]["hits@3"], 4),
                            "n": blob[k].get("n", 0),
                        }
                    )
        if table:
            st.dataframe(table, use_container_width=True, hide_index=True)
        else:
            st.write(qa)
    else:
        st.info("No QA metrics yet. Run `python -m src.train --model qa`.")

    if ablation:
        with st.expander("Raw ablation.json"):
            st.json(ablation)


def main() -> None:
    cfg = get_config()
    try:
        graph = get_graph(cfg)
    except Exception as exc:  # noqa: BLE001
        st.error(
            "Could not load ogbn-arxiv. Install requirements and run once from this folder "
            "so OGB can download the dataset."
        )
        st.exception(exc)
        return

    page = st.sidebar.radio("Pages", PAGES, index=0)
    st.sidebar.markdown("---")
    st.sidebar.write(f"Nodes `{graph.num_nodes:,}`")
    st.sidebar.write(f"Titles loaded: **{'yes' if graph.has_text else 'no'}**")
    ckpt_dir = resolve_path(cfg, "checkpoints")
    st.sidebar.write("Checkpoints")
    for name in ("graphsage.pt", "mlp_text.pt", "graphsage_shuffled.pt", "qa.pt"):
        mark = "ready" if (ckpt_dir / name).exists() else "missing"
        st.sidebar.caption(f"{name}: {mark}")

    if page == "Overview":
        page_overview(cfg, graph)
    elif page == "Paper explorer":
        page_explorer(cfg, graph)
    elif page == "Template QA":
        page_qa(cfg, graph)
    else:
        page_metrics(cfg, graph)


if __name__ == "__main__":
    main()
