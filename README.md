# Citation-Graph Paper Classification and Template Multi-hop QA

CSCD 618 / DSCD 604 group project. One GraphSAGE encoder on **ogbn-arxiv** drives:

- **Head A** — MAG subject classification (40 classes)
- **Head B** — template 1-hop / 2-hop / majority-neighbourhood answer selection

A Streamlit app is the class demo: paper id, predicted subject, a stored 2-hop question, and the supporting citation path.

Use **Python 3.10–3.12**. PyTorch Geometric wheels are unreliable on 3.13+.

## Setup

```bash
cd "group-project"
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch
pip install -r requirements.txt
```

First data load downloads ogbn-arxiv (~200 MB) into `data/`. Optional titles/abstracts for the UI:

```bash
python scripts/download_text.py
```

## Train

Default: 2-layer GraphSAGE, hidden 256, 200 epochs, CPU or CUDA.

```bash
# text-only MLP, GraphSAGE (text+graph), shuffled-feature GraphSAGE, then QA head
python -m src.train --model all

# faster smoke check
python -m src.train --model graphsage --epochs 5

# individual runs
python -m src.train --model mlp
python -m src.train --model shuffled
python -m src.train --model qa --qa-epochs 10
```

QA training questions are generated only from the **official train split**. Checkpoints land in `outputs/checkpoints/`.

## Evaluate

```bash
python -m src.evaluate
```

Writes `outputs/metrics/ablation.json` (text vs graph vs both) plus Hits@1 / Hits@3 by hop.

## Demo

```bash
streamlit run app.py
```

Inference only — train first so predictions and the QA ranker are available. Without checkpoints the UI still browses papers and gold labels.

### Streamlit Community Cloud

Community Cloud ignores `runtime.txt`. It currently defaults to **Python 3.14**, which has no wheels for `torch>=2.1,<2.6` (or reliable PyG wheels).

1. Delete the existing app (Python cannot be changed in place).
2. Redeploy the same repo / branch / `app.py`.
3. Open **Advanced settings** and set **Python version to 3.12** (3.11 also works).
4. Deploy. A reboot alone will keep 3.14 and fail again on `torch`.

## Layout

```
configs/default.yaml
src/data.py            # ogbn-arxiv + mappings
src/model.py           # GraphSAGE encoder, Head A, Head B
src/baselines.py       # text MLP, shuffled features, majority heuristic
src/qa_templates.py    # 1-hop / 2-hop / majority items
src/train.py
src/evaluate.py
app.py                 # Streamlit demo
```

## What we are not doing

No LLM fine-tuning, no GraftNet / NSM / SPARQL SciQA, and no extra labeled data beyond ogbn-arxiv.
