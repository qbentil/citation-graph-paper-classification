# Supplementary material

CSCD 618 / DSCD 604. This archive is not counted toward the 5--7 page report limit.

## Contents

- `src/` — data loader, GraphSAGE encoder, Head A / Head B, baselines, training, evaluation
- `app.py` — Streamlit demo (paper explorer and stored 2-hop QA path)
- `configs/default.yaml` — 2-layer GraphSAGE, hidden 256, 200 classification epochs, 40 QA epochs
- `outputs/checkpoints/` — `graphsage.pt`, `mlp_text.pt`, `graphsage_shuffled.pt`, `qa.pt`
- `outputs/metrics/` — `ablation.json`, `qa.json`, per-model logs
- `outputs/qa/demo.json` — stored 2-hop demo (seed 741, gold 111390, path 741 → 119502 → 111390)

ogbn-arxiv is downloaded by OGB on first run. Do not include `data/` or `.venv/`.

## Setup (Python 3.10--3.12)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch
pip install -r requirements.txt
```

## Reproduce the report numbers

```bash
python -m src.train --model all
python -m src.evaluate
```

## Demo

```bash
python -m src.download_text   # optional titles for the UI
streamlit run app.py
```

Open Template QA and keep the stored 2-hop question locked. The UI shows paper 741, the predicted MAG subject, ranked candidates, and the citation path.

Training is not run inside Streamlit.
