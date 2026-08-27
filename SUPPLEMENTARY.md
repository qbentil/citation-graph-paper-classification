# Supplementary material

CSCD 618 / DSCD 604. This archive is **not** counted toward the 5--7 page report limit.

## Contents

- `src/` — data loader, GraphSAGE encoder, Head A / Head B, baselines, training, evaluation
- `app.py` — Streamlit demo (paper explorer + stored 2-hop QA path)
- `configs/default.yaml` — 2-layer GraphSAGE, hidden 256, 200 classification epochs, 40 QA epochs
- `scripts/download_text.py` — optional MAG titles/abstracts for the UI
- `outputs/checkpoints/` — `graphsage.pt`, `mlp_text.pt`, `graphsage_shuffled.pt`, `qa.pt`
- `outputs/metrics/` — `ablation.json`, `qa.json`, per-model logs
- `outputs/qa/demo.json` — locked 2-hop demo (seed 741, gold 111390, path 741 → 119502 → 111390)

Do **not** ship `data/` or `.venv/`. ogbn-arxiv is downloaded by OGB on first run.

## Setup (Python 3.10--3.12)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch
pip install -r requirements.txt
```

## Reproduce numbers in the report

```bash
python -m src.train --model all
python -m src.evaluate
python scripts/make_figures.py
python scripts/write_macros.py
```

## Demo (proposal contract)

```bash
python scripts/download_text.py   # optional titles
streamlit run app.py
```

Open **Template QA**, leave ``Lock the proposal demo'' on. The UI shows paper 741, predicted MAG subject, the stored 2-hop question, ranked candidates, and the supporting citation path.

Training is **not** run inside Streamlit.
