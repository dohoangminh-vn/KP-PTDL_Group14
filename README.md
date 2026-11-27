# THGNN-AML: Temporal Heterogeneous Graph Neural Networks for Multi-Channel Money Laundering Detection

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![Polars](https://img.shields.io/badge/Polars-Causal_Feature_Mining-0077b6.svg)](https://pola.rs/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Stateful_Scoring-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Forensic_UI-ff4b4b.svg)](https://streamlit.io/)

An end-to-end **Data Mining + Deep Graph Learning + Real-Time ML Engineering** system for uncovering multi-channel money laundering rings (*ACH, Wire, Cheque, Credit Card, Cash, Bitcoin, Reinvestment*) on the **IBM Transactions for Anti-Money Laundering (`HI-Small`, ~5.08M edges)** benchmark.

---

## Why Standard AML GNNs Miss Multi-Channel Laundering

State-of-the-art academic baselines on IBM `HI-Small` (such as `IBM/Multi-GNN` and `FraudGT`) focus on directed multigraphs, yet leave **three practical blind spots**:

1. **Homogeneous Account Assumption:** They ignore `HI-Small_Accounts.csv` (`Entity ID` co-ownership linking shell-company accounts across multiple banks).
2. **Discrete Port Ordering:** Using sequential port indices drops continuous time-delta ($\Delta t$) burst velocity (*e.g., 2-minute mule pass-through vs. 10-day organic settlement*).
3. **Lack of Typology & Cross-Channel Forensics:** Overall F1 hides *which* laundering structures (*Cycle, Scatter-Gather, Stack...*) fail and how illicit capital jumps across payment channels.

### Key Contributions (`THGNN-AML`)

* **Entity-Account-Bank Heterogeneity:** Fuses co-owned sibling accounts via `Entity ID` neighborhoods and cross-bank/same-entity structural priors.
* **Channel-Gated Continuous-Time Message Passing:** Combines log-scaled **Time2Vec** ($\Delta t$) with bidirectional (`Out` + `Reverse-In`) **Channel-Conditioned Edge Gates** that suppress high-degree legitimate hub noise.
* **Leakage-Free Polars Causal Graph Mining:** Strictly past-only ($t' < t$) rolling `1h/6h/24h` velocity, mule pass-through ratios, and Shannon channel entropy — powering both a strong `GFP-Lite LightGBM` baseline and inductive priors for `THGNN-AML`.
* **Zero-Dependency Vectorized CSR Temporal Sampler:** Pure PyTorch 24-step binary-search causal neighbor sampling (`torch.amp` fp16 ready), running cleanly on Kaggle T4/P100 GPUs without `pyg-lib`/`torch-scatter` C++ wheel issues.
* **Full-Stack Stateful Serving:** Includes a thread-safe **FastAPI** ring-buffer dynamic graph scoring engine (`<15ms`), a 4-tab **Streamlit AML Forensic Investigator**, Docker Compose, automated LaTeX report tables, and `.pptx` deck generation.

---

## System Architecture

```mermaid
flowchart LR
    RAW["IBM HI-Small<br/>(Trans + Accounts + Patterns)"] --> PARSE["Polars Ingestion &<br/>Strict Temporal Split 60/20/20"]
    PARSE --> MINE["Causal Polars Mining<br/>(t' < t Rolling Windows & Entropy)"]
    MINE --> CSR["Vectorized CSR<br/>Temporal Hetero-Graph"]
    CSR --> BENCH["4-Tier Benchmark + 3 Ablations<br/>(LightGBM / Homo-GAT / THGNN-AML)"]
    BENCH --> FORENSICS["8-Typology Recall &<br/>Cross-Channel Forensics"]
    BENCH --> API["FastAPI Stateful<br/>Dynamic Graph Buffer"]
    API --> UI["Streamlit Forensic<br/>Investigator UI"]
```

---

## Quickstart

### 1. Local Development & Instant Smoke Test (Synthetic `HI-Small`, 15k tx)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Run 4-tier benchmark + 3 ablations + generate 300 DPI charts & forensics
python -m src.training.run_experiments --mode synthetic

# Generate Vietnamese academic slide deck (.pptx) & LaTeX tables
python scripts/sync_kaggle_results.py

# Run full zero-leakage, E2E pipeline, and FastAPI stateful tests
pytest -v tests/
```

### 2. Launch Full-Stack Serving (FastAPI + Streamlit)

```bash
# Option A: Docker Compose
docker compose up --build

# Option B: Local Processes
uvicorn api.main:app --host 0.0.0.0 --port 8000
streamlit run app/streamlit_app.py
```

- FastAPI Swagger Docs: `http://localhost:8000/docs`
- Streamlit Forensic UI: `http://localhost:8501`

### 3. Reproduce Full 5.08M `IBM HI-Small` Experiments on Kaggle GPU

1. Package source code: `python scripts/build_kaggle_bundle.py` (creates `kaggle_src_bundle.zip`).
2. Upload `kaggle/THGNN_AML_Kaggle_Runner.ipynb` to Kaggle, enable **GPU (T4/P100)**, attach the **IBM Transactions for AML** dataset and `kaggle_src_bundle.zip`.
3. Run all cells — checkpointing saves progress after every tier and exports `results_bundle.zip` (~15 MB).
4. Sync Kaggle results back to your local dashboard, LaTeX report, and slides:

```bash
python scripts/sync_kaggle_results.py --bundle path/to/results_bundle.zip
```

---

## Project Structure

```text
├── api/                  # FastAPI stateful dynamic graph ring-buffer & scoring endpoints
├── app/                  # Streamlit 4-tab AML Forensic Investigator dashboard
├── configs/              # Centralized YAML hyperparameters (synthetic vs. kaggle_full)
├── docs/                 # CV portfolio guide & technical interview Q&A
├── kaggle/               # Validated Kaggle GPU runner notebook for Full 5.08M HI-Small
├── reports/              # Overleaf-ready Vietnamese LaTeX report, Markdown, & PPTX deck
├── scripts/              # Kaggle bundler, result sync -> LaTeX/PPTX automation
├── src/
│   ├── data/             # Synthetic generator, IBM parser, causal Polars miner, CSR sampler
│   ├── models/           # LightGBM baselines, HomoEdgeGAT, THGNN-AML
│   └── training/         # Focal loss, AMP trainer, 8-typology forensics & 300 DPI plots
└── tests/                # Zero-leakage proofs, E2E pipeline & stateful API tests
```
