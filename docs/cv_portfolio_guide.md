# CV Portfolio & Technical Interview Guide (`THGNN-AML`)

## 1. Resume Bullet Points (Ready for CV)

### Option A — ML / AI Engineer Focus (Systems + Graph Deep Learning)
* **Temporal Heterogeneous GNN for Multi-Channel AML Detection** *(PyTorch, Polars, FastAPI, Docker)*
  * Engineered a **Channel-Gated Continuous-Time Heterogeneous GNN (`THGNN-AML`)** over the 5.08M-edge IBM AML transaction graph, uniting `Entity ID` co-ownership links, log-scaled **Time2Vec** ($\Delta t$) encodings, and bidirectional channel-conditioned edge gates.
  * Built a zero-C++-dependency **Vectorized CSR Temporal Neighbor Sampler** (`torch.searchsorted` / binary search) with `AMP fp16` training and strict causal ($t' < t$) Polars rolling-window feature mining, eliminating future/scaling data leakage (verified via automated mutation tests).
  * Deployed a **stateful FastAPI ring-buffer scoring service** (`<15ms` per transaction) and **Streamlit Forensic Investigator** with live multi-hop laundering attack simulation and 8-typology recall diagnostics.

### Option B — Data Scientist / Data Mining Focus
* **Multi-Channel Money Laundering Network Mining & Detection** *(Polars, LightGBM, PyTorch, NetworkX)*
  * Designed a 4-tier progressive evaluation framework (`Raw LightGBM` → `Causal Graph-Feature LightGBM` → `Directed Homo-GAT` → `THGNN-AML`) with temporal 60/20/20 splitting and PR-AUC / Minority-F1 optimization.
  * Extracted causal mule pass-through ratios, burst velocity (`1h/6h/24h`), and multi-channel Shannon entropy features in Polars, plus cross-channel transition matrices ($P(\text{Channel}_{t+1} \mid \text{Channel}_t)$) and recall breakdowns across all 8 IBM AML typologies.

---

## 2. Top 6 Technical Interview Questions & Strong Answers

1. **Q: Why did you write a custom pure-PyTorch Vectorized CSR Temporal Sampler instead of using `pyg-lib` or `LinkNeighborLoader`?**
   * *Answer:* `pyg-lib` and `torch-scatter` require matching CUDA C++ wheels that frequently break across Kaggle/Docker environments. More importantly, standard static neighbor loaders do not enforce strict causal cutoffs at the edge timestamp $t$. Our 24-step vectorized CSR binary search runs natively on both CPU and CUDA tensors in pure PyTorch, guaranteeing strictly $t_{\text{hop2}} < t_{\text{hop1}} < t_{\text{query}}$ with zero Python node loops.

2. **Q: How did you guarantee zero temporal leakage in your Polars feature mining?**
   * *Answer:* Two mechanisms: (1) Aggregating transactions per `(node, ts_sec)` bucket before applying `closed="left"` rolling windows and `join_asof(..., allow_exact_matches=False)` so same-minute ties never leak into each other; (2) Fitting `StandardScaler` strictly on `split == 0` (Train). We proved this with an automated mutation test in `tests/test_zero_leakage.py` that perturbs future rows and asserts bit-for-bit identical past features.

3. **Q: What concrete gap in `IBM/Multi-GNN` (AAAI 2024) and `FraudGT` (ICAIF 2024) does your work address?**
   * *Answer:* Both treat `HI-Small_Trans.csv` as a homogeneous account graph, discarding `HI-Small_Accounts.csv` (`Entity ID` shared ownership across banks) and replacing continuous $\Delta t$ burst intervals with discrete port ranks. `THGNN-AML` brings in Entity sibling aggregation, continuous log-Time2Vec, and channel-gated filtering, plus breaks down Recall across all 8 laundering typologies rather than reporting a single aggregate F1.

4. **Q: Why use a Hybrid `Polars Graph Features + GNN` architecture instead of pure end-to-end GNN?**
   * *Answer:* As shown by IBM's *Graph Feature Preprocessor* (ICAIF 2024), explicit rolling volume ratios (`passthrough_ratio_24h`, velocity) are extremely strong tabular signals that GNNs with small neighbor samples ($K=16$) can miss when hub degrees exceed thousands. Feeding those causal priors directly into `THGNN-AML` gives the best of both worlds and cuts training epochs in half.

5. **Q: How does your FastAPI service handle real-time scoring for brand-new accounts unseen during training?**
   * *Answer:* `THGNNAML` is **100% inductive** — it has no global `nn.Embedding(num_accounts, d)` lookup table. Instead, node representations are synthesized on the fly from causal 2-hop edge attributes, channels, continuous time deltas, and entity siblings inside `DynamicGraphStateStore`'s rolling ring buffers.

6. **Q: How did you handle extreme class imbalance (~0.1% illicit in `HI-Small`) during training and evaluation?**
   * *Answer:* We avoided Accuracy completely, trained with `BinaryFocalLoss` ($\alpha=0.75, \gamma=2.0$), saved checkpoints by Validation `PR-AUC`, tuned the decision threshold on Validation for `Minority-Class F1`, and reported `PR-AUC`, `Minority F1`, and `Recall@1%` (operational alert budget).

