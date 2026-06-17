# Abilene ML Congestion Rerouting — Run Guide

Machine-learning traffic-engineering study on the Abilene topology. An XGBoost
classifier predicts oncoming congestion from utilisation history and **installs
a multipath forwarding policy ahead of time** (computed from predicted demand)
that minimises the maximum link utilisation. The result is compared against
plain IGP shortest-path routing and the clairvoyant optimum.

> **Headline result (200-step held-out window):** the *proactive* controller —
> which decides each step's routing **before the traffic arrives** — cuts average
> max link utilisation **27 %** (0.977 → 0.710), drops overloaded timesteps
> (>100 %) from **109 to 1**, and reduces links above 90 % by **98 %**. It
> captures **88 % of the achievable IGP→optimal improvement** using only
> predicted (not future) demand, and a guard guarantees it never does worse than
> IGP. Evaluated only on timesteps the model never trained on. See
> [Results](#results).

## Shared configuration — `config.py`

Everything that used to be hardcoded or duplicated now lives in one place:

- **Path resolution** — `config.find_data_base()` locates the `abilene-TM`
  dataset automatically (handles the nested `abilene-TM/abilene-TM/` layout). No
  absolute `C:\Users\...` paths anywhere.
- **Operating regime** — `SCALE_FACTOR` scales demand into a genuinely congested
  regime (the raw data leaves the network ~6 % utilised, so "congestion
  rerouting" on it is meaningless).
- **Absolute congestion thresholds** — labels are Low <50 % / Medium 50-70 % /
  High 70-90 % / Critical ≥90 % of link capacity. "Critical" means a real
  congestion event.
- **One feature builder** — `config.make_features` is used by **both**
  `main.py` (training data) and `05_routing.ipynb` (inference), so training and
  simulation can never drift apart.

## Optimal multipath routing — `routing_lp.py`

- `min_max_routing(G, traffic)` solves the multi-commodity-flow LP that minimises
  the maximum link utilisation, splitting each flow across multiple paths. This
  is what actually relieves congestion: single-path cost-penalty rerouting cannot
  (moving a whole flow off its shortest path just overloads another link — we
  measured the naive version making congestion >3× worse).
- `routing_policy(G, traffic)` turns that LP solution into a per-(node,
  destination) **forwarding table** (split fractions), and `apply_policy(G,
  traffic, policy)` carries a *different* demand through it. This is what makes
  the controller **proactive**: the policy computed from predicted demand is
  installed before the real traffic arrives, exactly like a router's forwarding
  table. The XGBoost model decides **when** to install one.
- `min_max_paths(G, traffic, k=4)` is a **scalable** path-based LP restricted to
  the k shortest paths per OD pair (variables ~ |OD|·k instead of |dests|·|edges|).
  It matches the exact node-arc LP on Abilene (asserted in the tests) and keeps
  the LP small on larger topologies. All solvers report solve time.

The control loop itself lives in **`sim.py`** (`run_proactive`), shared by
`05_routing.ipynb`, `06_comparison.ipynb`, `sensitivity.py`, and the tests — one
implementation, no copy-pasted notebook cells.

## Run order

| Step | File | What it does | Saves |
|------|------|-------------|-------|
| 0 | `main.py` | Build dataset: route scaled TMs on the directed graph, label by absolute congestion | `network_dataset.csv` |
| 1 | `01_graph.ipynb` | Build directed Abilene graph via `config.build_graph()` | `graph.pkl` |
| 2 | `02_traffic_matrix.ipynb` | Parse + scale TMs into timesteps | `traffic.pkl` |
| 3 | `03_model.ipynb` | Train XGBoost, **compare against naive baselines**, save model | `xgb_model.pkl` + plots |
| 4 | `04_utilization.ipynb` | Visualise link-utilisation patterns | `link_utilization_summary.csv` + plots |
| 5 | `05_routing.ipynb` | Proactive ML multipath rerouting vs IGP + optimal (guarded) | `routing_results.pkl` + plots |
| 6 | `06_comparison.ipynb` | Full before/after comparison | plots |

## Setup

```bash
pip install -r requirements.txt
```

Place the Abilene dataset anywhere under the project so that a folder containing
both `topo/` and `TM/` exists (e.g. `abilene-TM/abilene-TM/`). `config.py` finds
it automatically.

```
project/
├── config.py                 ← shared paths / constants / features
├── routing_lp.py             ← min-max LP (exact + k-shortest-path) + forwarding policy
├── sim.py                    ← shared IGP / utilisation / proactive control loop
├── main.py                   ← generates network_dataset.csv
├── 01_graph.ipynb … 06_comparison.ipynb
├── test_pipeline.py          ← correctness checks (python test_pipeline.py)
├── sensitivity.py            ← robustness sweep across load scales
├── predictor_study.py        ← demand-predictor comparison (persistence wins)
├── requirements.txt
└── abilene-TM/                ← raw dataset (git-ignored, download separately)
    └── abilene-TM/
        ├── topo/Abilene-Topo-10-04-2004.xml
        └── TM/2004/03/*.xml
```

## Results

Measured over a **held-out 200-step window** (the last 20 % of timesteps, which
the model never trained on; SCALE_FACTOR = 12). The model triggered a proactive
reroute on **199 / 200** steps. "Optimal" is the clairvoyant LP on the *actual*
demand (needs future knowledge) — the ceiling the proactive controller chases.

| Metric | IGP baseline | Proactive ML | Optimal | Change vs IGP |
|--------|--------------|--------------|---------|---------------|
| Avg max utilisation | 0.977 | 0.710 | 0.675 | **−27.3 %** |
| Peak max utilisation | 1.185 | 1.019 | 0.933 | **−14.0 %** |
| Avg links > 70 % | 5.31 | 3.76 | 3.81 | **−29 %** |
| Avg links > 90 % | 2.00 | 0.04 | 0.03 | **−98 %** |
| Steps overloaded (>100 %) | 109 | 1 | 0 | **−99 %** |
| Avg mean utilisation | 0.367 | 0.399 | 0.399 | +8.7 % (longer paths) |

LP solve time ≈ 5.4 ms/step (12 nodes, 30 edges). The proactive controller
**captures ~88 % of the achievable IGP→optimal improvement** using only
predicted demand — the remaining ~12 % is the price of not knowing the future
(one residual overloaded step where prediction error left the policy slightly
mismatched). The slight rise in *mean* utilisation is expected: multipath uses
longer paths to spread load and shave the peak (the min-max-vs-total tradeoff).

### Robustness & analysis scripts
- `python sensitivity.py` — re-runs the controller at load scales 6 / 12 / 20.
  At scale 6 there's no congestion so it correctly no-ops; at 12 and 20 it
  captures ~89 % of the optimal gap. The gain grows with congestion.
- `python predictor_study.py` — compares demand predictors (persistence, EMA,
  linear trend, Ridge + time-of-day) across horizons. **Persistence wins at
  every horizon**, which is why the proactive loop uses it — the choice is
  evidence-based, not assumed.
- `python test_pipeline.py` — 6 correctness checks (LP ≤ IGP, policy reproduces
  the optimum, k-shortest-path LP matches the exact LP, flow conservation,
  feature length, label thresholds).

## Honest notes on what the ML contributes
- The **congestion relief comes from multipath routing**; the model's role is
  the **proactive trigger** — it predicts when congestion is coming so a
  forwarding policy is installed *ahead of the traffic* (and the optimiser runs
  only when needed, 150/200 steps here).
- The policy is computed from **predicted** demand. Persistence is the strong
  predictor here (link utilisation is highly autocorrelated) — `predictor_study.py`
  confirms a learned model does not beat it, and the classifier itself roughly
  ties a persistence baseline (`03_model.ipynb`). The honest cost of prediction
  error is visible as the ~12 % gap to the clairvoyant optimum.
- The guard (`accept reroute only if it lowers max utilisation`) means the
  controller can never make things worse than IGP.

### Possible next steps
- A learned demand predictor that beats persistence at longer lead times (where
  seasonality matters) to close more of the gap to optimal.
- Validate on a second topology (e.g. GÉANT) using the scalable `min_max_paths`
  solver.

## Output files

| File | Generated by |
|------|-------------|
| `network_dataset.csv` | `main.py` |
| `graph.pkl` | `01_graph.ipynb` |
| `traffic.pkl` | `02_traffic_matrix.ipynb` |
| `xgb_model.pkl`, `confusion_matrix.png`, `feature_importance.png` | `03_model.ipynb` |
| `utilization_*.png`, `network_utilization.png`, `link_utilization_summary.csv` | `04_utilization.ipynb` |
| `routing_comparison.png`, `network_comparison.png`, `routing_results.pkl` | `05_routing.ipynb` |
| `comparison_*.png`, `prediction_distribution.png` | `06_comparison.ipynb` |
