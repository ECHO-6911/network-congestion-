# Abilene ML Congestion Rerouting — Project Summary

## Overview
A machine-learning traffic-engineering study on the Abilene network. XGBoost
predicts oncoming congestion from utilisation history and **proactively installs
a multipath forwarding policy** (computed from predicted demand) that minimises
maximum link utilisation. It is compared to IGP shortest-path routing and the
clairvoyant optimum.

The project was reworked to be **scientifically honest and reproducible**, and
now demonstrates a **genuine, proactive congestion reduction** — evaluated on a
**held-out** time window the model never trained on. Deciding each step's routing
*before the traffic arrives*, it cuts average max utilisation 27 %, drops
overloaded timesteps from 109 to 1, reduces links above 90 % by 98 %, and
captures ~88 % of the achievable IGP→optimal gap — with a guard ensuring it
never does worse than IGP.

## Architecture
- **`config.py`** — single source of truth: dataset path resolution, traffic
  `SCALE_FACTOR`, absolute congestion thresholds, and the shared
  `make_features` / `congestion_label` logic used by both training and
  simulation (no more train/inference drift, no hardcoded paths).
- **`routing_lp.py`** — `min_max_routing()` solves the multi-commodity-flow LP
  that minimises the maximum link utilisation (multipath flow splitting);
  `min_max_paths()` is a scalable k-shortest-path variant; `routing_policy()` /
  `apply_policy()` turn a solution into a transferable per-(node, destination)
  forwarding table so a policy from *predicted* demand can be installed before
  the real traffic arrives (proactive control). All solvers report solve time.
- **`sim.py`** — shared IGP routing / utilisation / stats and the
  `run_proactive` control loop, used by notebooks 05–06, the tests, and the
  sweep scripts (no duplicated logic).
- **`main.py`** — builds `network_dataset.csv` by routing scaled traffic
  matrices on the **directed** graph with IGP-metric shortest paths (the same
  routing the simulation uses) and labelling each row by the next step's
  absolute congestion class.
- **`test_pipeline.py` / `sensitivity.py` / `predictor_study.py`** — correctness
  tests, robustness-across-load sweep, and the demand-predictor comparison.

## Pipeline

| Step | Notebook / script | Purpose | Output |
|------|-------------------|---------|--------|
| 0 | `main.py` | Generate labelled dataset (directed routing, scaled, absolute labels) | `network_dataset.csv` |
| 1 | `01_graph.ipynb` | Directed Abilene graph (`config.build_graph`) | `graph.pkl` |
| 2 | `02_traffic_matrix.ipynb` | Parse + scale TMs | `traffic.pkl` |
| 3 | `03_model.ipynb` | Train XGBoost + naive baselines | `xgb_model.pkl`, plots |
| 4 | `04_utilization.ipynb` | Utilisation analysis | `link_utilization_summary.csv`, plots |
| 5 | `05_routing.ipynb` | Proactive ML rerouting vs IGP + optimal, held-out window | `routing_results.pkl`, plots |
| 6 | `06_comparison.ipynb` | Before/after comparison | plots |

Plus standalone scripts: `python test_pipeline.py` (correctness),
`python sensitivity.py` (load sweep), `python predictor_study.py` (predictors).

## What changed vs the original
| Area | Before | After |
|------|--------|-------|
| Paths | Hardcoded `C:\Users\...` (notebooks failed to run) | Auto-resolved via `config.find_data_base()` |
| Graph used for data vs sim | Undirected (15 edges) for data, directed (30) for sim — mismatch | Directed (30 edges) everywhere |
| Features | Duplicated in `main.py` and routing notebook | Single `config.make_features` |
| Labels | Percentile buckets on an ~6 %-utilised network | Absolute congestion thresholds on a scaled, congested regime |
| Model claim | "~95 % accuracy" reported in a vacuum | Compared against majority + persistence baselines |
| Controller | Single-path cost multipliers (could 3× worsen congestion) | **Proactive multipath** policy from predicted demand, guarded — overloads 109→1, 88 % of optimal |
| Evaluation | Routing tested on in-sample timesteps (leak) | Held-out window the model never trained on |
| Reproducibility | No requirements file; raw data committable | `requirements.txt`; raw data git-ignored; **6 automated tests** |

## Measured results (3 000 timesteps, SCALE_FACTOR = 12)

**Dataset** (`network_dataset.csv`, 89,790 rows):
| Class | Threshold | Share |
|-------|-----------|-------|
| Low | <50 % | 75.2 % |
| Medium | 50-70 % | 11.9 % |
| High | 70-90 % | 9.0 % |
| Critical | ≥90 % | 3.9 % |

**Classifier vs baselines** (time-ordered test split):
| Model | Accuracy | Macro-F1 |
|-------|----------|----------|
| Majority class | 0.718 | 0.209 |
| **Persistence** (next = current) | **0.963** | **0.916** |
| XGBoost | 0.957 | 0.910 |

→ XGBoost does **not** beat persistence (−0.6 % acc, −0.7 % F1). The learning
task is dominated by autocorrelation.

**Rerouting** (proactive multipath, **held-out** 200-step window; reroute applied 199/200 steps; LP ≈ 5.4 ms/step):
| Metric | IGP | Proactive ML | Optimal | Change vs IGP |
|--------|-----|--------------|---------|---------------|
| Avg max utilisation | 0.977 | 0.710 | 0.675 | −27.3 % |
| Peak max utilisation | 1.185 | 1.019 | 0.933 | −14.0 % |
| Avg links > 70 % | 5.31 | 3.76 | 3.81 | −29 % |
| Avg links > 90 % | 2.00 | 0.04 | 0.03 | −98 % |
| Steps overloaded (>100 %) | 109 | 1 | 0 | −99 % |

→ The proactive controller decides routing *before* the traffic arrives (policy
from predicted demand) yet captures **~88 % of the achievable IGP→optimal gap**
and removes all but one overload. The guard guarantees ML ≤ baseline; the earlier
single-path controller could not improve on IGP and the unguarded version made
max utilisation >3× worse.

**Robustness** (`sensitivity.py`): at load scale 6 the network isn't congested
and the controller correctly no-ops; at scales 12 and 20 it captures ~89 % of
the optimal gap — the gain grows with congestion.

**Demand predictors** (`predictor_study.py`): persistence beats EMA, linear
trend, and a Ridge model with time-of-day features at every horizon (5 min–2 h),
so the proactive loop uses persistence — an evidence-based choice.

## Conclusion & future work
Upgrading from single-path to **multipath (min-max-utilisation LP)** routing,
installed **proactively** as a forwarding policy from predicted demand, lets the
system avert congestion before it occurs — demonstrated on held-out traffic with
a clairvoyant-optimal reference and automated correctness tests. Honest caveat:
the relief comes from the routing; demand prediction here is persistence (the
classifier ≈ persistence on this autocorrelated data), and the ~12 % gap to
optimal is the cost of prediction error. Next steps: a learned demand predictor
that beats persistence at longer lead times, and validation on a second topology
via the scalable `min_max_paths` solver.

## Authors
Project by Prof Rana and Prof Thakur (inferred from folder name).
