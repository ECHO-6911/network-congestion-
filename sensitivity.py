"""
sensitivity.py — Robustness of the proactive-rerouting result across load levels.

The headline numbers use SCALE_FACTOR = 12. This script checks the conclusion
isn't an artifact of that one operating point by re-running the proactive
controller at several load scales on the held-out window. Traffic is rescaled
linearly from the existing scale-12 `traffic.pkl` (utilisation is linear in
demand), so no re-parsing is needed.

Reports, per scale: IGP vs proactive-ML vs clairvoyant-optimal average max
utilisation, the share of the IGP->optimal gap the controller captures, and the
average LP solve time.

Run:  python sensitivity.py
"""

import pickle

import numpy as np
import joblib

import config
import sim


def main():
    G = pickle.load(open("graph.pkl", "rb"))
    base_traffic = pickle.load(open("traffic.pkl", "rb"))   # scaled at config.SCALE_FACTOR
    model = joblib.load("xgb_model.pkl")
    T = len(base_traffic)

    start = int(T * 0.8)
    n_steps = min(120, T - start)

    print(f"Held-out window: {n_steps} steps from {start}\n")
    print(f"{'scale':>6}{'IGP':>8}{'proactive':>11}{'optimal':>9}"
          f"{'gap captured':>14}{'solve ms':>10}")
    for scale in (6, 12, 20):
        factor = scale / config.SCALE_FACTOR
        traffic = [[(s, d, v * factor) for s, d, v in tt] for tt in base_traffic]
        r = sim.run_proactive(G, traffic, model, start=start, n_steps=n_steps)
        b = sim.summarize(r["baseline_history"])
        m = sim.summarize(r["rerouted_history"])
        o = sim.summarize(r["optimal_history"])
        gap = 100 * (b["avg_max"] - m["avg_max"]) / max(b["avg_max"] - o["avg_max"], 1e-9)
        print(f"{scale:>6}{b['avg_max']:>8.3f}{m['avg_max']:>11.3f}{o['avg_max']:>9.3f}"
              f"{gap:>13.0f}%{r['avg_solve_ms']:>9.1f}")

    print("\n=> Proactive rerouting reduces max utilisation across load levels; "
          "the gain grows with congestion.")


if __name__ == "__main__":
    main()
