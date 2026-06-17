"""
sim.py — Shared simulation helpers for the routing notebooks.

Centralises the IGP routing, utilisation/statistics, and the proactive control
loop so that 05_routing.ipynb and 06_comparison.ipynb (and the tests / sweep
scripts) all use one implementation instead of copy-pasted cells.

The proactive loop:
  * routes the baseline with IGP shortest paths,
  * asks the model to predict oncoming congestion from utilisation history,
  * if congestion is predicted, applies the forwarding policy that was computed
    AT THE PREVIOUS STEP from the (persistence-)predicted demand — i.e. routing
    is decided before the real traffic arrives,
  * keeps that reroute only if it lowers max utilisation (guard), and
  * also records the clairvoyant optimum (policy solved on the actual demand).
"""

import numpy as np
import networkx as nx

import config
import routing_lp


def igp_load(G, traffic):
    """Single-path IGP shortest-path routing -> {edge: load}."""
    load = {e: 0.0 for e in G.edges()}
    for s, d, dem in traffic:
        if not (G.has_node(s) and G.has_node(d)):
            continue
        try:
            path = nx.shortest_path(G, s, d, weight="metric")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
        for i in range(len(path) - 1):
            load[(path[i], path[i + 1])] += dem
    return load


def utilisation(G, load):
    return {e: load[e] / G[e[0]][e[1]]["capacity"] for e in G.edges()}


def stats(G, load):
    u = list(utilisation(G, load).values())
    return {
        "max_util": float(np.max(u)),
        "mean_util": float(np.mean(u)),
        "links_above_70": int(sum(x > 0.7 for x in u)),
        "links_above_90": int(sum(x > 0.9 for x in u)),
    }


def _features(G, load, history):
    util = utilisation(G, load)
    return np.array([config.make_features(util[e], history[e]) for e in G.edges()])


def run_proactive(G, all_traffic, model, start, n_steps, window=config.WINDOW):
    """Run the proactive guarded controller over all_traffic[start : start+n_steps].

    `start` should be inside the model's held-out (test) time region so the
    classifier is never evaluated on timesteps it trained on.

    Returns a dict with baseline / rerouted (proactive) / optimal histories,
    plus n_acted and avg LP solve time.
    """
    edges = list(G.edges())
    history = {e: [0.0] * (window - 1) for e in edges}

    # Warm up history on the `window` steps immediately before `start`.
    for t in range(max(0, start - window), start):
        u = utilisation(G, igp_load(G, all_traffic[t]))
        for e in edges:
            history[e] = [u[e]] + history[e][:-1]

    baseline_history, rerouted_history, optimal_history = [], [], []
    solve_ms = []
    n_acted = 0
    prev_policy = None   # policy computed last step from predicted (= persistence) demand

    for i in range(n_steps):
        traffic = all_traffic[start + i]

        # Baseline IGP
        b_load = igp_load(G, traffic)
        b_stats = stats(G, b_load)
        baseline_history.append(b_stats)

        # Model predicts oncoming congestion from history
        congested = any(int(p) >= 2 for p in model.predict(_features(G, b_load, history)))

        # Apply the pre-installed proactive policy, guarded
        m_stats = b_stats
        if congested and prev_policy is not None:
            cand = stats(G, routing_lp.apply_policy(G, traffic, prev_policy))
            if cand["max_util"] < b_stats["max_util"] - 1e-9:
                m_stats = cand
                n_acted += 1
        rerouted_history.append(m_stats)

        # Clairvoyant optimum + this step's policy (timed). Persistence: this
        # step's policy becomes the one installed for the next step.
        policy, _U, t_solve = routing_lp.routing_policy(G, traffic, return_time=True)
        solve_ms.append(1000.0 * t_solve)
        optimal_history.append(stats(G, routing_lp.apply_policy(G, traffic, policy)))
        prev_policy = policy

        # Advance history on the realised (baseline) utilisation
        u = utilisation(G, b_load)
        for e in edges:
            history[e] = [u[e]] + history[e][:-1]

    return {
        "baseline_history": baseline_history,
        "rerouted_history": rerouted_history,
        "optimal_history": optimal_history,
        "n_acted": n_acted,
        "sim_start": start,
        "avg_solve_ms": float(np.mean(solve_ms)) if solve_ms else 0.0,
    }


def summarize(history):
    return {
        "avg_max": float(np.mean([s["max_util"] for s in history])),
        "peak_max": float(np.max([s["max_util"] for s in history])),
        "mean_util": float(np.mean([s["mean_util"] for s in history])),
        "links_70": float(np.mean([s["links_above_70"] for s in history])),
        "links_90": float(np.mean([s["links_above_90"] for s in history])),
        "overload": int(sum(1 for s in history if s["max_util"] > 1.0)),
    }
