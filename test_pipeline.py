"""
test_pipeline.py — lightweight correctness checks for the routing pipeline.

Run:  python test_pipeline.py
(No pytest needed; plain asserts. Exits non-zero on failure.)

Covers the invariants that are easy to break and hard to spot by eye:
  * feature engineering is the single shared implementation (length + determinism)
  * absolute congestion-label boundaries
  * the LP optimum never exceeds IGP's max utilisation
  * applying a policy to the demand it was solved for reproduces the LP optimum
  * the scalable k-shortest-path LP matches the exact node-arc LP on Abilene
  * a forwarding policy conserves flow (delivers exactly the offered demand)
"""

import pickle

import numpy as np
import networkx as nx

import config
import routing_lp
import sim


def _load():
    G = pickle.load(open("graph.pkl", "rb"))
    traffic = pickle.load(open("traffic.pkl", "rb"))
    return G, traffic


def test_feature_vector():
    f = config.make_features(0.5, [0.4, 0.3, 0.2, 0.1, 0.0])
    assert len(f) == len(config.FEATURE_COLUMNS) == 14, "feature length mismatch"
    assert f == config.make_features(0.5, [0.4, 0.3, 0.2, 0.1, 0.0]), "not deterministic"
    print("ok  feature vector: length 14, deterministic")


def test_congestion_labels():
    assert config.congestion_label(0.0) == 0
    assert config.congestion_label(0.49) == 0
    assert config.congestion_label(0.50) == 1
    assert config.congestion_label(0.69) == 1
    assert config.congestion_label(0.70) == 2
    assert config.congestion_label(0.89) == 2
    assert config.congestion_label(0.90) == 3
    assert config.congestion_label(5.0) == 3
    print("ok  congestion labels: absolute thresholds at 0.5 / 0.7 / 0.9")


def test_lp_not_worse_than_igp():
    G, traffic = _load()
    for t in (50, 150, 199):
        tt = traffic[t]
        igp = sim.stats(G, sim.igp_load(G, tt))["max_util"]
        _, U = routing_lp.min_max_routing(G, tt)
        assert U <= igp + 1e-6, f"LP optimum {U:.4f} worse than IGP {igp:.4f} at t={t}"
    print("ok  LP optimum <= IGP max utilisation")


def test_policy_reproduces_optimum():
    G, traffic = _load()
    tt = traffic[150]
    policy, U = routing_lp.routing_policy(G, tt), None
    _, U = routing_lp.min_max_routing(G, tt)
    load = routing_lp.apply_policy(G, tt, policy)
    mx = max(load[e] / G[e[0]][e[1]]["capacity"] for e in G.edges())
    assert abs(mx - U) < 1e-3, f"policy max {mx:.4f} != LP optimum {U:.4f}"
    print(f"ok  policy applied to its own demand reproduces optimum ({mx:.3f})")


def test_kshortest_matches_exact():
    G, traffic = _load()
    tt = traffic[150]
    _, U_exact = routing_lp.min_max_routing(G, tt)
    _, U_ksp, _ = routing_lp.min_max_paths(G, tt, k=4)
    # k-SP is a restriction, so U_ksp >= U_exact; on Abilene they should be close.
    assert U_ksp >= U_exact - 1e-6
    assert U_ksp <= U_exact + 0.05, f"k-SP {U_ksp:.4f} far from exact {U_exact:.4f}"
    print(f"ok  k-shortest-path LP matches exact ({U_ksp:.3f} vs {U_exact:.3f})")


def test_flow_conservation():
    G, traffic = _load()
    tt = traffic[150]
    policy = routing_lp.routing_policy(G, tt)
    # Check each destination in isolation so total edge load is single-commodity
    # (otherwise transit traffic through a node contaminates the accounting).
    dests = sorted({d for s, d, v in tt if G.has_node(s) and G.has_node(d) and v > 0})
    offered_total = 0.0
    for d in dests:
        tt_d = [(s, dd, v) for s, dd, v in tt if dd == d and v > 0]
        offered = sum(v for _, _, v in tt_d)
        offered_total += offered
        load = routing_lp.apply_policy(G, tt_d, policy)
        inflow = sum(load[(u, w)] for (u, w) in G.edges() if w == d)
        outflow = sum(load[(u, w)] for (u, w) in G.edges() if u == d)
        delivered = inflow - outflow          # net flow absorbed at destination d
        assert abs(delivered - offered) / max(offered, 1.0) < 1e-3, \
            f"flow not conserved for dest {d}: {delivered:.0f} vs offered {offered:.0f}"
    print(f"ok  policy conserves flow per destination (total {offered_total:.0f})")


if __name__ == "__main__":
    tests = [
        test_feature_vector,
        test_congestion_labels,
        test_lp_not_worse_than_igp,
        test_policy_reproduces_optimum,
        test_kshortest_matches_exact,
        test_flow_conservation,
    ]
    for t in tests:
        t()
    print(f"\nAll {len(tests)} tests passed.")
