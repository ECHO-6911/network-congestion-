"""
routing_lp.py — Optimal multipath routing (minimise maximum link utilisation)
and a transferable forwarding policy for *proactive* rerouting.

Single-path shortest-path routing cannot relieve congestion on a sparse
topology: moving a whole flow off its shortest path just overloads another
link. The fix is to allow traffic to be *split* across multiple paths. The
classic formulation is the multi-commodity-flow LP that minimises the maximum
link utilisation U:

    minimise   U
    s.t.       flow conservation per commodity
               sum of flows on edge e  <=  U * capacity(e)      for every edge
               flows >= 0

Two solvers:
  * `_solve`      — exact node-arc LP, commodities aggregated by destination.
                    Variables ~ |dests| * |edges|. Exact but grows with the net.
  * `min_max_paths` — scalable path-based LP restricted to the k shortest paths
                    per OD pair. Variables ~ |OD| * k. Matches the exact LP on
                    Abilene (see tests) while staying small on large topologies.

Proactive use: `routing_policy` turns a solution into a per-(node, destination)
forwarding table, and `apply_policy` carries a *different* demand through it, so
a policy computed from predicted demand can be installed before the real
traffic arrives.
"""

import time
import collections
from itertools import islice

import numpy as np
import networkx as nx
from scipy.optimize import linprog


def _solve(G, traffic):
    """Exact node-arc min-max LP. Returns (per-dest edge-flow dict, U, solve_seconds)."""
    t0 = time.perf_counter()
    edges = list(G.edges())
    E = len(edges)
    cap = np.array([G[u][v]["capacity"] for u, v in edges], dtype=float)
    nodes = list(G.nodes())

    out_e = {n: [] for n in nodes}
    in_e = {n: [] for n in nodes}
    for i, (u, v) in enumerate(edges):
        out_e[u].append(i)
        in_e[v].append(i)

    valid = [(s, d, v) for s, d, v in traffic
             if G.has_node(s) and G.has_node(d) and v > 0]
    dests = sorted({d for _, d, _ in valid})
    if not dests:
        return {}, 0.0, time.perf_counter() - t0

    supply = collections.defaultdict(lambda: collections.defaultdict(float))
    for s, d, v in valid:
        supply[d][s] += v
        supply[d][d] -= v

    K = len(dests)
    nvar = K * E + 1
    Ui = nvar - 1

    def vid(k, e):
        return k * E + e

    c = np.zeros(nvar)
    c[Ui] = 1.0

    A_eq = np.zeros((K * len(nodes), nvar))
    b_eq = np.zeros(K * len(nodes))
    r = 0
    for k, d in enumerate(dests):
        for n in nodes:
            for e in out_e[n]:
                A_eq[r, vid(k, e)] += 1
            for e in in_e[n]:
                A_eq[r, vid(k, e)] -= 1
            b_eq[r] = supply[d].get(n, 0.0)
            r += 1

    A_ub = np.zeros((E, nvar))
    for e in range(E):
        for k in range(K):
            A_ub[e, vid(k, e)] = 1.0
        A_ub[e, Ui] = -cap[e]
    b_ub = np.zeros(E)

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=[(0, None)] * (K * E) + [(0, None)], method="highs")
    dt = time.perf_counter() - t0
    if not res.success:
        return {}, float("nan"), dt
    flows = {d: np.array([res.x[vid(k, e)] for e in range(E)])
             for k, d in enumerate(dests)}
    return flows, float(res.x[Ui]), dt


def min_max_paths(G, traffic, k=4):
    """Scalable path-based min-max LP using the k shortest paths per OD pair.

    Returns ({edge: load}, U, solve_seconds). Demand is split across at most k
    precomputed paths per source-destination pair, so the LP has ~|OD|*k
    variables regardless of how dense the graph is.
    """
    t0 = time.perf_counter()
    edges = list(G.edges())
    eidx = {e: i for i, e in enumerate(edges)}
    E = len(edges)
    cap = np.array([G[u][v]["capacity"] for u, v in edges], dtype=float)

    valid = [(s, d, v) for s, d, v in traffic
             if G.has_node(s) and G.has_node(d) and v > 0]
    paths = []          # list of (edge-index list, demand)
    od_paths = []       # indices into `paths` grouped per OD (for the = demand constraint)
    for s, d, dem in valid:
        try:
            ksp = list(islice(nx.shortest_simple_paths(G, s, d, weight="metric"), k))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
        group = []
        for p in ksp:
            group.append(len(paths))
            paths.append(([eidx[(p[i], p[i + 1])] for i in range(len(p) - 1)], dem))
        od_paths.append((group, dem))

    P = len(paths)
    if P == 0:
        return {e: 0.0 for e in edges}, 0.0, time.perf_counter() - t0
    nvar = P + 1
    Ui = P
    c = np.zeros(nvar)
    c[Ui] = 1.0

    # equality: paths of an OD sum to its demand
    A_eq = np.zeros((len(od_paths), nvar))
    b_eq = np.zeros(len(od_paths))
    for r, (group, dem) in enumerate(od_paths):
        for pi in group:
            A_eq[r, pi] = 1.0
        b_eq[r] = dem

    # capacity: sum of path flows on edge e <= U*cap_e
    A_ub = np.zeros((E, nvar))
    for pi, (eis, _dem) in enumerate(paths):
        for ei in eis:
            A_ub[ei, pi] += 1.0
    for e in range(E):
        A_ub[e, Ui] = -cap[e]
    b_ub = np.zeros(E)

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=[(0, None)] * P + [(0, None)], method="highs")
    dt = time.perf_counter() - t0
    load = {e: 0.0 for e in edges}
    if res.success:
        for pi, (eis, _dem) in enumerate(paths):
            f = res.x[pi]
            for ei in eis:
                load[edges[ei]] += f
        return load, float(res.x[Ui]), dt
    return load, float("nan"), dt


def min_max_routing(G, traffic, return_time=False):
    """Reactive: optimal {edge: load} and max utilisation for `traffic`."""
    edges = list(G.edges())
    flows, U, dt = _solve(G, traffic)
    load = {e: 0.0 for e in edges}
    for f in flows.values():
        for i, e in enumerate(edges):
            load[e] += f[i]
    return (load, U, dt) if return_time else (load, U)


def routing_policy(G, traffic, return_time=False):
    """Per-(node, destination) forwarding table from the optimal LP for `traffic`.

    policy[dest] = np.array over edges giving, at each edge's tail node, the
    fraction of dest-bound flow leaving on that edge — a destination-based
    hop-by-hop forwarding table that `apply_policy` can run a *different* demand
    through.
    """
    edges = list(G.edges())
    nodes = list(G.nodes())
    out_e = {n: [] for n in nodes}
    for i, (u, v) in enumerate(edges):
        out_e[u].append(i)

    flows, U, dt = _solve(G, traffic)
    policy = {}
    for d, f in flows.items():
        s = np.zeros(len(edges))
        for n in nodes:
            tot = sum(f[e] for e in out_e[n])
            if tot > 1e-9:
                for e in out_e[n]:
                    s[e] = f[e] / tot
        policy[d] = s
    return (policy, U, dt) if return_time else policy


def apply_policy(G, traffic, policy):
    """Carry `traffic` through a forwarding `policy`; return {edge: load}.

    Per destination the split fractions define a linear flow propagation
    g = (I - S^T)^{-1} demand, where S[n,m] is the fraction of dest-bound flow
    forwarded n->m. Destinations with no policy fall back to IGP shortest paths.
    """
    edges = list(G.edges())
    nodes = list(G.nodes())
    nidx = {n: i for i, n in enumerate(nodes)}
    N = len(nodes)
    eidx = {e: i for i, e in enumerate(edges)}
    load = np.zeros(len(edges))

    by_dest = collections.defaultdict(lambda: np.zeros(N))
    for s, d, v in traffic:
        if G.has_node(s) and G.has_node(d) and v > 0:
            by_dest[d][nidx[s]] += v

    for d, dem in by_dest.items():
        if d not in policy:
            for si in range(N):
                if dem[si] <= 0:
                    continue
                try:
                    p = nx.shortest_path(G, nodes[si], d, weight="metric")
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    continue
                for i in range(len(p) - 1):
                    load[eidx[(p[i], p[i + 1])]] += dem[si]
            continue

        s = policy[d]
        S = np.zeros((N, N))
        for ei, (u, v) in enumerate(edges):
            S[nidx[u], nidx[v]] += s[ei]
        try:
            g = np.linalg.solve(np.eye(N) - S.T, dem)
        except np.linalg.LinAlgError:
            g = dem
        g = np.maximum(g, 0)
        for ei, (u, v) in enumerate(edges):
            load[ei] += s[ei] * g[nidx[u]]

    return {e: load[eidx[e]] for e in edges}
