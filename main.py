"""
main.py — Generate the ML training dataset (network_dataset.csv).

Pipeline:
  1. Build the directed Abilene graph (capacity + IGP metric per edge).
  2. Route each (scaled) traffic matrix with IGP shortest-path routing and
     compute per-link utilisation -> a utilisation time series.
  3. Slide a 6-step window over the series to build 14 features per
     (timestep, edge) and label each row by the NEXT step's ABSOLUTE
     congestion class (Low / Medium / High / Critical).

Key properties (kept consistent with 05_routing.ipynb via config.py):
  * Directed graph + IGP-metric routing  -> same topology as the simulation.
  * Demands scaled by config.SCALE_FACTOR -> a genuinely congested regime.
  * Absolute congestion thresholds        -> labels mean real congestion.

Run:  python main.py
"""

import numpy as np
import pandas as pd
import networkx as nx

import config


def compute_utilization(graph, traffic):
    """Route `traffic` with IGP shortest paths and return {edge: utilisation}."""
    loads = {edge: 0.0 for edge in graph.edges()}
    for src, dst, demand in traffic:
        if not (graph.has_node(src) and graph.has_node(dst)):
            continue
        try:
            path = nx.shortest_path(graph, src, dst, weight="metric")
        except nx.NetworkXNoPath:
            continue
        for k in range(len(path) - 1):
            loads[(path[k], path[k + 1])] += demand
    return {
        edge: loads[edge] / graph[edge[0]][edge[1]]["capacity"]
        for edge in loads
    }


def main():
    print("Locating dataset...")
    base = config.find_data_base()
    print(f"  data base : {base}")

    print("Loading topology...")
    G = config.build_graph(base)
    print(f"  {G.number_of_nodes()} nodes, {G.number_of_edges()} edges (directed)")

    tm_paths = config.tm_files(base)
    print(f"Routing {len(tm_paths)} traffic matrices "
          f"(scale x{config.SCALE_FACTOR})...")

    time_series = []  # list of {edge: utilisation}
    for i, fpath in enumerate(tm_paths):
        traffic = config.parse_traffic(fpath, scale=config.SCALE_FACTOR)
        time_series.append(compute_utilization(G, traffic))
        if (i + 1) % 500 == 0:
            print(f"  ...{i + 1}/{len(tm_paths)}")

    # Report the resulting congestion regime so the dataset is auditable.
    all_utils = np.array([u for ts in time_series for u in ts.values()])
    print(f"Utilisation regime: mean {all_utils.mean():.3f}  "
          f"p90 {np.percentile(all_utils, 90):.3f}  max {all_utils.max():.3f}")

    print("Building feature/label rows...")
    edges = list(G.edges())
    window = config.WINDOW
    rows = []
    for t in range(window, len(time_series) - 1):
        for edge in edges:
            current = time_series[t][edge]
            history = [time_series[t - i][edge] for i in range(1, window)]
            features = config.make_features(current, history)
            label = config.congestion_label(time_series[t + 1][edge])
            rows.append(features + [label])

    df = pd.DataFrame(rows, columns=config.FEATURE_COLUMNS + ["label"])
    df.to_csv("network_dataset.csv", index=False)

    print(f"\nSaved network_dataset.csv  ({len(df):,} rows)")
    counts = df["label"].value_counts().sort_index()
    for cls, name in enumerate(config.CLASS_NAMES):
        n = int(counts.get(cls, 0))
        print(f"  {cls} {name:<9}: {n:>8,}  ({100 * n / len(df):5.1f}%)")


if __name__ == "__main__":
    main()
