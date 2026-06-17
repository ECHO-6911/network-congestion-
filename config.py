"""
config.py — Shared configuration and path resolution for the
Abilene ML congestion-rerouting pipeline.

Centralises everything that used to be hardcoded or duplicated across
main.py and the notebooks:
  * robust location of the abilene-TM dataset (handles nested layouts)
  * the traffic SCALE_FACTOR used to push the network into a congested
    operating regime
  * ABSOLUTE congestion thresholds + class names (replaces the old
    percentile-based labels, which only ranked an uncongested network)
  * the shared 14-feature engineering and labelling logic so that
    main.py (training data) and 05_routing.ipynb (inference) cannot drift
    apart.

Import this from any notebook or script:

    import config
    BASE = config.find_data_base()
    G = config.build_graph()
"""

import os
import glob
import xml.etree.ElementTree as ET

import numpy as np
import networkx as nx

# ---------------------------------------------------------------------------
# Operating-regime configuration
# ---------------------------------------------------------------------------
# The raw Abilene demands leave the network almost empty (max utilisation
# ~6-12%), so "congestion rerouting" on the raw data is meaningless. We scale
# every demand by SCALE_FACTOR to reach a realistic regime where a meaningful
# fraction of links cross real congestion thresholds. Tree models are
# scale-invariant per feature, so this only changes which links count as
# congested -- it does not artificially help the classifier.
SCALE_FACTOR = 12

# How many contiguous 5-minute timesteps to use (kept contiguous so the
# time-series features -- rate / EMA / trend -- stay meaningful). Set to None
# to use every timestep (~27.6k files, several minutes to parse).
MAX_TIMESTEPS = 3000

# History window: current utilisation u(t) + 5 past values u(t-1)..u(t-5).
WINDOW = 6

# ABSOLUTE congestion thresholds (fraction of link capacity). A link is
# Critical when it is at/over 90% of capacity -- a genuine congestion event,
# not merely "the busiest 10% of an empty network".
CONGESTION_THRESHOLDS = (0.50, 0.70, 0.90)
CLASS_NAMES = ["Low", "Medium", "High", "Critical"]

# Predicted-class -> routing cost multiplier (graduated penalty).
COST_MULTIPLIER = {0: 1, 1: 2, 2: 5, 3: 10}

FEATURE_COLUMNS = [
    "u(t)", "u(t-1)", "u(t-2)", "u(t-3)", "u(t-4)", "u(t-5)",
    "rate", "avg", "peak", "trend", "std_dev", "ema", "ratio", "spike",
]


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------
def find_data_base(start=None):
    """Locate the directory that contains both 'topo/' and 'TM/'.

    Handles the common layouts (abilene-TM/, abilene-TM/abilene-TM/) without
    any hardcoded absolute path. Searches a few candidates then falls back to
    a shallow walk.
    """
    start = start or os.getcwd()
    candidates = [
        os.path.join(start, "abilene-TM", "abilene-TM"),
        os.path.join(start, "abilene-TM"),
        os.path.join(start, "..", "abilene-TM", "abilene-TM"),
        os.path.join(start, "..", "abilene-TM"),
    ]
    for c in candidates:
        if os.path.isdir(os.path.join(c, "topo")) and os.path.isdir(os.path.join(c, "TM")):
            return os.path.normpath(c)

    for root, dirs, _ in os.walk(start):
        if "topo" in dirs and "TM" in dirs:
            return os.path.normpath(root)
        # don't descend into huge irrelevant trees
        if root.count(os.sep) - start.count(os.sep) > 3:
            dirs[:] = []

    raise FileNotFoundError(
        "Could not locate the abilene-TM dataset (a folder containing both "
        "'topo' and 'TM'). Place it under the project directory."
    )


def topo_path(base=None):
    base = base or find_data_base()
    files = glob.glob(os.path.join(base, "topo", "*.xml"))
    if not files:
        raise FileNotFoundError(f"No topology XML found under {base}/topo")
    return files[0]


def tm_files(base=None, limit=MAX_TIMESTEPS):
    """Sorted list of traffic-matrix XML paths (chronological)."""
    base = base or find_data_base()
    files = sorted(glob.glob(os.path.join(base, "TM", "**", "*.xml"), recursive=True))
    return files[:limit] if limit else files


# ---------------------------------------------------------------------------
# Topology / traffic parsing
# ---------------------------------------------------------------------------
def build_graph(base=None):
    """Build a directed Abilene graph with capacity + IGP metric per edge.

    Directed (DiGraph) and IGP-metric weighted -- identical to what
    05_routing.ipynb routes on, so training and simulation share one topology.
    """
    root = ET.parse(topo_path(base)).getroot()
    G = nx.DiGraph()
    for link in root.findall(".//topology/links/link"):
        u = link.find("from").attrib["node"]
        v = link.find("to").attrib["node"]
        bw = float(link.find("bw").text)
        G.add_edge(u, v, capacity=bw, load=0.0, utilization=0.0,
                   metric=1.0, cost=1.0, history=[0.0] * (WINDOW - 1))
    for link in root.findall(".//igp/links/link"):
        u, v = link.attrib["id"].split(",")
        metric = float(link.find(".//metric").text)
        if G.has_edge(u, v):
            G[u][v]["metric"] = metric
            G[u][v]["cost"] = metric
    return G


def parse_traffic(file_path, scale=SCALE_FACTOR):
    """Parse one traffic-matrix XML into a list of (src, dst, demand) tuples."""
    root = ET.parse(file_path).getroot()
    traffic = []
    for src in root.iter("src"):
        s = src.attrib["id"].strip()
        for dst in src.findall("dst"):
            d = dst.attrib["id"].strip()
            demand = float(dst.text) * scale
            if demand > 0 and s != d:
                traffic.append((s, d, demand))
    return traffic


# ---------------------------------------------------------------------------
# Shared feature engineering + labelling
# ---------------------------------------------------------------------------
def make_features(current, history):
    """Build the 14-feature vector from current utilisation + 5-step history.

    `history` is [u(t-1), .., u(t-5)] (length WINDOW-1). Returns a list in
    FEATURE_COLUMNS order. This is the single source of truth shared by
    main.py and 05_routing.ipynb.
    """
    past = [current] + list(history)          # [u(t) .. u(t-5)], length WINDOW
    avg = float(np.mean(past))
    peak = float(np.max(past))
    std_dev = float(np.std(past))
    rate = current - history[0]
    trend = (current - past[-1]) / WINDOW

    alpha = 0.3
    ema = past[-1]
    for val in reversed(past[:-1]):
        ema = alpha * val + (1 - alpha) * ema

    ratio = current / (avg + 1e-6)
    spike = 1 if current > 1.5 * avg else 0
    return [*past, rate, avg, peak, trend, std_dev, ema, ratio, spike]


def congestion_label(utilization):
    """Map an absolute utilisation to a congestion class (0..3)."""
    lo, mid, hi = CONGESTION_THRESHOLDS
    if utilization < lo:
        return 0
    if utilization < mid:
        return 1
    if utilization < hi:
        return 2
    return 3
