"""Large networks of simulated cells by population: pools of recorded cells, random connectivity.

A population has n nodes and a pool of recorded cells; each cell stands behind the same number of nodes (g), and every
node is its own simulation (its own sampler noise, history and inputs), so nodes of one cell are like cells of one
type. The simulator shares each cell's memory among its nodes (SimStepper's cells), which is what lets a network of
~1000-2000 nodes fit on one GPU.

Connections between populations are drawn at random: each pair (pre, post) independently with probability p, or a
fixed number k of inputs per post node; no node connects to itself. Weights (peak conductance, nS) are lognormal with
the given mean and coefficient of variation; delays are uniform in [lo, hi] ms, never under one patch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from patchfm.network.cells import CellSet, load_cells


@dataclass
class Built:
    names: list[str]              # population names
    pop: np.ndarray               # [N] population index of each node
    cell: np.ndarray              # [N] pool row of each node
    pool: CellSet                 # m recorded cells
    pool_pop: np.ndarray          # [m] population index of each pool cell
    arrays: dict                  # connections: pre, post, receptor, weight_nS, delay_ms
    group: int                    # nodes per cell

    @property
    def n(self) -> int:
        return len(self.pop)

    def nodes(self, name: str) -> np.ndarray:
        return np.flatnonzero(self.pop == self.names.index(name))


def lognormal(rng: np.random.Generator, mean: float, cv: float, size: int) -> np.ndarray:
    if cv <= 0:
        return np.full(size, float(mean))
    s2 = np.log1p(cv * cv)
    return rng.lognormal(np.log(mean) - s2 / 2, np.sqrt(s2), size)


def draw_connections(rng: np.random.Generator, pre_nodes: np.ndarray, post_nodes: np.ndarray, rule: dict,
                     min_delay_ms: float) -> dict:
    """Random connections from pre_nodes to post_nodes by a rule: p or k, receptor, weight_nS, weight_cv, delay_ms
    (a value or [lo, hi])."""
    same = set(pre_nodes.tolist()) & set(post_nodes.tolist())
    if "k" in rule:
        k = int(rule["k"])
        pre, post = [], []
        for j in post_nodes:
            cand = pre_nodes[pre_nodes != j] if j in same else pre_nodes
            if k > len(cand):
                raise ValueError(f"k = {k} inputs but only {len(cand)} candidates")
            pre.append(rng.choice(cand, k, replace=False)), post.append(np.full(k, j))
        pre, post = np.concatenate(pre), np.concatenate(post)
    else:
        mask = rng.random((len(pre_nodes), len(post_nodes))) < float(rule["p"])
        if same:
            mask &= pre_nodes[:, None] != post_nodes[None, :]
        a, b = np.nonzero(mask)
        pre, post = pre_nodes[a], post_nodes[b]
    c = len(pre)
    d = rule.get("delay_ms", 1.5)
    lo, hi = (float(d), float(d)) if np.ndim(d) == 0 else map(float, d)
    delay = rng.uniform(lo, hi, c) if hi > lo else np.full(c, lo)
    return dict(pre=pre, post=post, receptor=np.full(c, rule["receptor"], dtype=object),
                weight_nS=lognormal(rng, float(rule["weight_nS"]), float(rule.get("weight_cv", 0.0)), c),
                delay_ms=np.maximum(delay, min_delay_ms))


def build(store, cfg: dict, seed: int = 0, patch_ms: float = 1.28, stimuli: pd.DataFrame | None = None,
          log=print) -> Built:
    """cfg: populations {name: {n, cells, pick}} and connections [{pre, post, p | k, receptor, weight_nS, weight_cv,
    delay_ms}]. Every population must have the same number of nodes per cell."""
    pops = cfg["populations"]
    names = list(pops)
    groups = {nm: pops[nm]["n"] // pops[nm]["cells"] for nm in names}
    for nm in names:
        if groups[nm] * pops[nm]["cells"] != pops[nm]["n"]:
            raise ValueError(f"population {nm}: {pops[nm]['n']} nodes do not split evenly over {pops[nm]['cells']} cells")
    if len(set(groups.values())) != 1:
        raise ValueError(f"every population needs the same nodes per cell, got {groups}")
    g = groups[names[0]]
    picks, pool_pop = [], []
    for i, nm in enumerate(names):
        picks += [dict(pops[nm].get("pick", {}))] * pops[nm]["cells"]
        pool_pop += [i] * pops[nm]["cells"]
    log(f"loading {len(picks)} recorded cells ...")
    pool = load_cells(store, picks, k=int(cfg.get("support", 8)), seed=seed, ref_current_pA=cfg.get("ref_current_pA"),
                      stimuli=stimuli)
    pool.table.insert(0, "population", [names[i] for i in pool_pop])
    pop, cell = [], []
    start = 0
    for i, nm in enumerate(names):
        m = pops[nm]["cells"]
        pop.append(np.full(pops[nm]["n"], i))
        cell.append(start + np.repeat(np.arange(m), g))
        start += m
    pop, cell = np.concatenate(pop), np.concatenate(cell)
    rng = np.random.default_rng(seed + 1)
    parts = []
    for rule in cfg.get("connections", []) or []:
        parts.append(draw_connections(rng, np.flatnonzero(pop == names.index(rule["pre"])),
                                      np.flatnonzero(pop == names.index(rule["post"])), rule, patch_ms))
        log(f"  {rule['pre']} -> {rule['post']} {rule['receptor']}: {len(parts[-1]['pre'])} connections")
    keys = ("pre", "post", "receptor", "weight_nS", "delay_ms")
    arrays = {k: np.concatenate([q[k] for q in parts]) if parts else np.zeros(0) for k in keys}
    return Built(names, pop, cell, pool, np.array(pool_pop), arrays, g)
