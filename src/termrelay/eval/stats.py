"""统计检验：paired bootstrap、逐 seed 交互分析。

逐字迁自 diag_exp78_page_matched_interaction.py 的 bootstrap_seed / m0 / s0。

协议（论文 Table 4 口径）：
- query-level paired bootstrap：2,000 次、按 query id 有放回重抽、
  每次重算四格 All@K 与 difference-in-differences
  ``I = y11 − y10 − y01 + y00``，取 95% percentile 区间；
- 四格列序固定 CELLS = (00, 01, 10, 11)
  （A off B off / A off B on / A on B off / A on B on）；
- 交互**逐 run（逐 seed）计算再平均**（mean±std，ddof=0），
  不从四格 SD 传播；
- rng = np.random.default_rng(20260819)——与旧实验同一随机流，
  保证存量锚（exp78 2Wiki I = 8.7±0.1 等）逐位复现。
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

CELLS = ("00", "01", "10", "11")   # (A off B off, A off B on, A on B off, A on B on)
N_BOOT = 2000
BOOT_SEED = 20260819


def mean0(xs: Sequence[float]) -> float:
    """均值（旧 m0 逐字）。"""
    return float(np.mean(xs))


def std0(xs: Sequence[float]) -> float:
    """标准差 ddof=0（旧 s0 逐字）。"""
    return float(np.std(xs))


def mean_pm(xs: Sequence[float], nd: int = 1) -> str:
    """mean±std 打印（旧 pm 逐字，位数参数化）。"""
    return f"{mean0(xs):.{nd}f}±{std0(xs):.{nd}f}"


def interaction(cell_means: Sequence[float]) -> float:
    """difference-in-differences：I = y11 − y10 − y01 + y00（列序 = CELLS）。"""
    return cell_means[3] - cell_means[2] - cell_means[1] + cell_means[0]


def paired_bootstrap(hits: np.ndarray, n_boot: int = N_BOOT,
                     seed: int = BOOT_SEED) -> Dict[str, object]:
    """query-level paired bootstrap（旧 bootstrap_seed 逐字）。

    Parameters
    ----------
    hits : np.ndarray
        (n, 4) 0/1 命中矩阵，列序 = CELLS，行序 = query 顺序（各格对齐）。
    n_boot : int
        重抽次数（2,000）。
    seed : int
        rng 种子（20260819，与旧实验同流）。

    Returns
    -------
    dict
        cells：四格点估计（%）；I：交互点估计；
        cell_ci：四格 95% percentile 区间；I_ci：交互 95% 区间。
    """
    hits = np.asarray(hits, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = hits.shape[0]
    I_b = np.empty(n_boot, dtype=np.float64)
    cell_b = np.empty((n_boot, 4), dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        y = hits[idx].mean(axis=0) * 100.0
        cell_b[b] = y
        I_b[b] = y[3] - y[2] - y[1] + y[0]
    cell_ci = [(float(np.percentile(cell_b[:, c], 2.5)),
                float(np.percentile(cell_b[:, c], 97.5))) for c in range(4)]
    I_ci = (float(np.percentile(I_b, 2.5)), float(np.percentile(I_b, 97.5)))
    y_point = hits.mean(axis=0) * 100.0
    return {"cells": [float(v) for v in y_point],
            "I": interaction(y_point),
            "cell_ci": cell_ci,
            "I_ci": I_ci}


def paired_diff_ci(hits_a, hits_b, n_boot: int = N_BOOT,
                   seed: int = BOOT_SEED) -> Dict[str, float]:
    """query 级配对 bootstrap：Δ = A − B 的点估计与 95% CI。

    与 paired_bootstrap 同一套原语（default_rng(seed)、integers 重抽、
    每次重算统计量、2.5/97.5 percentile）。hits_a / hits_b 逐 query 对齐。
    """
    a = np.asarray(hits_a, dtype=np.float64)
    b = np.asarray(hits_b, dtype=np.float64)
    assert len(a) == len(b), "配对长度不一致"
    rng = np.random.default_rng(seed)
    n = len(a)
    d_boot = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        d_boot[i] = (a[idx] - b[idx]).mean() * 100.0
    return {"delta": float((a - b).mean()) * 100.0,
            "lo": float(np.percentile(d_boot, 2.5)),
            "hi": float(np.percentile(d_boot, 97.5))}


def interaction_summary(per_seed_hits: Dict[int, np.ndarray],
                        n_boot: int = N_BOOT,
                        seed: int = BOOT_SEED) -> Dict[str, object]:
    """逐 seed bootstrap 后汇总：交互逐 run 计算再平均（不传播四格 SD）。

    Parameters
    ----------
    per_seed_hits : dict
        seed → (n, 4) 命中矩阵（同一 seed 内四格 query 对齐）。

    Returns
    -------
    dict
        per_seed：seed → {cells, I, cell_ci, I_ci}；
        I_mean / I_std：逐 seed 点估计的 mean / std(ddof=0)；
        I_summary：``mean±std`` 字符串。
    """
    per_seed = {s: paired_bootstrap(h, n_boot=n_boot, seed=seed)
                for s, h in per_seed_hits.items()}
    Is = [per_seed[s]["I"] for s in sorted(per_seed)]
    return {"per_seed": per_seed,
            "I_mean": mean0(Is),
            "I_std": std0(Is),
            "I_summary": mean_pm(Is)}
