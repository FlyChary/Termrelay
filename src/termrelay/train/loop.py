"""训练循环 + checkpoint 选点。

NormConstants 随 checkpoint 保存，保证特征归一化可往返。

公共机制逐字迁自 64_train_cell4_clean.py（hotpot p39）/
77_train_xdata.py（exp50 家族）/ diag_exp77_step3_retrain.py（p77）：
- AdamW，恒定 lr 1e-3，wd 1e-5，dropout 0.1，batch 4，≤8 epoch
- 切分：val = seed42 90/10；train 侧再 seed7 切 10% 作 dev
  （checkpoint 选点专用，与 val 零交集）
- 选点 = dev 选择指标的 argmax（hotpot 家族 = dev All@5；
  xdata 家族 = sel All@10——指标由 scripts/train.py 的 eval_fn 注入）
- 主损失 = softmax CE × 多正例目标，lossmask & candidate_mask 双掩码，
  has_add 按行门控（无净加词行不进主损失）

不迁：判断头及其损失（梯度隔离，已确认废代码——jloss 只流 judge 参数，
删除不改变 scorer 的梯度；新 ckpt 不再有 judge_state）。

新增（step 4 目标状态）：ckpt 写入 ``norm_constants``。此后
from_checkpoint 严格从 ckpt 读常数，legacy_norm 成死路径
（论文声明「唯一 query 拟合常数只用训练 query 估计」的机制保证）。
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from termrelay.select.features import NormConstants
from termrelay.select.scorer import BridgeTermScorer
from termrelay.train.dataset import MultiPositivePRFDataset


def set_train_rng(seed: int) -> None:
    """仅训练侧 RNG（数据切分固定 42/7，不随种子变）。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_splits(query_ids: List[str], dev_seed: int = 7,
                dev_frac: float = 0.10) -> tuple:
    """val（seed42 前 90% 为原 train）→ 原 train 内 seed7 切 10% 作 dev。

    返回 (train2, dev, val)。逐字同 64:102-117 / diag_exp77 retrain。
    """
    rng = random.Random(42)
    qids = sorted(query_ids)
    rng.shuffle(qids)
    n_train = int(len(qids) * 0.9)
    train_orig, val = qids[:n_train], qids[n_train:]
    rng2 = random.Random(dev_seed)
    tr = sorted(train_orig)
    rng2.shuffle(tr)
    n_dev = int(len(tr) * dev_frac)
    dev, train2 = tr[:n_dev], tr[n_dev:]
    assert not (set(dev) & set(val)) and not (set(train2) & set(val)) \
        and not (set(dev) & set(train2)), "切分交集非空"
    return train2, dev, val


def softmax_ce_loss(scorer: BridgeTermScorer, batch: Dict[str, torch.Tensor],
                    device: str) -> torch.Tensor:
    """一个 batch 的主损失（旧手动循环逐字，判断头项已删）。

    softmax CE × 多正例目标：valid = lossmask & candidate_mask 双掩码 →
    masked log_softmax → -(target·logp).sum(1) → has_add 门控均值。
    """
    qe = batch["query_emb"].to(device)
    logits = scorer(qe, batch["candidate_emb"].to(device),
                    batch["word_features"].to(device))
    valid = ((batch["lossmask"] > 0.5)
             & (batch["candidate_mask"] > 0.5)).to(device)
    neg_inf = torch.finfo(torch.float32).min
    masked = logits.masked_fill(~valid, neg_inf)
    logp = torch.log_softmax(masked, dim=1)
    per_row = -(batch["target"].to(device) * logp).sum(1)
    gate = batch["has_add"].to(device)
    return (per_row * gate).sum() / gate.sum().clamp(min=1.0)


def train_seed(seed: int, n_epochs: int, train_idx: List[int],
               dataset: MultiPositivePRFDataset,
               eval_fn: Callable[[BridgeTermScorer], Dict[str, float]],
               norm_constants: NormConstants,
               ckpt_dir: "str | Path", metrics_path: "str | Path",
               device: str, lr: float = 1e-3, weight_decay: float = 1e-5,
               batch_size: int = 4, dropout: float = 0.1,
               emb_dim: int = 384, hidden=(256, 64)) -> dict:
    """训练一个种子：≤n_epochs 个 epoch，每 epoch 存 ckpt + eval_fn 选点指标。

    Parameters
    ----------
    eval_fn : callable
        scorer → dict（至少含选择指标，如 dev_all / sel_all10）。
        数据集专属的 judge-off 全推理路径 eval 由 scripts/train.py 注入。
    norm_constants : NormConstants
        写进每个 ckpt 的常数（训练用哪组，部署就读哪组）。
    metrics_path : path
        每 epoch 一行 JSON（选点用）。

    Returns
    -------
    dict
        {"epochs": [rec, ...]}。
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    scorer = BridgeTermScorer(emb_dim=emb_dim, n_feats=6, hidden=hidden,
                              dropout=dropout)
    scorer.norm_constants = norm_constants
    scorer.to(device)
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_dl = DataLoader(Subset(dataset, train_idx), batch_size=batch_size,
                          shuffle=True, generator=gen,
                          collate_fn=MultiPositivePRFDataset.collate_fn,
                          num_workers=0)
    hist_f = open(metrics_path, "w", encoding="utf-8")
    history: dict = {"epochs": []}
    for epoch in range(1, n_epochs + 1):
        scorer.train()
        t0 = time.time()
        tot_loss = tot_n = 0
        for batch in train_dl:
            optimizer.zero_grad()
            loss = softmax_ce_loss(scorer, batch, device)
            loss.backward()
            optimizer.step()
            nv = batch["candidate_mask"].sum().item()
            tot_loss += loss.item() * nv
            tot_n += nv
        rec = {"epoch": epoch, "seed": seed,
               "train_loss": tot_loss / max(tot_n, 1)}
        # 选点 eval（judge-off 全推理路径，由调用方注入）
        rec.update(eval_fn(scorer))
        torch.save({"epoch": epoch, "seed": seed,
                    "scorer_state": scorer.state_dict(),
                    "norm_constants": norm_constants.to_dict(),
                    "metrics": rec},
                   str(ckpt_dir / f"ep{epoch}.pt"))
        hist_f.write(json.dumps(rec) + "\n")
        hist_f.flush()
        history["epochs"].append(rec)
        print(f"  s{seed} ep{epoch}/{n_epochs} — loss {rec['train_loss']:.4f}"
              + "".join(f" — {k} {v:.2f}" for k, v in rec.items()
                        if k not in ("epoch", "seed", "train_loss"))
              + f" — {time.time() - t0:.0f}s", flush=True)
    hist_f.close()
    return history


def selected_epoch(metrics_path: "str | Path", metric: str) -> int:
    """argmax 选点（hotpot 家族 metric="dev_all"，xdata 家族 "sel_all10"）。"""
    recs = [json.loads(l) for l in
            open(metrics_path, encoding="utf-8") if l.strip()]
    return int(max(recs, key=lambda r: r[metric])["epoch"])
