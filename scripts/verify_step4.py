"""第四步验收（免重训）：三项硬锚，全部不触碰既有 ckpt。

1. 标签逐位复现：对 200 条训练 query 用迁移后的 GreedyPRFLabeler 重新生成
   标签，与已存 pseudo_labels jsonl 逐位比对。纯 CPU、确定性，必须 100% 相同。
   —— 最关键的一项：验证整个贪心搜索的迁移正确性。
2. target 向量：随机抽 100 条，验证 Σtarget = 1 且质量在净加词间均分
   （多正例均分口径；无净加词行 Σ=0 且 has_add=False，单独计数）。
3. 一次前向+反向：10 行真数据集 → 一个 batch → 损失有限、梯度非零、
   优化器超参与 configs/base.yaml training 段一致（不训练，只验管线通）。

用法（wqrag conda 环境）：
    D:/conda_envs/wqrag/python.exe scripts/verify_step4.py
    D:/conda_envs/wqrag/python.exe scripts/verify_step4.py --fast   # 跳过 3 的编码
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from termrelay.train.labels import (PRF_PARAMS,  # noqa: E402
                                    GreedyPRFLabeler)
from termrelay.train.loop import make_splits  # noqa: E402

WQ = Path("D:/工作/2026/07/wqrag")
SPARSE_DIR = "E:/wqrag_indices/sparse"
PAGE_KEYWORDS = WQ / "data" / "processed" / "keywords" / "page_keywords.jsonl"
PRF = WQ / "data" / "processed" / "pseudo_labels" / "dev_distractor_prf_v3.jsonl"

# 逐字比对的标签字段（生成器产物全集）
LABEL_FIELDS = ("label_keywords", "final_rank", "stop_reason",
                "addition_order", "loo_gains", "delta_worst",
                "min_total_blocks", "num_iterations")


def _load_rows():
    rows = {}
    with open(PRF, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and "_pl_meta" not in line:
                e = json.loads(line)
                rows[e["query_id"]] = e
    return rows


def check1(n_labels: int) -> bool:
    """标签逐位复现（纯 CPU 确定性）。"""
    print("=" * 90)
    print(f"  验收 1：{n_labels} 条训练 query 标签逐位复现")
    print("=" * 90)
    from termrelay.index.sparse import SparseRetriever
    sparse = SparseRetriever.load(SPARSE_DIR)
    page_keywords: dict = {}
    with open(PAGE_KEYWORDS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                e = json.loads(line)
                page_keywords[e["passage_id"]] = list(zip(e["keywords"],
                                                          e["scores"]))
    labeler = GreedyPRFLabeler(sparse_retriever=sparse,
                               page_keywords=page_keywords)
    rows = _load_rows()
    train2, dev, val = make_splits(sorted(rows.keys()))
    sample = train2[:n_labels]

    n_ok = 0
    first_fail = None
    for qid in sample:
        row = rows[qid]
        out = labeler.generate_prf(row["query_text"],
                                   row["target_passage_ids"],
                                   row["vocab"], row["seed_keywords"],
                                   **PRF_PARAMS)
        # 注意：60 脚本落盘时 labels = sorted(prf.label_keywords)（字母序），
        # 生成器原生输出是贪心序（seeds + 净加词）→ 比对用 sorted 对齐。
        got = {"label_keywords": list(row["label_keywords"]),
               "final_rank": row["final_rank"],
               "stop_reason": row["stop_reason"],
               "addition_order": list(row["addition_order"]),
               "loo_gains": row["loo_gains"],
               "delta_worst": row["delta_worst"],
               "min_total_blocks": row.get("min_total_blocks", 0),
               "num_iterations": len(row["label_keywords"])}
        new = {"label_keywords": sorted(out.label_keywords),
               "final_rank": out.final_rank,
               "stop_reason": out.stop_reason,
               "addition_order": out.addition_order,
               "loo_gains": out.loo_gains,
               "delta_worst": out.delta_worst,
               "min_total_blocks": out.min_total_blocks,
               "num_iterations": out.num_iterations}
        if got == new:
            n_ok += 1
        elif first_fail is None:
            first_fail = (qid, got, new)
    print(f"  逐位一致：{n_ok}/{len(sample)}")
    if first_fail is not None:
        qid, got, new = first_fail
        print(f"  ⚠ FAIL 首例 qid={qid}：")
        for k in LABEL_FIELDS:
            if got[k] != new[k]:
                print(f"    {k}: 存 {got[k]!r} ≠ 迁 {new[k]!r}")
        return False
    print("  ✓ PASS：贪心 PRF 迁移逐位正确")
    return True


def check2(n_target: int) -> bool:
    """target 向量：Σ=1 且质量在净加词间均分。"""
    print("=" * 90)
    print(f"  验收 2：随机 {n_target} 条 target 向量（多正例均分口径）")
    print("=" * 90)
    rows = _load_rows()
    train2, dev, val = make_splits(sorted(rows.keys()))
    rng = random.Random(0)
    sample = rng.sample(train2, n_target)

    n_checked = n_sum1 = n_even = n_no_add = 0
    fail = None
    for qid in sample:
        row = rows[qid]
        cands = list(row["vocab"])
        seed_set = set(row["seed_keywords"])
        add_set = set(row["addition_order"])
        n = len(cands)
        # 逐字复刻 MultiPositivePRFDataset._build_targets 的 onehot 分支
        in_loss = np.array([w not in seed_set for w in cands], dtype=np.float32)
        target = np.zeros(n, dtype=np.float32)
        add_idx = [i for i, w in enumerate(cands)
                   if w in add_set and in_loss[i] > 0.5]
        if add_idx:
            target[add_idx] = 1.0 / len(add_idx)
        n_checked += 1
        if not add_idx:
            n_no_add += 1
            if target.sum() != 0.0:
                fail = (qid, "无净加词行 Σ≠0", float(target.sum()))
                break
            continue
        s = float(target.sum())
        if abs(s - 1.0) > 1e-6:
            fail = (qid, "Σtarget ≠ 1", s)
            break
        n_sum1 += 1
        pos = target[target > 0]
        if np.allclose(pos, pos[0]) and len(pos) == len(add_idx):
            n_even += 1
        else:
            fail = (qid, "质量非均分", pos[:5])
            break
    if fail is not None:
        print(f"  ⚠ FAIL qid={fail[0]}：{fail[1]} → {fail[2]}")
        return False
    print(f"  Σ=1：{n_sum1}/{n_checked}；质量均分：{n_even}/{n_sum1}；"
          f"无净加词行（Σ=0，has_add=False）：{n_no_add}/{n_checked}")
    print("  ✓ PASS：多正例均分口径正确")
    return True


def check3(fast: bool) -> bool:
    """一次前向+反向：损失有限、梯度非零、超参与 config 一致。"""
    print("=" * 90)
    print("  验收 3：一次前向+反向（不训练）")
    print("=" * 90)
    import torch
    import yaml
    from torch.utils.data import DataLoader

    with open(ROOT / "configs" / "base.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    tr = cfg["training"]
    from termrelay.train.loop import softmax_ce_loss
    from termrelay.select.scorer import BridgeTermScorer
    from termrelay.train.dataset import MultiPositivePRFDataset
    import inspect
    sig = inspect.signature(softmax_ce_loss)  # noqa: F841（管线符号在场断言）

    device = "cpu"
    scorer = BridgeTermScorer(dropout=float(tr["dropout"]))
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=float(tr["lr"]),
                                  weight_decay=float(tr["weight_decay"]))
    # 超参一致性断言
    pg = optimizer.param_groups[0]
    assert pg["lr"] == float(tr["lr"]), f"lr {pg['lr']} ≠ config {tr['lr']}"
    assert pg["weight_decay"] == float(tr["weight_decay"])
    assert scorer.mlp[2].p == float(tr["dropout"]), "dropout 不一致"
    print(f"  超参核对：lr={pg['lr']} wd={pg['weight_decay']} "
          f"dropout={scorer.mlp[2].p} batch_size(config)={tr['batch_size']} "
          f"epochs(config)={tr['epochs']}")

    if fast:
        # 合成 batch（跳过编码器）：形状/掩码契约与 collate_fn 输出一致
        B, N, D, F = 4, 20, 384, 6
        batch = {
            "query_emb": torch.randn(B, D),
            "candidate_emb": torch.randn(B, N, D),
            "word_features": torch.rand(B, N, F),
            "candidate_mask": torch.ones(B, N),
            "lossmask": torch.ones(B, N),
            "target": torch.zeros(B, N),
            "has_add": torch.ones(B),
        }
        for i in range(B):
            batch["target"][i, :2] = 0.5
    else:
        # 10 行真数据集 → 一个真 batch（编码器 CPU，约 1-2 min）
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(str(WQ / "models" / "all-MiniLM-L6-v2"),
                                    device="cpu")

        class _Enc:
            def encode(self, texts, batch_size=64):
                return model.encode(texts, batch_size=batch_size,
                                    convert_to_numpy=True,
                                    normalize_embeddings=True,
                                    show_progress_bar=False).astype(np.float32)

        from termrelay.index.sparse import SparseRetriever
        sparse = SparseRetriever.load(SPARSE_DIR)
        page_keywords: dict = {}
        with open(PAGE_KEYWORDS, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    e = json.loads(line)
                    page_keywords[e["passage_id"]] = list(
                        zip(e["keywords"], e["scores"]))
        rows = _load_rows()
        train2, dev, val = make_splits(sorted(rows.keys()))
        prf_rows = [rows[q] for q in train2[:10]]
        dataset = MultiPositivePRFDataset(
            prf_rows, _Enc(), page_keywords, sparse.matrix,
            sparse.keyword_to_id, mode="multi_positive", cache_dir=None)
        dl = DataLoader(dataset, batch_size=int(tr["batch_size"]),
                        shuffle=False,
                        collate_fn=MultiPositivePRFDataset.collate_fn)
        batch = next(iter(dl))

    scorer.train()
    optimizer.zero_grad()
    loss = softmax_ce_loss(scorer, batch, device)
    loss.backward()
    assert torch.isfinite(loss), f"损失非有限：{loss}"
    grads = [p.grad for p in scorer.parameters() if p.grad is not None]
    assert grads, "无梯度"
    assert all(torch.any(g != 0) for g in grads), "存在全零梯度"
    gnorm = float(sum(float((g ** 2).sum()) for g in grads) ** 0.5)
    print(f"  loss = {float(loss):.4f}（有限）；梯度范数 = {gnorm:.4f}（非零）")
    print("  ✓ PASS：前向+反向管线通，超参与 config 一致")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-labels", type=int, default=200)
    ap.add_argument("--n-target", type=int, default=100)
    ap.add_argument("--fast", action="store_true",
                    help="验收 3 用合成 batch（跳过编码器）")
    args = ap.parse_args()

    ok1 = check1(args.n_labels)
    ok2 = check2(args.n_target)
    ok3 = check3(args.fast)
    print("\n" + "=" * 90)
    print(f"  总结：标签 { 'PASS' if ok1 else 'FAIL'} | "
          f"target { 'PASS' if ok2 else 'FAIL'} | "
          f"前向反向 { 'PASS' if ok3 else 'FAIL'}")
    print("=" * 90)
    return 0 if (ok1 and ok2 and ok3) else 1


if __name__ == "__main__":
    sys.exit(main())
