"""训练数据集：多正例目标（1/|Y_q|）。

合并迁自 wqrag/training/dataset_prf.py + dataset_prf_p2.py +
dataset_prf_p3.py 三层继承链的在产路径：

- 行单元 = QUERY（一行一 query；候选 = 该行 round-1 签名并集词表 vocab）；
- 六维词特征 inline 计算（与 eval 同一 FeatureContext 实现 = 一致性 by
  construction；成本秒级，不另设 cache——content-hash 盘缓存已覆盖
  候选/标签/HN 的大头）；
- target：多正例均分 ``target[add_idx] = 1/len(add_idx)``，其余严格 0。
  ⚠ 旧代码 ``mode="onehot"`` 是**命名误导**，行为就是多正例均分；
  新代码改名 ``mode="multi_positive"``，**行为逐字不变**。
- seeds mask（exclude_seeds）：seeds 出损失分母（推理侧词表 =
  seeds ∪ 非种子 top-k 与之配套）；
- 无净加词的行（solved_by_seeds 等）对主损失无信号 → has_add=0，
  训练侧按行门控跳过主损失。

不迁（已确认废代码/实验臂）：query_features + judge 标签（判断头已弃）、
loo / binary 两个 mode（非锚点路径的实验臂）。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from termrelay.select.features import (WORD_FEATURE_DIM, FeatureContext,
                                       NormConstants)

CACHE_VERSION_PRF = "prf_v1"

# exp90 变体 W1：按 exp89 类型净收益加权（bridge 每词 net 3.3× shared）。
# 贪心标签里的词额外 ×1.5（被搜索验证过）。evidence-only 理论上不进 A∩V，
# 给 1.0 仅防御。
W1_BASE_W: Dict[str, float] = {"bridge": 3.3, "shared": 1.0,
                               "self-fb": 1.0, "evidence-only": 1.0}


class MultiPositivePRFDataset(Dataset):
    """PRF 标签多正例训练数据集（query 行）。

    Parameters
    ----------
    prf_rows : list[dict]
        PRF 标签文件（v3）逐行解析：query_id / query_text /
        target_passage_ids / vocab / label_keywords / round1_pages /
        seed_keywords / addition_order / loo_gains。
    sbert_encoder
        ``encode(list[str], batch_size=...) -> np.ndarray``（L2 归一化）。
    page_keywords : dict
        passage_id → [(keyword, keybert_score)]（hard-neg 定义用）。
    sparse_matrix : scipy CSR
        sparse.matrix——idf 重建输入（FeatureContext）。
    kw_to_id : dict
        sparse.keyword_to_id。
    mode : str
        只接受 "multi_positive"（旧 "onehot"，行为逐字同）。
    consts : NormConstants
        特征归一化常数（训练哪组常数就用哪组；与部署侧同源）。
    cache_dir : Path, optional
        候选/标签/HN 的 content-hash 盘缓存目录。
    weight_spec : str
        目标权重方案。"baseline"（默认）= 现有均分（逐字不变）；
        "w1"/"w2" = exp90 加权软标签，正例集扩到
        ``Y' = (addition_order ∪ A档词) ∩ vocab ∖ seeds``：
          - w1：w(t)=base_w[type]·(1.5 if t∈addition_order else 1.0)
          - w2：w(t)=log(1+max(0,best_Δ(t)))
        每行在 Y' 内归一化 Σ=1。
    a_weights : dict, optional
        ``query_id → {term → {"type","best_delta","tier"}}``（exp90 sidecar）。
        仅 weight_spec∈("w1","w2") 需要；缺失/为 None 时该 query 用 baseline。
    """

    def __init__(
        self,
        prf_rows: List[dict],
        sbert_encoder,
        page_keywords: Dict[str, List],
        sparse_matrix,
        kw_to_id: Dict[str, int],
        mode: str = "multi_positive",
        consts: Optional[NormConstants] = None,
        cache_dir=None,
        weight_spec: str = "baseline",
        a_weights: Optional[Dict[str, dict]] = None,
    ) -> None:
        if mode in ("onehot",):
            mode = "multi_positive"   # 旧名兼容（命名误导，行为同一）
        if mode != "multi_positive":
            raise SystemExit(
                f"FATAL: mode 只支持 multi_positive（loo/binary 实验臂不迁），"
                f"收到 {mode!r}")
        if weight_spec not in ("baseline", "w1", "w2"):
            raise SystemExit(
                f"FATAL: weight_spec 只支持 baseline/w1/w2，收到 {weight_spec!r}")
        self.weight_spec = weight_spec
        self.a_weights = a_weights or {}
        self.mode = mode
        self.rows = prf_rows
        self.encoder = sbert_encoder
        self.page_keywords = page_keywords or {}
        self._check_v3()

        if cache_dir is not None:
            cache_dir = Path(cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            self.cache_path = cache_dir / (
                f"prf_candidates_{self._cache_key(prf_rows)}.jsonl")
        else:
            self.cache_path = None

        if self.cache_path is not None and self.cache_path.exists():
            print(f"[PRFDataset] Loading from cache: {self.cache_path}")
            self._load_from_cache()
        else:
            print(f"[PRFDataset] Building {len(self.rows)} query rows ...")
            self._build_and_cache()

        self.query_texts = [r["query_text"] for r in self.rows]
        print(f"[PRFDataset] Precomputing {len(self.query_texts)} query "
              f"embeddings (batch_size=512) ...")
        self.query_embeddings = self.encoder.encode(self.query_texts,
                                                    batch_size=512)
        print("[PRFDataset] Query embeddings done.")
        self._precompute_candidate_embeddings()

        # 六维词特征 inline（与 eval 同一实现；常数随 consts 对象走）
        self._fctx = FeatureContext(sparse_matrix, page_keywords, kw_to_id,
                                    consts)
        print(f"[PRFDataset] Computing word features for "
              f"{len(self.rows)} rows ...")
        self.word_feats: List[np.ndarray] = []
        for i, r in enumerate(self.rows):
            self.word_feats.append(self._fctx.word_features(
                self.candidates[i], r["round1_pages"],
                self.query_embeddings[i], self._kw_to_emb))

        self._build_targets()

    # ------------------------------------------------------------------
    # v3 字段校验（逐字同 _check_v3）
    # ------------------------------------------------------------------
    def _check_v3(self) -> None:
        miss = sum(1 for r in self.rows if "loo_gains" not in r
                   or "addition_order" not in r or "seed_keywords" not in r)
        if miss:
            raise SystemExit(
                f"FATAL: {miss}/{len(self.rows)} 行缺 v3 字段——需要 v3 标签："
                "python scripts/60_generate_prf_labels.py --config warmstart_prf_p2 "
                "--output data/processed/pseudo_labels/dev_distractor_prf_v3.jsonl")

    # ------------------------------------------------------------------
    # 候选/标签/HN + content-hash 缓存（逐字同 Phase 1）
    # ------------------------------------------------------------------
    @staticmethod
    def _cache_key(rows: List[dict]) -> str:
        """Content hash: per-row sorted vocab + sorted labels (+ row count)."""
        content = hashlib.md5()
        for r in rows:
            content.update(("V:" + ",".join(sorted(r["vocab"]))).encode())
            content.update(("L:" + ",".join(sorted(r["label_keywords"]))).encode())
        return hashlib.md5(
            f"{CACHE_VERSION_PRF}_{len(rows)}_{content.hexdigest()}".encode()
        ).hexdigest()[:8]

    def _build_and_cache(self) -> None:
        self.candidates: List[List[str]] = []
        self.labels: List[List[float]] = []
        self.hard_neg_masks: List[List[bool]] = []
        n_hn_total = 0
        cache_entries = []
        for r in tqdm(self.rows, desc="Building rows", mininterval=0.5):
            cands = list(r["vocab"])
            label_set = set(r["label_keywords"])
            labels = [1.0 if w in label_set else 0.0 for w in cands]
            sig_union: set[str] = set()
            for t in r["target_passage_ids"]:
                sig_union |= {kw for kw, _ in self.page_keywords.get(t, [])}
            hard_neg_mask = [w in sig_union and lab == 0.0
                             for w, lab in zip(cands, labels)]
            n_hn_total += sum(hard_neg_mask)
            self.candidates.append(cands)
            self.labels.append(labels)
            self.hard_neg_masks.append(hard_neg_mask)
            cache_entries.append({
                "vocab": cands, "labels": labels,
                "hard_neg_mask": hard_neg_mask,
                "label_keywords": r["label_keywords"],
            })
        print(f"[PRFDataset] hard negs: {n_hn_total} total, "
              f"{n_hn_total / max(len(self.rows), 1):.1f}/query")
        if self.cache_path is not None:
            with open(self.cache_path, "w", encoding="utf-8") as f:
                for e in cache_entries:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")

    def _load_from_cache(self) -> None:
        self.candidates, self.labels, self.hard_neg_masks = [], [], []
        with open(self.cache_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                e = json.loads(line)
                self.candidates.append(e["vocab"])
                self.labels.append(e["labels"])
                self.hard_neg_masks.append(e["hard_neg_mask"])
        if len(self.candidates) != len(self.rows):
            raise RuntimeError(
                f"cache row count {len(self.candidates)} != PL rows "
                f"{len(self.rows)} — cache key collision?")

    def _precompute_candidate_embeddings(self) -> None:
        all_kw: set[str] = set()
        for cands in self.candidates:
            all_kw.update(cands)
        kw_list = list(all_kw)
        print(f"[PRFDataset] Precomputing {len(kw_list)} candidate "
              f"keyword embeddings ...")
        embs = self.encoder.encode(kw_list, batch_size=4096)
        self._kw_to_emb = {kw: emb for kw, emb in zip(kw_list, embs)}

    # ------------------------------------------------------------------
    # 多正例目标（旧 mode="onehot" 分支逐字）
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # 目标构建（baseline 逐字；w1/w2 = exp90 加权软标签）
    # ------------------------------------------------------------------
    @staticmethod
    def _term_weight(spec: str, w: str, add_set: set,
                     info: dict) -> float:
        """exp90 单条正例权。spec∈{w1,w2}；info = sidecar 该词 {type,best_delta}。"""
        if spec == "w1":
            base = W1_BASE_W.get(info.get("type", "evidence-only"), 1.0)
            return base * (1.5 if w in add_set else 1.0)
        # w2：按实测抬升幅度（exp88 best_Δ；median ~135、max ~8e4 → log 压缩）
        delta = max(0.0, float(info.get("best_delta", 0.0)))
        return float(np.log1p(delta))

    @staticmethod
    def _baseline_target(cands: List[str], add_set: set,
                         in_loss: np.ndarray) -> Tuple[np.ndarray, int, bool]:
        """净加词均分（现有行为逐字）。返回 (target, n_pos, has_signal)。"""
        target = np.zeros(len(cands), dtype=np.float32)
        add_idx = [i for i, w in enumerate(cands)
                   if w in add_set and in_loss[i] > 0.5]
        if add_idx:
            target[add_idx] = 1.0 / len(add_idx)
        return target, len(add_idx), len(add_set) > 0

    def _row_target(self, r: dict, cands: List[str],
                    in_loss: np.ndarray) -> Tuple[np.ndarray, int, bool]:
        """单行目标。返回 (target, n_pos, has_signal)。

        baseline：净加词均分（逐字同旧，n_pos=len(add∖seeds)、has_signal=len(add)>0）。
        w1/w2：正例集 Y' = (addition_order ∪ A档词) ∩ vocab ∖ seeds，
        每词按 _term_weight 计权、行内归一化 Σ=1；无正例/Σw=0 → 无信号。
        sidecar 无该 query → 回退 baseline（绝不静默丢贪心词）。
        """
        add_set = set(r["addition_order"])
        if self.weight_spec == "baseline":
            return self._baseline_target(cands, add_set, in_loss)

        aw = self.a_weights.get(r.get("query_id", ""))
        if not aw:                       # sidecar 无此 query → baseline 回退
            return self._baseline_target(cands, add_set, in_loss)

        idx, wts = [], []
        for i, w in enumerate(cands):
            if in_loss[i] <= 0.5:
                continue                        # seed → 出损失分母
            if w not in add_set and aw.get(w, {}).get("tier") != "A":
                continue                        # 既非贪心、非 A → 负例
            info = aw.get(w)
            if info is None:                    # 防御：sidecar 缺该词（生产不应发生）
                continue
            wt = self._term_weight(self.weight_spec, w, add_set, info)
            if wt > 0.0:
                idx.append(i)
                wts.append(wt)
        if not idx:
            return (np.zeros(len(cands), dtype=np.float32), 0, False)
        s = sum(wts)
        if s > 0.0:
            target = np.zeros(len(cands), dtype=np.float32)
            for i, wt in zip(idx, wts):
                target[i] = wt / s
            return target, len(idx), True
        return (np.zeros(len(cands), dtype=np.float32), 0, False)   # w2 Σw=0

    def _build_targets(self) -> None:
        self.targets: List[np.ndarray] = []       # (N,) 多正例目标（baseline 均分）
        self.lossmasks: List[np.ndarray] = []     # (N,) 进损失分母的候选
        self.is_seeds: List[np.ndarray] = []      # (N,) seed 标记
        self.has_adds: List[bool] = []            # 有正例（主损失门控）
        entropies, max_masses, ysizes = [], [], []
        n_skip_w2 = 0
        for r, cands in zip(self.rows, self.candidates):
            n = len(cands)
            seed_set = set(r["seed_keywords"])
            is_seed = np.array([w in seed_set for w in cands], dtype=np.float32)
            # exclude_seeds=True 逐字保留（锚点路径恒 True）：seeds 出损失分母
            in_loss = np.ones(n, dtype=np.float32)
            in_loss[is_seed > 0.5] = 0.0
            target, n_pos, has_signal = self._row_target(r, cands, in_loss)
            if self.weight_spec != "baseline" and n_pos == 0:
                n_skip_w2 += 1                   # 无 A∩V 且无贪心（或 w2 Σw=0）
            self.targets.append(target)
            self.lossmasks.append(in_loss)
            self.is_seeds.append(is_seed)
            self.has_adds.append(has_signal)
            if has_signal:
                ysizes.append(n_pos)
                nz = target[target > 0.0]
                entropies.append(float(-np.sum(nz * np.log(nz + 1e-30))))
                max_masses.append(float(nz.max()))
        n_no_add = sum(1 for h in self.has_adds if not h)
        print(f"[PRFDataset] mode={self.mode} weight_spec={self.weight_spec} "
              f"exclude_seeds=True")
        print(f"[PRFDataset] 无正例行（主损失跳过）: {n_no_add}/{len(self.rows)}")
        if self.weight_spec != "baseline":
            mean_ys = float(np.mean(ysizes)) if ysizes else 0.0
            print(f"[PRFDataset] 有正例行 mean |Y'| = {mean_ys:.2f} "
                  f"（baseline 对照 = 均分净加词 ~1.76/行）")
            print(f"[PRFDataset] 无 sidecar/Σw=0 跳过: {n_skip_w2} 行")
        if entropies:
            print(f"[PRFDataset] 目标分布熵（nats）: mean {np.mean(entropies):.3f} "
                  f"min {np.min(entropies):.3f} | 最大目标质量 mean "
                  f"{np.mean(max_masses):.3f}")

    # ------------------------------------------------------------------
    # Dataset 协议
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.rows[idx]
        return {
            "query_id": r["query_id"],
            "query_text": r["query_text"],
            "query_emb": self.query_embeddings[idx],
            "candidate_keywords": self.candidates[idx],
            "candidate_embeddings": np.array([
                self._kw_to_emb.get(kw, np.zeros(384, dtype=np.float32))
                for kw in self.candidates[idx]
            ], dtype=np.float32),
            "labels": self.labels[idx],
            "hard_neg_mask": self.hard_neg_masks[idx],
            "target_passage_id": "|".join(r["target_passage_ids"]),
            "label_keywords": r["label_keywords"],
            "word_features": self.word_feats[idx],
            "target": self.targets[idx],
            "lossmask": self.lossmasks[idx],
            "is_seed": self.is_seeds[idx],
            "has_add": self.has_adds[idx],
        }

    @staticmethod
    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """padding 契约逐字同旧三层 collate 的合并。"""
        max_n = max(len(item["candidate_keywords"]) for item in batch)
        query_embs = torch.from_numpy(
            np.array([item["query_emb"] for item in batch]))
        D = batch[0]["candidate_embeddings"].shape[1]
        B = len(batch)
        cand_embs = torch.zeros(B, max_n, D, dtype=torch.float32)
        label_tensor = torch.zeros(B, max_n, dtype=torch.float32)
        hard_neg_tensor = torch.zeros(B, max_n, dtype=torch.float32)
        candidate_mask = torch.zeros(B, max_n, dtype=torch.float32)
        wf = torch.zeros(B, max_n, WORD_FEATURE_DIM, dtype=torch.float32)
        target = torch.zeros(B, max_n, dtype=torch.float32)
        lossmask = torch.zeros(B, max_n, dtype=torch.float32)
        is_seed = torch.zeros(B, max_n, dtype=torch.float32)
        for i, item in enumerate(batch):
            n = len(item["labels"])
            cand_embs[i, :n, :] = torch.from_numpy(item["candidate_embeddings"])
            label_tensor[i, :n] = torch.tensor(item["labels"], dtype=torch.float32)
            candidate_mask[i, :n] = 1.0
            hn = item["hard_neg_mask"]
            hard_neg_tensor[i, :len(hn)] = torch.tensor(
                [1.0 if x else 0.0 for x in hn], dtype=torch.float32)
            wf[i, :n] = torch.from_numpy(item["word_features"])
            target[i, :n] = torch.from_numpy(item["target"])
            lossmask[i, :n] = torch.from_numpy(item["lossmask"])
            is_seed[i, :n] = torch.from_numpy(item["is_seed"])
        return {
            "query_emb": query_embs,
            "candidate_emb": cand_embs,
            "labels": label_tensor,
            "hard_neg_mask": hard_neg_tensor,
            "candidate_mask": candidate_mask,
            "candidate_keywords": [item["candidate_keywords"] for item in batch],
            "label_keywords": [item["label_keywords"] for item in batch],
            "word_features": wf,
            "target": target,
            "lossmask": lossmask,
            "is_seed": is_seed,
            "has_add": torch.tensor(
                [1.0 if item["has_add"] else 0.0 for item in batch]),
        }
