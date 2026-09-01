"""exp90 step 2 —— 重训 W1 / W2（加权软标签，MuSiQue，3 种子 × ≤8 epoch）。

薄接线：复用 scripts/train.py 的模块级函数（load_prf_rows / load_page_keywords /
build_eval_fixture / eval_xdata / dense_batch_cache）+ loop 的 make_splits /
set_train_rng / train_seed / selected_epoch。唯一差别 = 给
MultiPositivePRFDataset 注入 weight_spec + a_weights（exp90 sidecar）。

基线**不训**（用存量 checkpoints/warmstart_exp50_musique，见 exp90_eval_fulldev）。
选点 = train 侧 seed-7 切 10% dev 的 argmax sel_all10（与 train.py 逐字同）。
超参逐字 base.yaml：AdamW lr 1e-3 / wd 1e-5 / dropout 0.1 / batch 4 / ≤8 epoch。
ckpt → outputs/train_musique_{variant}/s{S}/ep{e}.pt + metrics_s{S}.jsonl。

前置：先跑 exp90_build_A_weights.py 生成 sidecar。
用法（wqrag conda 环境，需 GPU；~数十 min/variant/seed）：
    D:/conda_envs/wqrag/python.exe scripts/exp90_train_weighted.py \
        --variants w1,w2 --seeds 42,43,44 --epochs 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train as tr   # noqa: E402  (复用模块级函数；main 有 __name__ 守卫)
from termrelay.index.dense import DenseIndex  # noqa: E402
from termrelay.index.signatures import TextPreprocessor  # noqa: E402
from termrelay.index.sparse import SparseRetriever  # noqa: E402
from termrelay.retrieve.candidates import HybridCandidateGenerator  # noqa: E402
from termrelay.select.features import NormConstants, FeatureContext  # noqa: E402
from termrelay.train.dataset import MultiPositivePRFDataset  # noqa: E402
from termrelay.train.loop import (make_splits, selected_epoch,  # noqa: E402
                                  set_train_rng, train_seed)

WQ = tr.WQ
MODEL_PATH = tr.MODEL_PATH
SIDE_CAR = WQ / "data/processed/musique/pseudo_labels/" \
            "musique_train_prf_Aweights.jsonl"


def load_sidecar(path: Path) -> dict:
    out: dict = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                e = json.loads(line)
                out[e["query_id"]] = e["terms"]
    return out


def run_variant(variant: str, seeds, epochs: int, cfg: dict, device: str,
                encoder, preprocessor, a_weights: dict) -> None:
    spec = tr.DATASETS["musique"]
    print("=" * 90)
    print(f"  exp90 train {variant} — musique，seeds {seeds}，{epochs} epoch")
    print("=" * 90)

    sparse = SparseRetriever.load(spec["sparse"])
    dense = DenseIndex.load(spec["dense"])
    page_keywords = tr.load_page_keywords(spec["page_keywords"])
    prf_rows = tr.load_prf_rows(spec["prf"])

    cal = json.loads((Path(spec["calib_root"]) / "split.json")
                     .read_text(encoding="utf-8"))["calibration"]
    consts = NormConstants(c_idf=cal["IDF_MAX"], c_kb=cal["KB_CORPUS_MAX"],
                           c_sp=cal["SPARSE_LOG1P_DIV"])
    print(f"  NormConstants: c_idf={consts.c_idf:.4f} c_kb={consts.c_kb:.4f} "
          f"c_sp={consts.c_sp:.4f}")
    print(f"  a_weights sidecar: {len(a_weights)} query")

    dataset = MultiPositivePRFDataset(
        prf_rows, encoder, page_keywords, sparse.matrix,
        sparse.keyword_to_id, mode="multi_positive", consts=consts,
        cache_dir=ROOT / "outputs" / ".cache_train",
        weight_spec=variant, a_weights=a_weights)

    qids_all = sorted({r["query_id"] for r in dataset.rows})
    train2, dev, val = make_splits(qids_all)
    qid_idx = {r["query_id"]: i for i, r in enumerate(dataset.rows)}
    train_idx = [qid_idx[q] for q in train2]
    dev_idx = [qid_idx[q] for q in dev]
    print(f"  切分：train {len(train2)} / dev {len(dev)}（seed-7 10%）"
          f" / val {len(val)}（零交集断言 PASS）")

    out_root = ROOT / "outputs" / f"train_musique_{variant}"
    out_root.mkdir(parents=True, exist_ok=True)
    with open(out_root / "split.json", "w", encoding="utf-8") as f:
        json.dump({"train": train2, "dev": dev, "val": val,
                   "weight_spec": variant,
                   "dev_seed": cfg["training"]["split"]["dev_seed"],
                   "dev_frac": cfg["training"]["split"]["dev_frac"]},
                  f, ensure_ascii=False, indent=0)

    # ---- 选点 eval fixture（dev；seed 无关，一次构建；逐字同 train.run_dataset）----
    # ⚠ kw_to_emb 必须覆盖 fixture 实际打分的**现算候选**（cand_gen top-100），
    #   不能用 dataset.candidates（= 标签文件 vocab，按 label 缓存、可能早于当前
    #   索引 → 'wind' 类 KeyError）。fixture 只打 dev 行分，故只编码 dev 候选词。
    cg_cfg = cfg.get("candidate_generator", {})
    cand_gen = HybridCandidateGenerator(
        dense_page_index=dense, sparse_retriever=sparse,
        page_keywords=page_keywords, sbert_model=encoder.model,
        preprocessor=preprocessor,
        top_k_dense=cg_cfg.get("top_k_dense", 50),
        top_k_sparse=cg_cfg.get("top_k_sparse", 50))
    fctx = FeatureContext(sparse.matrix, page_keywords, sparse.keyword_to_id,
                          consts)
    dev_rows = [dataset.rows[i] for i in dev_idx]
    q_embs = {r["query_id"]: np.asarray(dataset.query_embeddings[i],
                                        dtype=np.float32)
              for i, r in enumerate(dataset.rows)}
    all_kw: set = set()
    for r in dev_rows:
        all_kw.update(cand_gen.generate(r["query_text"])[0][:100])
    kw_list = sorted(all_kw)
    print(f"  选点 eval 候选词 {len(kw_list)}（dev {len(dev_rows)} 条现算）")
    kw_to_emb = {w: np.asarray(e, dtype=np.float32) for w, e in
                 zip(kw_list, encoder.encode(kw_list, batch_size=4096))}
    fxd_dev = tr.build_eval_fixture(dev_rows, cand_gen, fctx, encoder, q_embs,
                                    kw_to_emb, sparse, preprocessor, device,
                                    dense)

    pid2title = {}
    with open(spec["corpus"], encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                e = json.loads(line)
                pid2title[e["pid"]] = e["title"]
    golds = [set(r["target_passage_ids"]) for r in dev_rows]

    def eval_fn(scorer):
        return tr.eval_xdata(scorer, fxd_dev, sparse, kw_to_emb, device,
                             "musique", pid2title, golds)

    tr_ = cfg["training"]
    for S in seeds:
        print("─" * 90)
        print(f"  {variant} seed = {S}")
        set_train_rng(S)
        train_seed(S, epochs, train_idx, dataset, eval_fn, consts,
                   ckpt_dir=out_root / f"s{S}",
                   metrics_path=out_root / f"metrics_s{S}.jsonl",
                   device=device, lr=float(tr_["lr"]),
                   weight_decay=float(tr_["weight_decay"]),
                   batch_size=int(tr_["batch_size"]),
                   dropout=float(tr_["dropout"]))
        ep = selected_epoch(out_root / f"metrics_s{S}.jsonl", "sel_all10")
        print(f"  {variant} s{S}：argmax sel_all10 → ep{ep}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="w1,w2")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--epochs", type=int, default=8)
    args = ap.parse_args()

    if not SIDE_CAR.exists():
        print("FATAL: sidecar 不存在，先跑 exp90_build_A_weights.py", file=sys.stderr)
        return 1
    a_weights = load_sidecar(SIDE_CAR)

    with open(ROOT / "configs" / "base.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seeds = [int(s) for s in args.seeds.split(",") if s]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(MODEL_PATH), device=device)

    class _Encoder:
        def __init__(self, m):
            self.model = m

        def encode(self, texts, batch_size=64):
            return self.model.encode(
                texts, batch_size=batch_size, convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False).astype(np.float32)

    encoder = _Encoder(model)
    preprocessor = TextPreprocessor()
    t0 = time.time()
    for variant in [v.strip() for v in args.variants.split(",") if v.strip()]:
        run_variant(variant, seeds, args.epochs, cfg, device, encoder,
                    preprocessor, a_weights)
    print(f"\n总耗时 {(time.time() - t0) / 60.0:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
