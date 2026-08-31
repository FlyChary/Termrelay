"""训练 BridgeTermScorer（含 checkpoint 选点）。

薄接线：数据装载 → MultiPositivePRFDataset（multi_positive）→
make_splits（train 侧 seed-7 切 10% dev）→ 选点 eval（judge-off 全推理
路径）→ train/loop.train_seed（AdamW 恒定 lr / wd / ≤8 epoch，
ckpt 写入 norm_constants）。

选点指标（逐字同旧两家族）：
- hotpotqa：dev All@5（judge-off + 纯 sparse + 额度 5，title 级）→ "dev_all"
- 2wiki/musique：dev All@10（2wiki title 级 / musique pid 级）→ "sel_all10"

⚠ step 4 定案：代码照迁、**免重训验收**。本脚本是可运行就位代码；
  既有 ckpt（p39/p77/exp50）一律不动。重训会在 configs/base.yaml
  paths.checkpoints 下新目录产出，不覆盖旧产物。

用法：
    python scripts/train.py --dataset hotpotqa
    python scripts/train.py --dataset 2wiki --seeds 42,43,44 --epochs 8
    python scripts/train.py --dataset all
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

from termrelay.eval.metrics import page_title  # noqa: E402
from termrelay.index.dense import DenseIndex  # noqa: E402
from termrelay.index.signatures import TextPreprocessor  # noqa: E402
from termrelay.index.sparse import SparseRetriever  # noqa: E402
from termrelay.retrieve.candidates import HybridCandidateGenerator  # noqa: E402
from termrelay.select.features import (NormConstants,  # noqa: E402
                                       FeatureContext)
from termrelay.select.scorer import BridgeTermScorer  # noqa: E402
from termrelay.train.dataset import MultiPositivePRFDataset  # noqa: E402
from termrelay.train.loop import (make_splits, selected_epoch,  # noqa: E402
                                  set_train_rng, train_seed)

# ---- wqrag 旧目录路径（迁移期间临时）----
WQ = Path("D:/工作/2026/07/wqrag")
MODEL_PATH = WQ / "models" / "all-MiniLM-L6-v2"
QUOTA = 5

DATASETS = {
    "hotpotqa": dict(
        prf=WQ / "data/processed/pseudo_labels/dev_distractor_prf_v3.jsonl",
        sparse="E:/wqrag_indices/sparse",
        dense="E:/wqrag_indices/page_text_faiss",
        page_keywords=WQ / "data/processed/keywords/page_keywords.jsonl",
        selection_metric="dev_all",
        # exp77 干净协议常数（5,998 train 标定；新训必须用干净常数）
        consts=NormConstants(c_idf=11.413, c_kb=0.8687, c_sp=2.740578),
    ),
    "2wiki": dict(
        prf=WQ / "data/processed/2wiki/pseudo_labels/2wiki_train_prf.jsonl",
        sparse="E:/wqrag_indices/2wiki/sparse",
        dense="E:/wqrag_indices/2wiki/dense_page",
        page_keywords=WQ / "data/processed/2wiki/page_keywords.jsonl",
        corpus=WQ / "data/processed/2wiki/corpus.jsonl",
        calib_root=WQ / "checkpoints/warmstart_exp50_2wiki",
        selection_metric="sel_all10",
    ),
    "musique": dict(
        prf=WQ / "data/processed/musique/pseudo_labels/musique_train_prf.jsonl",
        sparse="E:/wqrag_indices/musique/sparse",
        dense="E:/wqrag_indices/musique/dense_page",
        page_keywords=WQ / "data/processed/musique/page_keywords.jsonl",
        corpus=WQ / "data/processed/musique/corpus.jsonl",
        calib_root=WQ / "checkpoints/warmstart_exp50_musique",
        selection_metric="sel_all10",
    ),
}


def pct(a: float, b: int) -> float:
    """旧 pct() 口径：a / max(b, 1) * 100.0。"""
    return a / max(b, 1) * 100.0


def load_prf_rows(path: Path) -> list:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and "_pl_meta" not in line:
                rows.append(json.loads(line))
    return rows


def load_page_keywords(path: Path) -> dict:
    out: dict = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                e = json.loads(line)
                out[e["passage_id"]] = list(zip(e["keywords"], e["scores"]))
    return out


# ----------------------------------------------------------------------
# 选点 eval fixture（judge-off 全推理路径；逐字同 64/77 的 build_eval_fixture）
# ----------------------------------------------------------------------
_DENSE_CACHE: dict = {}


def dense_batch_cache(rows: list, dense, model) -> list:
    """dense top-5（solved5 分组用；同批 rows 缓存一次）。"""
    key = id(rows)
    if key not in _DENSE_CACHE:
        d5 = dense.query([r["query_text"] for r in rows], model, top_k=5)
        _DENSE_CACHE[key] = [{pid for pid, _ in d5[i][:5]}
                             for i in range(len(rows))]
    return _DENSE_CACHE[key]


def build_eval_fixture(rows, cand_gen, fctx, encoder, q_embs, kw_to_emb,
                       sparse, preprocessor, device, dense) -> dict:
    """rows → cands/wf/qe/seeds/titles/solved5/lemmas（judge-off 推理路径）。"""
    cands, wf_, qe, seeds, titles, solved5, lemmas = [], [], [], [], [], [], []
    dense5 = dense_batch_cache(rows, dense, encoder.model)
    for i, r in enumerate(rows):
        c, _ = cand_gen.generate(r["query_text"])
        c = c[:100]
        cands.append(c)
        lem = [t.lemma for t in preprocessor.tokenize(r["query_text"])]
        lemmas.append(lem)
        sd = {l for l in lem if l in sparse.keyword_to_id}
        seeds.append(sd)
        titles.append([page_title(t) for t in r["target_passage_ids"]])
        qe.append(torch.from_numpy(q_embs[r["query_id"]]).to(device))
        wf_.append(torch.from_numpy(fctx.word_features(
            c, r["round1_pages"], q_embs[r["query_id"]], kw_to_emb))
            .to(device))
        s5 = {x.passage_id for x in sparse.retrieve(lem, top_k=5)}
        solved5.append(set(r["target_passage_ids"]) <= (dense5[i] | s5))
    return dict(rows=rows, cands=cands, wf=wf_, qe=qe, seeds=seeds,
                titles=titles, solved5=solved5, lemmas=lemmas)


def _select_words(scorer, fxd, i, kw_to_emb, device):
    """非种子 top-QUOTA 选词 + seeds 字母序（逐字同旧 eval 路径）。"""
    with torch.no_grad():
        ct = torch.from_numpy(np.array(
            [kw_to_emb[w] for w in fxd["cands"][i]],
            dtype=np.float32)).unsqueeze(0).to(device)
        logits = scorer(fxd["qe"][i].unsqueeze(0), ct,
                        fxd["wf"][i].unsqueeze(0)).squeeze(0)
    keep = [j for j, w in enumerate(fxd["cands"][i])
            if w not in fxd["seeds"][i]]
    sub = logits[torch.tensor(keep, device=device)]
    order = torch.argsort(sub, descending=True).cpu().tolist()
    return sorted(fxd["seeds"][i]) + \
        [fxd["cands"][i][keep[j]] for j in order[:QUOTA]]


def eval_hotpot(scorer, fxd, sparse, kw_to_emb, device) -> dict:
    """hotpot 选点指标：judge-off、纯 sparse、额度 5、title 级 All@5。"""
    scorer.eval()
    acc = {g: [0, 0] for g in ("all", "solved5", "unsolved5")}
    with torch.no_grad():
        for i in range(len(fxd["rows"])):
            words = _select_words(scorer, fxd, i, kw_to_emb, device)
            ids = [page_title(r.passage_id) for r in
                   sparse.retrieve(words, top_k=5)]
            hit = int(all(any(x == t for x in ids)
                          for t in fxd["titles"][i]))
            for g in ("all", "solved5" if fxd["solved5"][i] else "unsolved5"):
                acc[g][0] += 1
                acc[g][1] += hit
    return {"dev_all": pct(acc["all"][1], acc["all"][0]),
            "dev_uns5": pct(acc["unsolved5"][1], acc["unsolved5"][0])}


def eval_xdata(scorer, fxd, sparse, kw_to_emb, device, dataset: str,
               pid2title: dict, golds: list) -> dict:
    """xdata 选点指标：dev All@10 / All@5（2wiki title 级 / musique pid 级）。"""
    scorer.eval()
    acc = {g: [0, 0, 0] for g in ("all", "solved5", "unsolved5")}
    with torch.no_grad():
        for i in range(len(fxd["rows"])):
            words = _select_words(scorer, fxd, i, kw_to_emb, device)
            pids = [r.passage_id for r in sparse.retrieve(words, top_k=10)]
            if dataset == "2wiki":
                t10 = [pid2title.get(x) for x in pids]
                t5 = t10[:5]
                hit10 = int(all(any(x == t for x in t10)
                                for t in golds[i]))
                hit5 = int(all(any(x == t for x in t5)
                               for t in golds[i]))
            else:
                g = golds[i]
                hit10 = int(g <= set(pids))
                hit5 = int(g <= set(pids[:5]))
            for g_, h10, h5 in (("all", hit10, hit5),
                                ("solved5" if fxd["solved5"][i]
                                 else "unsolved5", hit10, hit5)):
                acc[g_][0] += 1
                acc[g_][1] += h10
                acc[g_][2] += h5
    return {"sel_all10": pct(acc["all"][1], acc["all"][0]),
            "sel_all5": pct(acc["all"][2], acc["all"][0]),
            "sel_uns10": pct(acc["unsolved5"][1], acc["unsolved5"][0])}


# ----------------------------------------------------------------------
# 单数据集训练
# ----------------------------------------------------------------------
def run_dataset(ds: str, seeds, epochs: int, cfg: dict, device: str,
                encoder, preprocessor) -> None:
    spec = DATASETS[ds]
    print("=" * 90)
    print(f"  train {ds} — seeds {seeds}，{epochs} epoch")
    print("=" * 90)

    sparse = SparseRetriever.load(spec["sparse"])
    dense = DenseIndex.load(spec["dense"])
    page_keywords = load_page_keywords(spec["page_keywords"])
    prf_rows = load_prf_rows(spec["prf"])

    # 常数：hotpot = exp77 干净组；xdata = exp50 split.json calibration 段
    if "consts" in spec:
        consts = spec["consts"]
    else:
        cal = json.loads((Path(spec["calib_root"]) / "split.json")
                         .read_text(encoding="utf-8"))["calibration"]
        consts = NormConstants(c_idf=cal["IDF_MAX"], c_kb=cal["KB_CORPUS_MAX"],
                               c_sp=cal["SPARSE_LOG1P_DIV"])
    print(f"  NormConstants: c_idf={consts.c_idf:.4f} c_kb={consts.c_kb:.4f} "
          f"c_sp={consts.c_sp:.4f}")

    dataset = MultiPositivePRFDataset(
        prf_rows, encoder, page_keywords, sparse.matrix,
        sparse.keyword_to_id, mode="multi_positive", consts=consts,
        cache_dir=ROOT / "outputs" / ".cache_train")

    qids_all = sorted({r["query_id"] for r in dataset.rows})
    train2, dev, val = make_splits(qids_all)
    qid_idx = {r["query_id"]: i for i, r in enumerate(dataset.rows)}
    train_idx = [qid_idx[q] for q in train2]
    dev_idx = [qid_idx[q] for q in dev]
    print(f"  切分：train {len(train2)} / dev {len(dev)}（seed-7 10%）"
          f" / val {len(val)}（零交集断言 PASS）")

    out_root = ROOT / "outputs" / f"train_{ds}"
    out_root.mkdir(parents=True, exist_ok=True)
    with open(out_root / "split.json", "w", encoding="utf-8") as f:
        json.dump({"train": train2, "dev": dev, "val": val,
                   "dev_seed": cfg["training"]["split"]["dev_seed"],
                   "dev_frac": cfg["training"]["split"]["dev_frac"]},
                  f, ensure_ascii=False, indent=0)

    # ---- 选点 eval fixture（dev；seed 无关，一次构建）----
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
    for i in train_idx + dev_idx:
        all_kw.update(dataset.candidates[i][:100])
    kw_list = sorted(all_kw)
    kw_to_emb = {w: np.asarray(e, dtype=np.float32) for w, e in
                 zip(kw_list, encoder.encode(kw_list, batch_size=4096))}
    fxd_dev = build_eval_fixture(dev_rows, cand_gen, fctx, encoder, q_embs,
                                 kw_to_emb, sparse, preprocessor, device,
                                 dense)

    pid2title, golds = None, None
    if ds != "hotpotqa":
        pid2title = {}
        with open(spec["corpus"], encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    e = json.loads(line)
                    pid2title[e["pid"]] = e["title"]
        golds = []
        for r in dev_rows:
            if ds == "2wiki":
                gold = set(r["supporting_titles"]) \
                    if "supporting_titles" in r \
                    else {pid2title.get(x) for x in r["target_passage_ids"]}
            else:
                gold = set(r["target_passage_ids"])
            golds.append(gold)

    def eval_fn(scorer):
        if ds == "hotpotqa":
            return eval_hotpot(scorer, fxd_dev, sparse, kw_to_emb, device)
        return eval_xdata(scorer, fxd_dev, sparse, kw_to_emb, device,
                          ds, pid2title, golds)

    metric = spec["selection_metric"]
    tr = cfg["training"]
    for S in seeds:
        print("─" * 90)
        print(f"  seed = {S}")
        set_train_rng(S)
        train_seed(S, epochs, train_idx, dataset, eval_fn, consts,
                   ckpt_dir=out_root / f"s{S}",
                   metrics_path=out_root / f"metrics_s{S}.jsonl",
                   device=device, lr=float(tr["lr"]),
                   weight_decay=float(tr["weight_decay"]),
                   batch_size=int(tr["batch_size"]),
                   dropout=float(tr["dropout"]))
        ep = selected_epoch(out_root / f"metrics_s{S}.jsonl", metric)
        print(f"  s{S}：argmax {metric} → ep{ep}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset",
                    choices=["hotpotqa", "2wiki", "musique", "all"],
                    default="hotpotqa")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--epochs", type=int, default=0)
    args = ap.parse_args()

    with open(ROOT / "configs" / "base.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    tr = cfg["training"]
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds \
        else list(tr["seeds"])
    epochs = args.epochs or int(tr["epochs"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(MODEL_PATH), device=device)

    class _Encoder:
        """SBERTEncoder.encode 等价封装（L2 归一化 float32）。"""

        def __init__(self, m):
            self.model = m

        def encode(self, texts, batch_size=64):
            return self.model.encode(
                texts, batch_size=batch_size, convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False).astype(np.float32)

    encoder = _Encoder(model)
    preprocessor = TextPreprocessor()

    datasets = ["hotpotqa", "2wiki", "musique"] if args.dataset == "all" \
        else [args.dataset]
    t0 = time.time()
    for ds in datasets:
        run_dataset(ds, seeds, epochs, cfg, device, encoder, preprocessor)
    print(f"\n总耗时 {(time.time() - t0) / 60.0:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
