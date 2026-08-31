"""第一步锚点验证：lemma 基线 All@10（HotpotQA val 741，锚 = 51.0）。

口径（逐字对应 wqrag/scripts/91_hotpotqa_all10.py 的 lemma 臂）：
- 池 = sparse(全部 lemmas) top-10，无 rerank（NoopReranker 恒分保序）
- hit = title 级（page_title = pid.split(" | ")[0]）
- All@10 = 全部靶 title ⊆ top-10 的查询占比
- 人群 = 741 val（checkpoints/warmstart_prf_p33/val_query_ids.json，
  exp35/exp36 fixture 同源）
- 靶 = PRF jsonl 的 target_passage_ids

数据全部指向 wqrag 旧目录（迁移期间临时）。
用法（在 wqrag conda 环境）：
    D:/conda_envs/wqrag/python.exe scripts/verify_lemma_51.py
预期：All@10 ≈ 51.0（±1.0 内）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from termrelay.data.hotpotqa import load_val_queries  # noqa: E402
from termrelay.eval.metrics import all_at_k  # noqa: E402
from termrelay.index.signatures import TextPreprocessor  # noqa: E402
from termrelay.index.sparse import SparseRetriever  # noqa: E402
from termrelay.pipeline import TermRelay  # noqa: E402
from termrelay.pool.hybrid_depth import HybridDepthPool  # noqa: E402
from termrelay.query.expansion import Bare  # noqa: E402
from termrelay.rerank.base import NoopReranker  # noqa: E402
from termrelay.retrieve.hybrid import Round1Builder  # noqa: E402
from termrelay.select.heuristics import SeedsOnly  # noqa: E402

# ---- wqrag 旧数据路径（迁移期间临时） ----
WQ = Path("D:/工作/2026/07/wqrag")
SPARSE_DIR = WQ / "data" / "indices" / "sparse"
VAL_QIDS = WQ / "checkpoints" / "warmstart_prf_p33" / "val_query_ids.json"
PRF = WQ / "data" / "processed" / "pseudo_labels" / "dev_distractor_prf_v3.jsonl"

TOP_K = 10
ANCHOR = 51.0
TOL = 1.0


def main() -> int:
    print(f"sparse: {SPARSE_DIR}")
    sparse = SparseRetriever.load(SPARSE_DIR)
    print(f"  pages={len(sparse.passage_ids)}  V={len(sparse.keyword_to_id)}")

    pre = TextPreprocessor()
    queries = load_val_queries(VAL_QIDS, PRF, pre)
    print(f"val queries: {len(queries)} (期望 741)")
    assert len(queries) == 741, f"val 数量 {len(queries)} ≠ 741"

    # 靶（title 级，来自 PRF jsonl）
    targets: dict[str, list[str]] = {}
    with open(PRF, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and "_pl_meta" not in line:
                e = json.loads(line)
                targets[e["query_id"]] = e["target_passage_ids"]

    # lemma 基线 = 纯 sparse-lemma top-10（k_dense=0），无 rerank
    relay = TermRelay(
        round1_builder=Round1Builder(sparse=sparse, k_dense=0, k_sparse=TOP_K),
        selector=SeedsOnly(),
        query_builder=Bare(),
        pool_builder=HybridDepthPool(),
        reranker=NoopReranker(),
        n_terms=5,
        top_k=TOP_K,
    )

    hits = []
    for q in queries:
        ranked = relay.run(q)
        hits.append(all_at_k(ranked, targets[q.qid], TOP_K))
    # 旧 pct() 口径：a / max(b, 1) * 100.0
    v = sum(hits) / max(len(hits), 1) * 100.0
    print(f"\n  lemma baseline: All@{TOP_K} {v:.1f}（锚 {ANCHOR}）")
    ok = abs(v - ANCHOR) <= TOL
    if not ok:
        print(f"  ⚠ WARN：|{v:.1f} − {ANCHOR}| > {TOL}，锚点未复现！")
    else:
        print(f"  ✓ PASS：|{v:.1f} − {ANCHOR}| ≤ {TOL}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
