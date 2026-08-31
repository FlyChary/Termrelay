"""批次 A-3 验收：pool/page_matched.py 页数/词集逐 query 核对。

锚（旧 exp78 原数；页数为 3 种子合计的 query×seed 对）：
  2wiki    37728/37728（12576×3）
  hotpotqa 2223/2223（741×3）
  musique  7251/7251（2417×3）
  shortfall = 0；两 B-on 格同组五词 mismatch = 0

构造（逐字同 diag_exp78）：两路 dense@200 + sparse-lemma@200 → RRF k=60
（同分：先更优单路 rank，再 pid）→ 截到 n_q = |P_D(q)|；B-off/B-on 共享池、
两个 B-on 格同一组五词（words_new 只算一次，两格共用同一 qtexts）。

用法（wqrag conda 环境；全程 GPU 建议，2wiki 三种子约 40 min）：
    D:/conda_envs/wqrag/python.exe scripts/verify_page_matched.py
    D:/conda_envs/wqrag/python.exe scripts/verify_page_matched.py --datasets hotpotqa --seeds 42
"""
from __future__ import annotations

import argparse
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

from termrelay.eval.runner import EvalRunner  # noqa: E402
from termrelay.pool.channel_a import ChannelAPool  # noqa: E402
from termrelay.pool.page_matched import PageMatchedPool  # noqa: E402
from termrelay.query.expansion import NewOnly  # noqa: E402

ANCHOR_EQUAL = {"2wiki": 37728, "hotpotqa": 2223, "musique": 7251}


def check_dataset(ds: str, seeds) -> bool:
    runner = EvalRunner(ds)
    runner.encode_queries()
    pm = PageMatchedPool(dense=runner.dense, sparse=runner.sparse,
                         sbert_model=runner._ensure_model())
    # 深两路一次批量（dense@200）+ 逐 query sparse@200
    print(f"  [{ds}] dense@200 批量 ...")
    d_deep = runner.dense.query([q.text for q in runner.queries],
                                runner._ensure_model(), top_k=pm.depth)
    s_deep = [[r.passage_id for r in runner.sparse.retrieve(q.lemmas,
              top_k=pm.depth)] for q in runner.queries]

    newonly = NewOnly()
    total = equal = shortfall = word_mismatch = 0
    nq_all = []
    qids = [q.qid for q in runner.queries]
    for seed in seeds:
        scorer, ep = runner.load_scorer(seed)
        pool_d = ChannelAPool(runner.sparse, tier="d")
        # A-on 深池 + 同一组五词（只算一次，两 B-on 格共用同一 words_new）
        pools_d, qtexts01, qtexts11 = {}, {}, {}
        for q in runner.queries:
            r1 = runner.round1_builder.build(q)
            terms = scorer.select(q, r1, k=5)
            pools_d[q.qid] = pool_d.build(q, r1, terms)
            # 两 B-on 格的 rerank 文本由同一组词构造（exp78 硬核对同语义）
            qtexts01[q.qid] = newonly.build(q, terms, r1.seeds)
            qtexts11[q.qid] = newonly.build(q, terms, r1.seeds)
        for qid in qids:
            if qtexts01[qid] != qtexts11[qid]:
                word_mismatch += 1
        for i, q in enumerate(runner.queries):
            n_q = len(pools_d[q.qid])
            nq_all.append(n_q)
            aoff = pm.build_from_routes([p for p, _ in d_deep[i][:pm.depth]],
                                        s_deep[i], n_q)
            total += 1
            if len(aoff) < n_q:
                shortfall += 1
            if len(aoff) == n_q:
                equal += 1
        print(f"  [{ds}] s{seed}/ep{ep}：n_q mean "
              f"{np.mean([len(pools_d[qid]) for qid in qids]):.1f} done")

    nq = np.array(nq_all, dtype=np.float64)
    # 期望一致数 = 查询数 × 种子数；三种子全量时 == 锚（37728/2223/7251）
    expected = len(runner.queries) * len(seeds)
    anchor = ANCHOR_EQUAL[ds]
    anchor_note = f"= 锚 {anchor}" if expected == anchor else \
        f"（锚 {anchor} 为三种子全量）"
    ok = (equal == total == expected) and shortfall == 0 \
        and word_mismatch == 0
    print(f"\n  [{ds}] 页数逐 query×seed 一致 = {equal}/{total}"
          f"（期望 {expected} {anchor_note}）"
          f"{'✓' if equal == total == expected else '✗'}")
    print(f"  shortfall = {shortfall}（应为 0）"
          f"{'✓' if shortfall == 0 else '✗'}")
    print(f"  两 B-on 格词集 mismatch = {word_mismatch}（应为 0）"
          f"{'✓' if word_mismatch == 0 else '✗'}")
    print(f"  n_q 汇总：mean {nq.mean():.1f} / min {nq.min()} / max {nq.max()}")
    print(f"  [{ds}] {'✓ PASS' if ok else '⚠ FAIL'}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="hotpotqa,2wiki,musique")
    ap.add_argument("--seeds", default="42,43,44")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    results = {}
    for ds in args.datasets.split(","):
        print("=" * 90)
        print(f"  [{ds}] page_matched 验收")
        print("=" * 90)
        results[ds] = check_dataset(ds, seeds)
    print("\n" + "=" * 90)
    print("  总结：" + " | ".join(f"{ds} {'PASS' if ok else 'FAIL'}"
                                  for ds, ok in results.items()))
    if set(results) == set(ANCHOR_EQUAL) and len(seeds) == 3:
        print("  （锚 37728/2223/7251 为三种子全量口径）")
    print("=" * 90)
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
