"""exp84 —— 机制在多少 query 上真正生效：seeds-only vs V_A(seeds∪top5)
对池的 gold 覆盖差异（三集，s42，零重跑、无 rerank）。

对每条 query 比较两个词表的 sparse 检索 gold 覆盖：
    臂 S : W = seeds（字母序）              → sparse top-50
    臂 A : W = seeds 字母序 + 非种子 top-5  → sparse top-50
覆盖 = 池内 gold 靶页数 / gold 总数（"不全→全" 指 0<覆盖S<全 → 覆盖A=全）。

逐 query 还判 top-5 是否含 ≥1 个 bridge 词（exp72/exp74 定义逐字：
词在**不在窄池 R**的 gold 页签名里，且非 shared；
窄池 R = dense@10 ∪ sparse-lemma@10 的页，与 exp74 的 r1 同构造）：
  1. 覆盖"不全→全"（flip）的 query 比例（两档：占全量 / 占 seeds-only 部分覆盖）
  2. flip query 里 top-5 含 ≥1 bridge 的比例
     ≈100% → 覆盖增益由 bridge 词驱动；明显低 → 非 bridge 词也在起作用
  3. 反向（分母 = top-5 含 bridge 的 query 总数）：
     3a. V_A 覆盖仍不全的比例；3b. 覆盖比例零增益（c_A ≤ c_S）的比例

gold key 口径与 gold_of 一致：hotpot/musique = pid 级（2wiki 的 pid
本身即 title）；2wiki gold = gold_pids→title 去重（title 级）。
选词 = scorer.select(k=5)（s42，各集 argmax 选点同 EvalRunner）。
只算选词 + 两次 sparse 检索，无 BGE、无池 builder、无 rerank。

用法（wqrag conda 环境，需 GPU；~10 min）：
    D:/conda_envs/wqrag/python.exe scripts/exp84_bridge_coverage_diag.py
    D:/conda_envs/wqrag/python.exe scripts/exp84_bridge_coverage_diag.py --seeds 42,43,44
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from termrelay.eval.runner import EvalRunner  # noqa: E402

REPORT = ROOT / "reports" / "exp84_bridge_coverage_diag.md"
L: list = []


def p(*a) -> None:
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    L.append(line)


def pct(num, den) -> float:
    return 100.0 * num / max(den, 1)


def gold_keys_of(runner, q) -> set:
    """gold 靶 key 集合（口径与 gold_of 一致）。"""
    if runner.dataset == "2wiki":
        from termrelay.data import twowiki
        return set(twowiki.gold_titles(runner.entries[q.qid],
                                       runner.pid2title))
    return set(runner.gold_of(q.qid))


def run_dataset(ds: str, seed: int) -> dict:
    runner = EvalRunner(ds)
    runner.encode_queries()
    scorer, ep = runner.load_scorer(seed)
    sparse = runner.sparse
    page_kw_sets = {pid: {k for k, _ in v}
                    for pid, v in runner.page_keywords.items()}
    pid2title = getattr(runner, "pid2title", {})   # hotpot 无 → {}

    # gold 页签名（exp72 gold_split 的 sig 构造；三集 gold key 即 pid：
    # hotpot pid=title、2wiki pid=title、musique pid=title|hash）
    n_in = n_out = 0
    c_s_list = []             # 逐 query 覆盖比例（seeds-only）
    c_a_list = []             # 逐 query 覆盖比例（V_A）
    fb_zero: list = []        # flip 且 c_s=0（0→全）：含 bridge 0/1
    fb_part: list = []        # flip 且 0<c_s<1（部分→全）：含 bridge 0/1
    n_bridge_q = 0            # top-5 含 ≥1 bridge 的 query 总数
    bridge_still_incomplete = 0   # 含 bridge 但 V_A 覆盖仍不全（c_a<1）
    bridge_zero_gain = 0          # 含 bridge 且覆盖比例没涨（c_a<=c_s）
    # 第 4 项：top-5 无 bridge 时机制是否仍生效（按 exp72 四类词拆分）
    n_nb_q = 0                # top-5 无 bridge 的 query 数
    nb_gain = 0               # 其中 c_a > c_s（覆盖比例有改善）
    nb_flip = 0               # 其中 flip（不全→全）
    nb_flip_fb = 0            # 其中 flip 且 top-5 含 self-feedback
    nb_flip_sh = 0            # 其中 flip 且 top-5 含 shared
    nb_flip_only = 0          # 其中 flip 且 top-5 无 fb/无 shared（巧合/竞争）
    nb_all_evonly = 0         # 无 bridge 且 top-5 全 evidence-only
    n_q = len(runner.queries)

    for q in tqdm(runner.queries, desc=ds, mininterval=1.0):
        r1 = runner.round1_builder.build(q)
        terms = scorer.select(q, r1, k=5)

        # 窄池 R = dense@10 ∪ sparse-lemma@10（exp74 r1 同构造）
        r_pid_set = {pid for pid, _ in r1.dense_scores[:10]} | \
                    {pid for pid, _ in r1.sparse_scores[:10]}

        g = gold_keys_of(runner, q)
        sig_in, sig_out = set(), set()
        for key in g:
            if key in r_pid_set:
                n_in += 1
                sig_in |= page_kw_sets.get(key, set())
            else:
                n_out += 1
                sig_out |= page_kw_sets.get(key, set())
        # exp72 classify 的 sig_ngr：窄池内非 gold 页签名并集
        sig_ngr = set()
        for pid in r_pid_set:
            if pid not in g:
                sig_ngr |= page_kw_sets.get(pid, set())
        sig_gold = sig_in | sig_out
        # top-5 逐词 exp72 四类（优先级逐字同 classify：
        # evidence-only → shared → bridge → self-feedback）
        t_bridge = any((w in sig_out and w not in sig_ngr) for w in terms)
        t_sh = any((w in sig_gold and w in sig_ngr) for w in terms)
        t_fb = any((w in sig_gold and w not in sig_ngr and w not in sig_out)
                   for w in terms)          # self-feedback（w ∈ sig_in 且非 ngr）
        t_only = any(w not in sig_gold for w in terms)   # evidence-only

        w_s = sorted(r1.seeds)
        w_a = sorted(r1.seeds) + terms
        pool_s = {r.passage_id for r in sparse.retrieve(w_s, top_k=50)}
        pool_a = {r.passage_id for r in sparse.retrieve(w_a, top_k=50)}

        def cov(pool_pids):
            if runner.dataset == "2wiki":
                pool = {pid2title.get(x, x) for x in pool_pids}
            else:
                pool = pool_pids
            return len(pool & g) / len(g)
        c_s, c_a = cov(pool_s), cov(pool_a)
        c_s_list.append(c_s)
        c_a_list.append(c_a)
        is_flip = c_a >= 1.0 and c_s < 1.0
        if is_flip:
            (fb_zero if c_s == 0.0 else fb_part).append(
                1 if t_bridge else 0)
        if t_bridge:
            n_bridge_q += 1
            bridge_still_incomplete += int(c_a < 1.0)
            bridge_zero_gain += int(c_a <= c_s)
        if not t_bridge:
            n_nb_q += 1
            nb_gain += int(c_a > c_s)
            nb_flip += int(is_flip)
            if is_flip:
                nb_flip_fb += int(t_fb)
                nb_flip_sh += int(t_sh)
                nb_flip_only += int(not t_fb and not t_sh)
            nb_all_evonly += int(t_only)

    n_s_full = sum(1 for s in c_s_list if s >= 1.0)
    n_s_part = sum(1 for s in c_s_list if 0.0 < s < 1.0)
    n_s_zero = sum(1 for s in c_s_list if s == 0.0)
    n_a_full = sum(1 for a in c_a_list if a >= 1.0)
    n_a_part = sum(1 for a in c_a_list if 0.0 < a < 1.0)
    n_a_zero = sum(1 for a in c_a_list if a == 0.0)
    n_flip_zero = len(fb_zero)          # 0 → 全
    n_flip_part = len(fb_part)          # 部分 → 全
    n_flip = n_flip_zero + n_flip_part
    fb_zero_n, fb_part_n = sum(fb_zero), sum(fb_part)
    res = {
        "ds": ds, "seed": seed, "ep": ep, "n": n_q,
        "n_flip": n_flip, "flip_frac": n_flip / n_q,
        "n_bridge_q": n_bridge_q,
        "bridge_still_incomplete": bridge_still_incomplete,
        "bridge_zero_gain": bridge_zero_gain,
    }
    p("")
    p("=" * 92)
    p(f"  [{ds}] s{seed}/ep{ep}, n={n_q}")
    p("=" * 92)
    p(f"  gold 页在窄池 R(dense@10∪sparse-lemma@10) 的分布: "
      f"in {n_in} / out {n_out}（gold 页×query 计）")
    p(f"  ── 1. 覆盖（池 = sparse(W, top-50)，覆盖=全 gold 进池）──")
    p(f"    seeds-only : 全 {n_s_full} / 部分 {n_s_part} / 零 {n_s_zero}"
      f"（全 {pct(n_s_full, n_q):.1f}%）")
    p(f"    V_A(+top-5): 全 {n_a_full} / 部分 {n_a_part} / 零 {n_a_zero}"
      f"（全 {pct(n_a_full, n_q):.1f}%）")
    p(f"    不全→全（flip）: {n_flip}/{n_q} = {pct(n_flip, n_q):.1f}%"
      f"（零→全 {n_flip_zero} + 部分→全 {n_flip_part}；"
      f"占 seeds-only 不全的 {pct(n_flip, n_s_part + n_s_zero):.1f}%）")
    p(f"  ── 2. flip 的 query 里 top-5 含 ≥1 bridge ──")
    if n_flip:
        p(f"    零→全:   {fb_zero_n}/{n_flip_zero} = "
          f"{pct(fb_zero_n, n_flip_zero):.1f}%")
        p(f"    部分→全: {fb_part_n}/{n_flip_part} = "
          f"{pct(fb_part_n, n_flip_part):.1f}%")
        p(f"    合计:    {fb_zero_n + fb_part_n}/{n_flip} = "
          f"{pct(fb_zero_n + fb_part_n, n_flip):.1f}%")
    else:
        p("    flip = 0，跳过")
    p(f"  ── 3. 反向：top-5 含 bridge（共 {n_bridge_q} query）但覆盖没改善 ──")
    p(f"    V_A 覆盖仍不全: {bridge_still_incomplete}/{n_bridge_q} = "
      f"{pct(bridge_still_incomplete, n_bridge_q):.1f}%")
    p(f"    覆盖比例零增益（c_A ≤ c_S）: {bridge_zero_gain}/{n_bridge_q} = "
      f"{pct(bridge_zero_gain, n_bridge_q):.1f}%")
    p(f"  ── 4. top-5 无 bridge（{n_nb_q} query）时机制是否仍生效 ──")
    p(f"    覆盖比例有改善（c_A > c_S）: {nb_gain}/{n_nb_q} = "
      f"{pct(nb_gain, n_nb_q):.1f}%")
    p(f"    flip（不全→全）: {nb_flip}/{n_nb_q} = {pct(nb_flip, n_nb_q):.1f}%"
      f"（占全部 flip 的 {pct(nb_flip, n_flip):.1f}%）")
    if nb_flip:
        p(f"      其中 flip 且 top-5 含 self-feedback: {nb_flip_fb}"
          f"（{pct(nb_flip_fb, nb_flip):.1f}%）")
        p(f"      其中 flip 且 top-5 含 shared:        {nb_flip_sh}"
          f"（{pct(nb_flip_sh, nb_flip):.1f}%）")
        p(f"      其中 flip 但 top-5 无 fb/无 shared（仅 evidence-only，"
          f"巧合）: {nb_flip_only}（{pct(nb_flip_only, nb_flip):.1f}%）")
    p(f"    top-5 全 evidence-only（不在任何 gold 签名）: {nb_all_evonly}"
      f"/{n_nb_q} = {pct(nb_all_evonly, n_nb_q):.1f}%")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--datasets", default="hotpotqa,2wiki,musique")
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(","))
    p("=" * 92)
    p("  exp84 —— seeds-only vs V_A(seeds∪top5)：池 gold 覆盖差异"
      "（bridge 驱动性诊断）")
    p("=" * 92)
    results = [run_dataset(ds, s)
               for ds in args.datasets.split(",") for s in seeds]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    p(f"\n  报告 → {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
