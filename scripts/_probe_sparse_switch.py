# Read-only: did the sparse index actually switch eval->train in exp85?
# Same seeds, retrieve top-50 on BOTH 2wiki indices, compare pools + M.
import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path("D:/code/LocalProject/Termrelay")
sys.path.insert(0, str(ROOT / "src"))
WQ = ROOT                                  # 本地布局（原 wqrag 旧目录已退役）

from termrelay.index.sparse import SparseRetriever  # noqa: E402

def p(*a):
    print(" ".join(str(x) for x in a), flush=True)

ev = SparseRetriever.load(str(ROOT / "indexes/2wiki/sparse"))
tr = SparseRetriever.load(str(ROOT / "indexes/2wiki_train/sparse"))
p(f"eval 2wiki sparse pages: {ev.matrix.shape[0]}   "
  f"train 2wiki sparse pages: {tr.matrix.shape[0]}")
p(f"eval  kw_to_id: {len(ev.keyword_to_id)}   "
  f"train kw_to_id: {len(tr.keyword_to_id)}")

label = WQ / "data/processed/2wiki/pseudo_labels/2wiki_train_prf.jsonl"
train_qids = set(json.loads((WQ / "checkpoints/warmstart_exp50_2wiki/split.json")
                            .read_text(encoding="utf-8"))["train"])
rows = []
with open(label, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line or "_pl_meta" in line:
            continue
        e = json.loads(line)
        if e["query_id"] in train_qids:
            rows.append(e)
        if len(rows) >= 30:
            break

n_m_diff = n_pool_diff = 0
for e in rows:
    seeds = sorted(set(e["seed_keywords"]))
    pe = {x.passage_id for x in ev.retrieve(seeds, top_k=50)}
    pt = {x.passage_id for x in tr.retrieve(seeds, top_k=50)}
    gold = set(e["target_passage_ids"])
    M_e = gold - pe
    M_t = gold - pt
    n_pool_diff += int(pe != pt)
    n_m_diff += int(M_e != M_t)
    p(f"  {e['query_id'][:24]:<26} |pool_ev|={len(pe):<3} |pool_tr|={len(pt):<3} "
      f"overlap={len(pe&pt):<3} gold={len(gold)} "
      f"|M_ev|={len(M_e)} |M_tr|={len(M_t)}")

p(f"\n  30 行里 pool 不同的: {n_pool_diff}   M 不同的: {n_m_diff}")
