# Read-only probe: training-label pids vs TRAIN-side vs EVAL-side library.
# Confirms the exp85 musique/2wiki numbers are an artifact of using the
# eval library, and that the train-side library is the right reference.
import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
WQ = ROOT                                  # 本地布局（原 wqrag 旧目录已退役）

def p(*a):
    print(" ".join(str(x) for x in a), flush=True)

def pid_set_of(path, key):
    out = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.add(json.loads(line)[key])
    return out

def probe(ds, nmax=3000):
    eval_pk = pid_set_of(WQ / f"data/processed/{ds}/page_keywords.jsonl",
                         "passage_id")
    train_pk = pid_set_of(WQ / f"data/processed/{ds}/train_page_keywords.jsonl",
                          "passage_id")
    label = WQ / f"data/processed/{ds}/pseudo_labels/{ds}_train_prf.jsonl"
    train_qids = set(json.loads(
        (WQ / f"checkpoints/warmstart_exp50_{ds}/split.json")
        .read_text(encoding="utf-8"))["train"])
    tg, r1 = [], []
    n = 0
    with open(label, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "_pl_meta" in line:
                continue
            e = json.loads(line)
            if e["query_id"] not in train_qids:
                continue
            n += 1
            if n > nmax:
                break
            tg += list(e["target_passage_ids"])
            r1 += [pg["pid"] for pg in e.get("round1_pages", [])]

    p(f"=== {ds} (train rows {n}) ===")
    p(f"  train_page_keywords pids: {len(train_pk)}   (eval: {len(eval_pk)})")

    def frac(lst, ref, label):
        s = set(lst)
        hit = len(s & ref)
        p(f"  {label}: {len(s)} unique, in ref {hit} = {100*hit/len(s):.1f}%")
        return s - ref

    frac(tg, train_pk, "train targets  in TRAIN PK")
    frac(tg, eval_pk,  "train targets  in EVAL  PK")
    frac(r1, train_pk, "round1 pids    in TRAIN PK")
    frac(r1, eval_pk,  "round1 pids    in EVAL  PK")

probe("musique")
p("")
probe("2wiki")
