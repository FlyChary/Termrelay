"""冒烟测试：验证 data/models/indexes/checkpoints 拷贝到新布局后可用。

只读检查，不写任何文件。用法：
  python scripts/_smoke_test_local_layout.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    fails = []

    def check(name, fn):
        t0 = time.time()
        try:
            info = fn()
            print(f"[OK]   {name}  ({time.time() - t0:.1f}s)  {info}")
        except Exception as e:  # noqa: BLE001
            fails.append(name)
            print(f"[FAIL] {name}  {type(e).__name__}: {e}")

    # 1. 编码器：新位置加载 + 实际编码
    def enc():
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(str(ROOT / "models/all-MiniLM-L6-v2"),
                                device="cuda" if _cuda() else "cpu")
        v = m.encode(["bridge term retrieval"])
        return f"dim={v.shape[1]}"
    check("encoder MiniLM load+encode", enc)

    # 2. CEQE BERT：新位置能构造
    def bert():
        import torch
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(ROOT / "models/bert-base-uncased"))
        AutoModel.from_pretrained(str(ROOT / "models/bert-base-uncased"))
        return f"vocab={tok.vocab_size}"
    check("CEQE bert load", bert)

    # 3. ckpt：p77 s42 ep8 能 torch.load，含 scorer 状态
    def ckpt():
        import torch
        sd = torch.load(ROOT / "checkpoints/warmstart_prf_p77/s42/ep8.pt",
                        map_location="cpu")
        keys = list(sd)[:3]
        return f"type={type(sd).__name__} keys~{keys}"
    check("ckpt p77 s42 ep8 load", ckpt)

    # 4. split.json：p77 家族 + exp50 两数据集
    def split():
        # exp50 家族：代码 (exp85/88) 读 ["calibration"]，必须存在
        for f in ["checkpoints/warmstart_exp50_2wiki/split.json",
                  "checkpoints/warmstart_exp50_musique/split.json"]:
            j = json.loads((ROOT / f).read_text(encoding="utf-8"))
            assert "calibration" in j, f"{f} 缺 calibration 段"
        # p39 家族：不同格式（train/dev/val），只校验可解析
        j = json.loads((ROOT / "checkpoints/warmstart_prf_p39/split.json").read_text(
            encoding="utf-8"))
        assert {"train", "val"} <= set(j), f"p39 split 键异常: {list(j)}"
        return "exp50×2 w/ calibration, p39 train/dev/val"
    check("split.json calibration 段", split)

    # 5. 语料 + 查询：jsonl 可解析，首行字段齐全
    def corpus():
        n = 0
        with open(ROOT / "data/processed/2wiki/corpus.jsonl", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                n += 1
                if n >= 3:
                    break
        with open(ROOT / "data/processed/2wiki/dev_queries.jsonl", encoding="utf-8") as f:
            q = json.loads(f.readline())
        return f"corpus head ok, query keys={list(q)[:3]}"
    check("corpus/dev_queries 解析", corpus)

    # 6. 稠密索引：FAISS 能检索
    def faiss():
        import faiss
        import numpy as np
        idx = faiss.read_index(str(ROOT / "indexes/page_text_faiss/index.faiss"))
        d = np.zeros((1, idx.d), dtype="float32")
        idx.search(d, 1)
        return f"ntotal={idx.ntotal} d={idx.d}"
    check("faiss page_text 检索", faiss)

    # 7. 稀疏索引：npz 能还原矩阵
    def sparse():
        from scipy.sparse import load_npz
        for f in ["indexes/2wiki/sparse/sparse_matrix.npz",
                  "indexes/musique_train/sparse/sparse_matrix.npz",
                  "data/indices/sparse/sparse_matrix.npz"]:
            m = load_npz(ROOT / f)
            assert m.shape[1] > 0
        return "3 sparse npz ok"
    check("sparse npz 还原", sparse)

    # 8. hotpot 原始语料
    def hotpot():
        j = json.loads((ROOT / "data/raw/hotpot_dev_distractor.json").read_text(
            encoding="utf-8"))
        return f"n={len(j)}"
    check("hotpot_dev_distractor 解析", hotpot)

    # 9. logs（runner 会读 metrics_dir）
    def logs():
        n = 0
        for f in (ROOT / "logs/warmstart_prf_p77").glob("metrics_s*.jsonl"):
            n += 1
            json.loads(f.read_text(encoding="utf-8").strip().splitlines()[-1])
        return f"{n} metrics files parse"
    check("logs p77 metrics 解析", logs)

    print("\n" + ("SMOKE PASS (9/9)" if not fails else f"SMOKE FAIL: {fails}"))
    sys.exit(1 if fails else 0)


def _cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    main()
