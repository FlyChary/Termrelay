# TermRelay

多跳检索中的桥接词中转框架：首轮 hybrid 召回 → 六维特征选词 → 双档池扩展（P_S / P_D）→ BGE 重排。

## 目录

```
termrelay/
├── README.md
├── pyproject.toml
├── configs/
│   ├── base.yaml                    # 编码器、reranker 端点、路径
│   ├── datasets/{hotpotqa,twowiki,musique}.yaml
│   └── methods/
│       ├── termrelay_s.yaml         # 浅层档 P_S = σ45 ∪ h5
│       ├── termrelay_d.yaml         # 深层档 P_D = σ50 ∪ h50
│       ├── hybrid_depth.yaml        # 基线：纯 hybrid K 扫描
│       ├── gar.yaml                 # 基线：语料图扩池
│       └── lemma.yaml               # 基线：lemma 底线
│
├── src/termrelay/
│   ├── types.py                     # Query / Round1 / PageId
│   │
│   ├── data/
│   │   ├── base.py                  # Dataset 协议（靶定义 + κ）
│   │   ├── hotpotqa.py              # 靶 = supporting-fact 标题, κ=5
│   │   ├── twowiki.py               # 靶 = 每个 gold 标题的首个 pid, κ=10
│   │   └── musique.py               # 靶 = supporting 段落 pid, κ=10
│   │
│   ├── index/
│   │   ├── signatures.py            # spaCy → TFIDF50+YAKE50 → KeyBERT top30
│   │   ├── sparse.py                # M[p,k] = idf(k)·kb(p,k)
│   │   └── dense.py                 # MiniLM 384d + FAISS IndexFlatIP
│   │
│   ├── retrieve/
│   │   ├── hybrid.py                # 首轮 R = dense@k ∪ sparse-lemma@k
│   │   ├── candidates.py            # 签名并集 → ω(p)·kb 排序 → top-M
│   │   └── fusion.py                # RRF k=60（page_matched 与 hybrid 共用）
│   │
│   ├── select/                      # ← 加新选词方法只动这里
│   │   ├── base.py                  # TermSelector 协议
│   │   ├── scorer.py                # BridgeTermScorer 类
│   │   ├── features.py              # 六维 + NormConstants
│   │   └── heuristics.py            # random / cosine / idf-matched / seeds-only
│   │
│   ├── pool/                        # ← 加新扩池方法只动这里
│   │   ├── base.py                  # PoolBuilder 协议
│   │   ├── channel_a.py             # P_S = σ45 ∪ h5, P_D = σ50 ∪ h50
│   │   ├── hybrid_depth.py          # 纯 hybrid K 池
│   │   ├── gar.py                   # 语料图扩池
│   │   └── page_matched.py          # RRF 截到 n_q（exp78 用）
│   │
│   ├── query/
│   │   └── expansion.py             # Bare / NewOnly / Full / SeedsOnly
│   │
│   ├── rerank/
│   │   ├── base.py                  # Reranker 协议
│   │   └── bge_client.py            # HTTP 客户端
│   │
│   ├── train/
│   │   ├── labels.py                # 贪心 PRF, lex(worst, Σ log rank)
│   │   ├── dataset.py               # 多正例目标（1/|Y_q|）
│   │   └── loop.py                  # 训练 + checkpoint 选点
│   │
│   ├── eval/
│   │   ├── metrics.py               # All@K / pool coverage / achievement
│   │   ├── stats.py                 # paired bootstrap、逐 seed 交互
│   │   └── runner.py                # 组装管线并跑
│   │
│   └── pipeline.py                  # TermRelay：把五个组件串起来
│
├── experiments/                     # 薄脚本，只做配置组合
│   ├── main_table.py                # Table 2
│   ├── ablation_axb.py              # Table 4（含 page-matched）
│   ├── ablation_term_source.py      # §6.2 六臂
│   ├── ablation_qexp_recipe.py      # §6.3 配方
│   ├── provenance_bridge.py         # §6.1 bridge / self-feedback
│   ├── constants_clean.py           # §7 干净常数
│   └── gar_headtohead.py            # Table 3
│
├── scripts/{build_index,generate_labels,train}.py
└── tests/
    ├── test_invariants.py           # 签名≤30、seeds⊆V_A、P_S⊂P_D、pid 空间一致
    └── test_features.py             # 六维归一化范围、常数随 ckpt 往返
```

## 安装

```bash
pip install -e .
```

## 迁移状态（wqrag → termrelay 五步，2026-08-21 全部完成）

总账见 [STATE.md](STATE.md)；论文锚逐字存档见
[experiments/ANCHORS.md](experiments/ANCHORS.md)。

experiments/ 七个薄脚本状态（代码已迁，锚见 ANCHORS.md 与对应旧报告，
未在新框架重跑全量）：

- `main_table.py`：代码已迁，锚见 ANCHORS.md §1（Table 2），未重跑
- `ablation_axb.py`：代码已迁且已跑（纯缓存）——四格均值与论文 Table 4
  逐位，I = 0.9±0.1 / 8.7±0.1 / 1.4±0.2 全过
- `ablation_term_source.py`：代码已迁，锚见 ANCHORS.md §3（§6.2 六臂），未重跑
- `ablation_qexp_recipe.py`：代码已迁，锚见 ANCHORS.md §4（§6.3 配方），未重跑
- `provenance_bridge.py`：代码已迁（诊断性，不进主表），锚见 ANCHORS.md §5，未重跑
- `constants_clean.py`：代码已迁（诊断性，不进主表），锚见 ANCHORS.md §6，未重跑
- `gar_headtohead.py`：代码已迁，锚见 ANCHORS.md §7（Table 3），未重跑

验收口径：逐种子不用均值、差值从未舍入值算、报锚必带谱系
（`<数据集> <ckpt族> <seed/epoch> <c_sp值> → 指标`）。
