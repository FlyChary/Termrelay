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
├── tests/
│   ├── test_invariants.py           # 签名≤30、seeds⊆V_A、P_S⊂P_D、pid 空间一致
│   └── test_features.py             # 六维归一化范围、常数随 ckpt 往返
│
├── data/{wiki,twowiki,musique,hotpotqa}/   # 语料与数据集（不入库，见下）
├── models/all-MiniLM-L6-v2/         # 编码器权重（不入库，见下）
├── indexes/                         # 索引构建产物（不入库，见下）
└── checkpoints/                     # 训练 ckpt + split.json（不入库，见下）
```

## 安装

```bash
pip install -e .
```

## 数据与模型：目录布局与配置

**规范布局**（仓库根下，全部已在 `.gitignore` 中排除，不入库）：

```
termrelay/
├── models/all-MiniLM-L6-v2/         # 稠密编码器权重（本地加载，不走 HF 下载）
├── data/
│   ├── wiki/                        # 段落语料（段落 → pid）
│   ├── twowiki/  musique/  hotpotqa/   # 各数据集（queries 等）
│   └── processed/  indices/         # 中间产物（缓存、索引原始文件）
├── indexes/                         # build_index.py 构建产物：signatures / sparse / dense
└── checkpoints/                     # 训练 ckpt + split.json（含 calibration 段）
```

**配置方式**（`src/` 不读 yaml，由 `scripts/`、`experiments/` 加载，路径相对仓库根）：

- `configs/base.yaml`
  - `encoder.model`：编码器标识，默认 `sentence-transformers/all-MiniLM-L6-v2`，
    脚本实际从 `models/` 下同名目录本地加载
  - `paths.corpus`：段落语料目录（默认 `data/wiki`）
  - `paths.index_dir` / `paths.checkpoints` / `paths.outputs`：构建产物、
    ckpt、输出目录
  - `training`：重训超参（lr / batch_size / epochs / seeds / split）
- `configs/datasets/{twowiki,musique,hotpotqa}.yaml`
  - `path`：数据集目录（如 `data/twowiki/`）
  - `target` / `kappa`：靶定义与 κ（评测口径）
- `configs/methods/*.yaml`：各方法/基线的池参数（不涉数据路径）

**⚠️ 迁移过渡状态**：`scripts/` 与 `src/termrelay/eval/runner.py` 目前仍硬编码
`WQ = D:/工作/2026/07/wqrag`（带"迁移期间临时"注释），权重、ckpt、
`data/processed/*` 实际从旧 wqrag 目录读取。收尾时需把模型/数据拷入上表布局，
并将各脚本 `WQ` 引用切到仓库根，再删硬编码。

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
