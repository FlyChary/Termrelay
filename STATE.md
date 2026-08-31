# TermRelay 迁移状态总账（2026-08-21）

wqrag → termrelay 五步迁移：**全部完成**。旧 `src/wqrag` 与 `scripts/`
暂保留（五步已过，删除另行商议）。

## 各步状态

| 步 | 内容 | 状态 | 验收证据 |
|---|---|---|---|
| 1 | 骨架 + lemma 基线 | ✅ | hotpotqa warmstart 无关 lemma 臂 → All@10 51.0（val 741） |
| 2 | 不变量护栏 | ✅ | pytest 11/11（签名≤30、vocab=并集、seeds⊆V、σ45⊆σ50、All@K 语义、union≥all、pid 空间、冒烟、#9/#10） |
| 3 | BridgeTermScorer + 六维特征 | ✅ | 逐种子：hotpotqa p77 s42/ep5 c_sp=2.740578 → 87.7/83.4；2wiki s42/ep8 c_sp=2.850317 → 57.8/50.3；musique s42/ep7 c_sp=2.692318 → 35.7/24.5（全逐位） |
| 4 | 标签 + 训练代码（免重训） | ✅ | 200 条训练标签逐位复现；target Σ=1 均分；前向反向通、超参一致 |
| 5 | experiments/ 七薄脚本 + 支撑件 | ✅ | 批次 A 全过（下）；批次 B 代码迁完、锚存档 ANCHORS.md、不重跑 |

## Step 5 批次 A（支撑件）验收记录

- **eval/stats.py**：exp78 2Wiki 存量四格 → I = 8.67±0.08（=8.7±0.1），
  per-run CI [8.1,9.2]/[8.1,9.2]/[8.2,9.3] 逐位（scripts/verify_stats_bootstrap.py）
- **eval/runner.py**：step 3 锚三集逐种子复现（上表）+ 选池一致性
  741/741、12576/12576、2417/2417（scripts/verify_runner_step3.py）
- **pool/page_matched.py**：全量 3 集×3 种子页数逐 query×seed 一致——
  hotpot 2223/2223、2wiki 37728/37728、musique 7251/7251（锚逐位），
  shortfall 0，两 B-on 词集 mismatch 0；hotpot 逐种子 n_q 110.8/110.7/110.0
  与 exp78 报告逐字（scripts/verify_page_matched.py）
- **pool/gar.py**：BM25Index + 双图 + 锁步批式 GAR 逐字（图缓存读旧 pkl）；
  锚在 Table 3（gar_headtohead.py）
- **select/heuristics.py**：random/idf-matched/cosine 三臂；对 exp47
  sample_words 250 轮逐词一致；**random 臂宇宙 = scorer top-50**
- **experiments/ablation_axb.py**（纯缓存可跑，已跑）：
  四格均值 hotpot 79.9/80.6/85.9/87.4、2wiki 40.0/42.4/46.9/58.0、
  musique 30.9/32.0/32.9/35.4（A-on 格与论文 33.0 差 0.1 = 舍入口径差）；
  I = 0.85±0.06 / 8.67±0.08 / 1.43±0.24 → 锚 0.9±0.1 / 8.7±0.1 / 1.4±0.2 ✓

## 批次 B 薄脚本（代码已迁，锚见 experiments/ANCHORS.md，未在新框架重跑）

- main_table.py：Table 2 全格（lemma/pure sparse/S/S+qexp/D/D+qexp/h50/h100）
- ablation_axb.py：Table 4 matched-budget 四格 + DiD + bootstrap（已跑，见上）
- ablation_term_source.py：§6.2 六臂（random 从 scorer top-50 抽）
- ablation_qexp_recipe.py：§6.3 四配方 × m45/union（xdata 1k 子集单种子）
- provenance_bridge.py：§6.1 bridge/self-feedback 分类与剔除（诊断性）
- constants_clean.py：§7 新旧常数对照（诊断性）
- gar_headtohead.py：Table 3 GAR 头对头（读 exp46 结果缓存）

## 关键口径定案（跨步引用）

- **round1（特征输入）**= dense@10 ∪ sparse-lemma@10，运行时重建，
  {pid, dense_score|None, sparse_score|None}，pid 字典序（三数据集同构造）
- **HotpotQA 论文面谱系 = warmstart_prf_p77 + c_sp=2.740578**（exp77 干净
  协议，5,998 train 标定；⚠ 不是 p39 + 2.72——均值锚分不出代差，逐种子能）
- 2Wiki/MuSiQue 常数 = 各自 ckpt 根 split.json calibration 段
- 选点：hotpot 家族 argmax dev_all（dev=训练侧 seed-7 切的 666，附录 A
  "held-out tenth of the training side" 表述准确）；xdata 家族 argmax sel_all10
- 验收三原则：逐种子不用均值；差值从未舍入值算；子集/单种子锚别当全量锚
- 报锚格式：`<数据集> <ckpt族> <seed/epoch> <c_sp值> → 指标`

## 验收范围与未重跑项

已在新框架逐位复现：step 1/2/3/4 全部锚 + stats bootstrap + axb 四格/交互。
未重跑（代码就位，锚存档 ANCHORS.md）：main_table 全格、term_source 六臂、
qexp 配方、provenance_bridge、constants_clean、gar_headtohead。

## RM3 / CEQE selector 迁入（2026-08-22，exp81 前置）

迁移（不是重写）自 wqrag scripts/diag_exp79_rm3_selector.py /
diag_exp80_ceqe_selector.py，独立成文件（有文献出处的方法，不与
heuristics.py 消融臂混放）：

- **select/rm3.py**：RM3Selector — score(w) = Σ_{d∈R} ω(d)·tf_lemma(w,d)，
  tf 走批量版过滤（含 _VALID_TOKEN_RE），λ 不进 select（V\S 上 q(w)=0）
- **select/ceqe.py**：CEQESelector(MaxPool) — mention 聚合=sum、词内池化
  =mean、层=official（hs[:-1][-2]）、词片边界回退分块、页嵌入缓存
  （config 键 = model/layer/max_seq_len/dtype）；官方
  get_unique_expansion_terms 整体被 V\S 取代，未迁
- **护栏**：tests/test_invariants.py #11 R = dense@k ∪ sparse-lemma@k
  并集（页数可超 k，与 RRF top-K 判別；融合/RRF 口径在 retrieve/
  fusion.py，不得混用）；#12 批量版过滤严格严于单条版（o'clock 反例）
- **验收**：scripts/verify_rm3_ceqe_sanity.py（同批 100 query，val 741
  按 qid 排序前 100）：三 selector top-5 与旧产物**逐位 100/100**，
  检查值全复现（RM3：0/2、1/0/0、100/100、0/500、双跑 100/100；
  CEQE：0/37、1/2/0、100/100、0/500、双跑 100/100、三方重合
  2.65/0.88/0.84）；pytest 13/13（2026-08-22 本会话已跑，exit=0）
- 验收期 CEQE 页嵌入缓存复用旧仓库 exp80_ceqe_page_terms.pkl（config
  键含 "models/bert-base-uncased" 原始写法，逐字对齐）；全量跑 2wiki/
  musique 时缓存自动在 outputs/.cache/ 新建

## exp81 全量 24 格（2026-08-23 完成）

2 selectors（RM3/CEQE，确定性单次）× 3 datasets × 2 tiers × 2 channels，
报告 = reports/exp81_baselines_full.md（含逐 query JSONL 314,680 行、
补项 oracle 上界、总结判读）。对照侧 = 现有三种子缓存（hotpot p77
c_sp=2.740578 / 2wiki exp50 c_sp=2.850317 / musique exp50 c_sp=2.692318），
对照值与论文表自洽（2wiki S+B 57.5 vs 论文 57.6 = 0.1 舍入口径差）。

Channel B 增益 Δ（A→A+B，All@10）：
| 数据集 | RM3 S/D | CEQE S/D | TR S/D |
|---|---|---|---|
| HotpotQA | 0.0 / +0.2 | +0.2 / +0.5 | +0.8 / +1.5 |
| MuSiQue | +1.2 / +2.1 | +1.1 / +2.1 | +1.3 / +2.5 |
| 2Wiki | +3.1 / +5.1 | +2.8 / +4.7 | +7.2 / +11.1 |

判读（预先说定，三集不一致，如实报）：MuSiQue = 分支 1（机制可迁移，
基线增益与 TR 同量级，RM3≈scorer）；HotpotQA = 分支 2（基线增益明显更小，
B 依赖 scorer 选词）；2Wiki 居中（基线增益可观但约为 TR 一半）。
三集共同事实：Channel B 对基线选词 6/6 正增益（relay 机制非 scorer 专属）；
选词质量 2Wiki/HotpotQA scorer 显著领先、MuSiQue RM3≈scorer＞CEQE；
严格包含律全量不成立、三方覆盖互补（补项：hotpot S 档三方并集覆盖 86.2%
vs scorer 单方 81.4%，D 档 91.1% vs 89.9%）。

下一步：论文 §6.2/§1/§6.1 按判读改写；RM3/CEQE 补进 §6.2 基线行。
