# 七个薄脚本的锚（逐字核对自论文源文件 termrelay.tex，2026-08-21）

## 全局口径
- 总体：HotpotQA val 741 / 2Wiki dev 12,576 / MuSiQue dev 2,417
- 种子：42/43/44，mean±SD 用 ddof=0
- HotpotQA 谱系：**p77 + c_sp=2.740578**（不是 p39 + 2.72）
- 2Wiki/MuSiQue：常数来自各自 split.json 的 calibration 段
- 差值从**逐种子未舍入值**算，与"舍入后均值相减"可差 0.1
- **验收用逐种子，不用均值**——均值会吸收配置代差（p39+2.72 与 p77+2.7406
  的三种子均值都是 87.4，只有 s42 的 87.6 vs 87.7 才暴露）

逐种子验收锚：
  hotpotqa p77 s42/ep5 c_sp=2.740578 → All@10 87.7 / All@5 83.4
  2wiki s42 → All@10 57.8 / All@5 50.3
  musique s42 → All@10 35.7 / All@5 24.5

报锚格式：`<数据集> <ckpt族> <seed/epoch> <c_sp值> → 指标`
只报数字不报谱系视为未通过。

---

## 1. main_table.py —— Table 2（All@10，三种子 mean±SD）

| 配置 | HotpotQA | 2Wiki | MuSiQue |
|---|---|---|---|
| lemma baseline | 51.0 | 24.3 | 6.8 |
| pure sparse | 64.3±0.5 | 47.6±0.2 | 18.8±1.0 |
| TermRelay-S | 79.5±0.2 | 50.3±0.3 | 29.8±0.8 |
| TermRelay-D | 85.9±0.2 | 46.9±0.2 | 33.0±0.3 |
| TermRelay-S + qexp | 80.3±0.3 | **57.6±0.4** | 31.1±1.4 |
| TermRelay-D + qexp | **87.4±0.3** | 58.0±0.3 | **35.4±0.5** |
| pages (S / D) | 46.8 / 110.5 | 47.4 / 116.6 | 46.8 / 108.4 |

⚠ 2Wiki 的 TermRelay-D (46.9) **低于** TermRelay-S (50.3)——这是论文
  "深层池在 2Wiki 上净有害"结论的来源，不是笔误。加 qexp 后才反转
  （57.6 → 58.0）。脚本产出时别当异常处理。

深浅档差（**仅 +qexp 下成立**）：7.1 / 0.4 / 4.3

---

## 2. ablation_axb.py —— Table 4（matched budget，All@10，三种子均值）

| Dataset | A off/B off | A off/B on | A on/B off | A on/B on | inter. |
|---|---|---|---|---|---|
| HotpotQA | 79.9 | 80.6 | 85.9 | 87.4 | 0.9 ± 0.1 |
| 2Wiki | 40.0 | 42.4 | 46.9 | **58.0** | **8.7 ± 0.1** |
| MuSiQue | 30.9 | 32.0 | 33.0 | 35.4 | 1.4 ± 0.2 |

per-run bootstrap 95% CI（stats.py 的验收锚）：
  2Wiki [8.1, 9.2] / [8.1, 9.2] / [8.2, 9.3]
  MuSiQue 三个全不含 0
  HotpotQA 三个中一个含 0

⚠ 交互**逐 run 算再平均**；从四格均值相减会得 0.8/8.7/1.3（各差 0.1）
⚠ 页数逐 query 一致：2wiki 37728/37728、hotpot 2223/2223、musique 7251/7251
⚠ 两个 B-on 格词集 mismatch = 0

未匹配（自然系统，仅作对照，不在论文表中）：
  HotpotQA 77.6/78.1/85.9/87.4 → I=1.0
  2Wiki 39.6/41.7/46.9/58.0 → I=9.0
  MuSiQue 30.2/30.9/33.0/35.4 → I=1.7

---

## 3. ablation_term_source.py —— §6.2 六臂（HotpotQA，All@5，浅/深两档）

| 臂 | 浅层 | 深层 |
|---|---|---|
| seeds-only | 68.7 | 73.8 |
| random（从 **scorer 的 top-50** 抽） | 67.7 | 75.4 |
| IDF-matched random | 67.0 | 74.5 |
| query-cosine | 64.1 | 74.5 |
| **TermRelay** | **75.2** | **80.9** |

TermRelay 增益：整体 **+6.5 / +7.1**；seed-unsolved 层 **+13.3 / +14.7**
判读：浅层所有启发式不优于"什么都不加"；深层无一超过 1.6 分

⚠ random 臂从 **scorer 的 top-50** 抽，不是 V\S 均匀抽（旧实现如此是
  为了让对比更难）

---

## 4. ablation_qexp_recipe.py —— §6.3 配方

new-only（question ⊕ 非种子 top-5）在 6 个配置上一致最优。
重复注入 seeds 有害：−1.2 到 −5.2。
qexp 成本占重排段 2–8%。

⚠ 该消融在 2Wiki/MuSiQue 的 **1,000 条子集**上做，**单种子**

---

## 5. provenance_bridge.py —— §6.1（2Wiki，单种子，gold 反事实）

top-5 构成（每 query 均值）：bridge **0.5** / self-feedback **1.9**
移除 bridge（**1.7** 词/query）：−**20.2**（浅）/ −**20.3**（深）
移除 self-feedback（**17.5** 词/query）：−**3.3** / −**5.2**
每词影响比 ≈ **60×**
MuSiQue：**87%** 的 bridge 词来自第一跳 gold 页，该页仅 **1%** 未被检索到
bridge 计数在"全部靶已入池"与"全部未入池"时为零，只在中间态上升

反事实替换（§7）：改善:变差 ≈ **15:1**；oracle 上界 **+12.5**（浅）/
**+10.4**（深），**单种子**

⚠ 诊断性，产物不进主表

---

## 6. constants_clean.py —— exp77 对照

c_sp：2.72（741-val 标定，旧）→ **2.740578**（5,998 train 标定）
切分：**5,998** 优化 + c_sp 拟合 / **666** 选点 / **741** 评估，三者互斥
主表 12 格中 11 格 |Δ|≤0.3
唯一超 ±0.4：pure-sparse All@5（+1.5，已核实为双向翻转抖动，a=70/b=103）
AUC ±0.001、零样本迁移 ±0.2

⚠ 诊断性，产物不进主表

---

## 7. gar_headtohead.py —— Table 3（HotpotQA，All@5 / uns5，含延迟）

| Configuration | Pages | ms/q | All@5 | uns5 |
|---|---|---|---|---|
| TermRelay-S | 46.8 | 110.7 | 75.2±0.4 | 51.7±0.8 |
| **GAR, shallow budget** | **47.0** | 181.3 | 74.1 | 50.0 |
| TermRelay-D | 110.5 | 253.8 | 80.9±0.3 | 63.8±0.4 |
| **GAR, deep budget** | **111.0** | 327.9 | 76.5 | 55.5 |

GAR 图邻居命中（第二靶）：相似半区 **56.4%** → 不相似半区 **13.8%**
同一分层下 TermRelay 池覆盖只从 **84.0** 降到 **74.6**
Jaccard 17.2%

⚠ 延迟仅**同表内**可比；GAR 单次运行，无 SD

---

## 其他可能被脚本用到的数

池覆盖率（深层）：89.5 / 67.3 / 55.0
headroom：3.6 / 20.4 / 22.0
守恒律（**HotpotQA 全量 val、另两集 1k 子集、单种子**）：
  coverage gain +8.0 / +4.0 / +7.0
  ranking loss −1.1 / −5.0 / −3.2
  net +6.9 / −1.8 / +3.5
  survival 98.0→96.7（HotpotQA）/ 78.0→70.0（2Wiki）/ 75.1→66.4（MuSiQue）
scorer 词级 AUC（口径 A，val 741，per-query 均）：0.841±0.002
P@1：14.8%
MuSiQue hop 梯度（**全量三种子**）：+3.65 / +1.58 / −0.16
四跳无可改善词：45.7%（全量 dev 的 4-hop 子群，n=405）
McNemar：18.4 / 18.6 / 19.4

---

## 三条使用原则
1. **验收用逐种子，不用均值**——均值吸收配置代差
2. **差值从未舍入值算**——交互项、深浅档差皆然，与舍入后相减可差 0.1
3. **标了子集/单种子的项别当全量锚**——qexp 配方、provenance、守恒律的
   2Wiki/MuSiQue 都是 1k 子集单种子，拿它们对全量永远对不上
