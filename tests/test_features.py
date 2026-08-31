"""特征测试（护栏，迁 scorer 前先立）。

#9  六维归一化后落在 [0,1]（cos_qw 允许 [-1,1]）
#10 NormConstants 写入 ckpt 再读出后逐位相同

依赖 termrelay.select.features 的 step 3 符号（word_features_extreme /
norm_constants_from_ckpt）：在场时跑，缺席时 skip（占位模块只有 docstring）。
#10 的 torch 往返机制测试不依赖 step 3 符号，现在即可跑。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# step 3 迁入 select/features.py（含 word_features_extreme / NormConstants）
# 后自动启用。注意：step 1 已建 select/features.py 占位（仅 docstring），
# 故不能靠 importorskip 判断"是否迁入"，需显式检查 step 3 的符号是否在场。
from termrelay.select import features  # noqa: E402


def _step3_ready() -> bool:
    """step 3 的 #9 依赖符号是否在场（word_features_extreme）。"""
    return hasattr(features, "word_features_extreme")


# =====================================================================
# #9 六维归一化范围
# =====================================================================
@pytest.mark.skipif(not _step3_ready(),
                    reason="word_features_extreme 未迁入（step 3）")
def test_six_dim_normalized_range():
    """不变量 9：五维 ∈ [0,1]（min-max / 常数归一），cos_qw ∈ [-1,1]。

    用极端 fixture（df=1 的最稀有词、kb=0 的词、正交 query/word 向量）
    逼出归一化的边界值。
    """
    # 极端输入：idf 取最大（df=1）、kb 取 0、dense/sparse 分 0、
    # cos_qw 取 -1（完全反平行）
    q_emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    w_emb = np.array([-1.0, 0.0, 0.0], dtype=np.float32)  # cos = -1
    feats = features.word_features_extreme(
        q_emb=q_emb, w_emb=w_emb,
        df=1, pool_size=100, kb_score=0.0,
        dense_score=0.0, sparse_score=0.0,
    )
    assert feats.shape[-1] == 6, "[不变量9违反] 特征维数 ≠ 6"
    dims = ("log_idf", "pool_df", "max_dense", "max_sparse", "kb_max",
            "cos_qw")
    for i, name in enumerate(dims):
        v = float(feats[i])
        if name == "cos_qw":
            assert -1.0 - 1e-6 <= v <= 1.0 + 1e-6, (
                f"[不变量9违反] cos_qw = {v} 超出 [-1,1]"
            )
        else:
            assert 0.0 - 1e-6 <= v <= 1.0 + 1e-6, (
                f"[不变量9违反] {name} = {v} 超出 [0,1]"
            )


# =====================================================================
# #10 NormConstants 随 checkpoint 往返，逐位相同
# =====================================================================
def test_norm_constants_ckpt_roundtrip(tmp_path):
    """不变量 10：NormConstants 写 ckpt 再读出，逐位相同（不重标定）。

    机制测试（不依赖 features 模块）：按 step 3 约定的 ckpt 结构
    {"qhead_state": ..., "norm_constants": {...}} 做 torch 往返。
    """
    import torch

    consts = {
        "c_idf": np.float32(11.413),
        "c_kb": np.float32(0.8687),
        "c_sp": np.float32(2.72),
    }
    ckpt = {
        "qhead_state": {"fc1.weight": torch.zeros(256, 1158)},
        "norm_constants": {k: np.asarray(v) for k, v in consts.items()},
    }
    path = tmp_path / "ckpt.pt"
    torch.save(ckpt, str(path))
    loaded = torch.load(str(path), map_location="cpu", weights_only=False)

    for k, v in consts.items():
        out = loaded["norm_constants"][k]
        assert np.array_equal(np.asarray(out), np.asarray(v)), (
            f"[不变量10违反] NormConstants {k} 往返不一致: "
            f"{v} → {out}"
        )

    # features 在场时，额外验证 from_checkpoint 读出的常数与 ckpt 一致
    from_checkpoint = getattr(features, "norm_constants_from_ckpt", None)
    if from_checkpoint is not None:
        nc = from_checkpoint(str(path))
        for k in consts:
            v = getattr(nc, k, None)
            assert v is not None, (
                f"[不变量10违反] NormConstants 缺字段 {k}"
            )
            assert np.array_equal(np.asarray(v), np.asarray(consts[k])), (
                f"[不变量10违反] from_checkpoint 读出 {k}={v} ≠ {consts[k]}"
            )
