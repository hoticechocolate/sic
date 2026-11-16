"""
날짜별 지표 (메인 README 6.3) — 모델·PER·CLIM 모두 같은 함수로 계산

입력: 예측 1장, 실제 1장 (448×304, 0–1, NaN 허용), 평가 영역(True 칸), 그날 항적 칸
평가하는 칸: 평가 영역 ∩ 예측·실제 둘 다 값이 있는 칸
"""
from __future__ import annotations

import numpy as np

from sic_common import CELL_KM2, ICE


def _ratio(a, b):
    return a / b if b else np.nan


def daily_metrics(pred: np.ndarray, truth: np.ndarray, region: np.ndarray,
                  track_rc: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    ok = region & np.isfinite(pred) & np.isfinite(truth)
    p, t = pred[ok], truth[ok]
    p_ice, t_ice = p >= ICE, t >= ICE          # 얼음 = SIC ≥ 15% (팀 코드 05 방식)

    tp = int((p_ice & t_ice).sum()); tn = int((~p_ice & ~t_ice).sum())
    fp = int((p_ice & ~t_ice).sum()); fn = int((~p_ice & t_ice).sum())
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)
          if np.isfinite(precision) and np.isfinite(recall) and (precision + recall) else np.nan)

    out = dict(
        n_cells=int(ok.sum()),
        iiee_km2=(fp + fn) * CELL_KM2,         # 15% 경계가 어긋난 면적
        iiee_o_km2=fp * CELL_KM2,              # 과대: 예측은 얼음, 실제는 바다
        iiee_u_km2=fn * CELL_KM2,              # 과소: 예측은 바다, 실제는 얼음
        mae_pct=float(np.abs(p - t).mean() * 100) if ok.any() else np.nan,
        bias_pct=float((p - t).mean() * 100) if ok.any() else np.nan,
        sie_diff_km2=(int(p_ice.sum()) - int(t_ice.sum())) * CELL_KM2,   # 예측 − 실제
        accuracy=_ratio(tp + tn, tp + tn + fp + fn), precision=precision, recall=recall, f1=f1,
        tp=tp, tn=tn, fp=fp, fn=fn,
    )

    # 항적 위 SIC 오차: 그날 지나간 칸들의 MAE (같은 칸 한 번, 사용자 결정 2026-11-13)
    out["track_mae_pct"], out["track_n_cells"] = np.nan, 0
    if track_rc is not None and len(track_rc[0]):
        tp_, tt_ = pred[track_rc], truth[track_rc]
        good = np.isfinite(tp_) & np.isfinite(tt_)
        out["track_n_cells"] = int(good.sum())
        if good.any():
            out["track_mae_pct"] = float(np.abs(tp_[good] - tt_[good]).mean() * 100)
    return out


def skill(model_err: float, ref_err: float) -> float:
    """기술 점수 = 1 − 모델 오차 ÷ 기준 오차. 0보다 크면 기준보다 나음."""
    if not np.isfinite(model_err) or not np.isfinite(ref_err) or ref_err == 0:
        return np.nan
    return 1.0 - model_err / ref_err
