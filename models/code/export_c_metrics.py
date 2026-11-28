"""
대표 모델 C의 날짜별 성능 지표를 CSV 하나로 정리 (사용자 결정 2026-11-28)

대상
    모델: C = CNN3_r10_doy (best.pt, epoch 28), 비교 기준 PER·CLIM
    연도: val 2016–2020 + test 2021–2025 (사용자 결정: val·test 기간만)
    날짜: 각 해 기준일 7/31 → 8/1 ~ 9/30 (61일), 하루 한 줄 → 10년 × 61일 = 610줄
    주의: val 해는 epoch을 고를 때 쓴 해라 좋게 나오는 쪽으로 치우침. 공정한 비교는 test

지표 (evaluate_predictions.py와 같은 계산: metrics.py daily_metrics, 평가 영역 6.1)
    MAE·편향(%p), IIEE·과대·과소(km²), SIE 차이(km²), 정확도·정밀도·재현율·F1 (15% 기준)
    + 평가 영역 안 예측 SIE·관측 SIE (km², 15% 이상 칸 넓이)
    + PER·CLIM의 MAE·IIEE, PER·CLIM 대비 기술 점수 (1 − C 오차 ÷ 기준 오차, 0보다 크면 C가 나음)
    항적 위 MAE는 넣지 않음 (항적은 2026에만 있음)
    관측이 없는 날은 줄을 남기고 지표 칸은 비움 (obs_available = 0)

입력 (먼저 있어야 함)
    ../../results/predictions/{CNN3_r10_doy, PER, CLIM}_base<YYYY>0731.npz

학습 기록 (사용자 결정 2026-11-28: 재학습 기록으로)
    ../trained/CNN3_r10_doy_v61/history.csv 를 그대로 복사 — C와 같은 설정·같은 시드로 다시 학습한 것 (2단계 보고서 2장)
    epoch마다 train·val 손실이 원래 C와 같고, 61일 val MAE·IIEE가 더 있음

저장
    ../../results/comparison/C_daily_metrics_2016_2025.csv   (엑셀에서 한글이 깨지지 않게 utf-8-sig)
    ../../results/comparison/C_training_history.csv           (CNN3_r10_doy_v61/history.csv 복사)

실행 (서버)
    cd /workspace/dlwjdwn/daily_cnn_20260901/daily_sic_cnn/models/code
    python -u export_c_metrics.py
"""
from __future__ import annotations

import csv
import datetime as dt
import shutil

import numpy as np

from metrics import daily_metrics, skill
from sic_common import CELL_KM2, COMP_DIR, EXP_DIR, has_sic, load_eval_region, load_prediction, load_sic, pred_path

MODEL = "CNN3_r10_doy"
HISTORY = EXP_DIR / "models" / "trained" / "CNN3_r10_doy_v61" / "history.csv"   # 재학습 기록
REFS = ["PER", "CLIM"]
YEARS = list(range(2016, 2026))
PERIOD = {y: ("val" if y <= 2020 else "test") for y in YEARS}
METRICS = ["n_cells", "mae_pct", "bias_pct", "iiee_km2", "iiee_o_km2", "iiee_u_km2", "sie_diff_km2",
           "accuracy", "precision", "recall", "f1", "tp", "tn", "fp", "fn"]


def main():
    region = load_eval_region()
    rows = []
    for y in YEARS:
        base = dt.date(y, 7, 31)
        preds = {}
        for m in [MODEL] + REFS:
            p = pred_path(m, base)
            if not p.exists():
                raise SystemExit(f"[중단] {p.name} 없음 → 먼저 예측 (C: train_cnn.py --predict-only, PER·CLIM: run_baselines.py)")
            preds[m] = load_prediction(p)
        n_obs = 0
        for i in range(61):
            d = base + dt.timedelta(days=i + 1)
            r = dict(model="C", model_name=MODEL, year=y, period=PERIOD[y], base_date=base.isoformat(),
                     date=d.isoformat(), lead_day=i + 1, obs_available=int(has_sic(d)))
            if has_sic(d):
                n_obs += 1
                obs = load_sic(d)
                ms = {m: daily_metrics(pr["sic"][pr["dates"].index(d)], obs, region) for m, pr in preds.items()}
                c = ms[MODEL]
                r.update({k: c[k] for k in METRICS})
                r["sie_pred_km2"] = (c["tp"] + c["fp"]) * CELL_KM2
                r["sie_obs_km2"] = (c["tp"] + c["fn"]) * CELL_KM2
                for ref in REFS:
                    r[f"{ref}_mae_pct"] = ms[ref]["mae_pct"]
                    r[f"{ref}_iiee_km2"] = ms[ref]["iiee_km2"]
                    r[f"skill_MAE_vs_{ref}"] = skill(c["mae_pct"], ms[ref]["mae_pct"])
                    r[f"skill_IIEE_vs_{ref}"] = skill(c["iiee_km2"], ms[ref]["iiee_km2"])
            rows.append(r)
        print(f"[{y}] {PERIOD[y]:4s} 61일 중 관측 있는 날 {n_obs}일")

    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    COMP_DIR.mkdir(parents=True, exist_ok=True)
    out = COMP_DIR / "C_daily_metrics_2016_2025.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[저장] {out}  ({len(rows)}줄, 열 {len(fields)}개)")

    for per in ["val", "test"]:
        rr = [r for r in rows if r["period"] == per and r["obs_available"]]
        print(f"  {per:4s} 61일·5개 해 평균: MAE {np.mean([r['mae_pct'] for r in rr]):.2f}%p, "
              f"IIEE {np.mean([r['iiee_km2'] for r in rr]) / 1e6:.3f}백만 km²")

    if not HISTORY.exists():
        raise SystemExit(f"[중단] {HISTORY} 없음")
    out_h = COMP_DIR / "C_training_history.csv"
    shutil.copyfile(HISTORY, out_h)
    print(f"[저장] {out_h}  (학습 기록, {HISTORY.parent.name}, epoch {sum(1 for _ in open(HISTORY, encoding='utf-8')) - 1}개)")


if __name__ == "__main__":
    main()
