"""
기준 예측 PER, CLIM 만들기 (메인 README 4.2 순서 0) — 학습 없음, conda 환경 `seaice`

PER  : 기준일(7/31) 실제 SIC 지도를 예측 기간 내내 그대로 둠
CLIM : 평년 같은 날 = train 기간(1988–2015) 같은 달-일 SIC의 평균 (사용자 결정 2026-11-13)
       - 해마다 결측(NaN)인 칸은 빼고 평균, 모든 해가 결측이면 NaN
       - 2/29는 윤년들만 평균 (8/1~9/30 예측에는 해당 없음)

저장: results\\predictions\\PER_base<기준일>.npz, CLIM_base<기준일>.npz  (형식은 sic_common.py)
      CLIM 평균은 results\\predictions\\clim_cache\\clim_MMDD.npy 로도 남겨 두고 다음에 다시 씀
      (USB 2.0에서 28년치를 다시 읽지 않기 위함)

실행:
    cd /d E:\\daily_cnn_20260901\\daily_sic_cnn\\models\\code
    python run_baselines.py                              # 기준일 2026-07-31, 끝 2026-09-30
    python run_baselines.py --base 2026-07-31 --end 2026-09-30
"""
from __future__ import annotations

import argparse
import datetime as dt
import time

import numpy as np

from sic_common import (BASE_DATE, END_DATE, NX, NY, PRED_DIR, TRAIN, date_range, has_sic,
                        load_sic, parse_date, save_prediction)

CLIM_CACHE = PRED_DIR / "clim_cache"


def clim_for_day(month: int, day: int) -> np.ndarray:
    cache = CLIM_CACHE / f"clim_{month:02d}{day:02d}.npy"
    if cache.exists():
        return np.load(cache)
    s = np.zeros((NY, NX), np.float64)
    n = np.zeros((NY, NX), np.int32)
    used, skipped = [], []
    for y in range(TRAIN[0].year, TRAIN[1].year + 1):
        try:
            d = dt.date(y, month, day)
        except ValueError:                 # 2/29가 없는 해
            continue
        if not (TRAIN[0] <= d <= TRAIN[1]):
            continue
        if not has_sic(d):
            skipped.append(y)
            continue
        a = load_sic(d)
        good = np.isfinite(a)
        s[good] += a[good]
        n[good] += 1
        used.append(y)
    clim = np.where(n > 0, s / np.maximum(n, 1), np.nan).astype(np.float32)
    msg = f"  CLIM {month:02d}-{day:02d}: {len(used)}개 해 평균 ({used[0]}~{used[-1]})" if used else \
          f"  CLIM {month:02d}-{day:02d}: 쓸 수 있는 해 없음"
    if skipped:
        msg += f", 파일 없는 해 {skipped}"
    print(msg)
    CLIM_CACHE.mkdir(parents=True, exist_ok=True)
    np.save(cache, clim)
    return clim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE_DATE.isoformat(), help="기준일 YYYY-MM-DD")
    ap.add_argument("--end", default=END_DATE.isoformat(), help="예측 끝 날짜 YYYY-MM-DD")
    args = ap.parse_args()
    base, end = parse_date(args.base), parse_date(args.end)
    dates = date_range(base + dt.timedelta(days=1), end)
    print(f"기준일 {base}, 예측 {dates[0]} ~ {dates[-1]} ({len(dates)}일)\n")

    if not has_sic(base):
        raise SystemExit(f"[중단] 기준일 {base} SIC 파일이 없습니다")
    per0 = load_sic(base)
    per = np.repeat(per0[None], len(dates), axis=0)
    print(f"PER 저장: {save_prediction('PER', base, dates, per)}")

    t0 = time.time()
    clim = np.stack([clim_for_day(d.month, d.day) for d in dates])
    print(f"CLIM 저장: {save_prediction('CLIM', base, dates, clim)}  ({(time.time() - t0) / 60:.1f}분)")


if __name__ == "__main__":
    main()
