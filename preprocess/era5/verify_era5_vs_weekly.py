"""
ERA5 전처리 결과 검증 (README 7장)  — conda 환경 `seaice`에서 실행

우리가 만든 일별 결과(daily_sic_cnn\\era5_processed\\)를 7일 평균 내서, 기존 seaicedata 주별 파일과 비교한다.
주차 규칙은 DATA_README §4.3 (그해 몇 번째 날 기준 7일씩, 52주차만 8~9일).
검증용으로만 계산하고 모델에는 쓰지 않는다.

실행:
    python verify_era5_vs_weekly.py --month 1988-01
    → 그 달 안에 7일이 다 들어 있는 주차만 비교 (1988-01이면 3주차 1/15~21, 4주차 1/22~28)

보는 것 (변수마다):
- 최대 차이 / 평균 차이 : 값이 같은지 (기존 파일도 정수 저장이라 0.005~0.01 정도 차이는 정상)
- NaN 위치 불일치 칸 수  : 육지·결측 위치가 같은지 (0이어야 정상)
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import netCDF4
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR.parents[1] / "era5_processed"
WEEKLY_DIR = SCRIPT_DIR.parents[3] / "seaicedata" / "data" / "weekly"
OURS = ["tos", "tas", "rlds", "rsds", "uas", "vas"]


def read_ours(var, year, month):
    p = OUT_DIR / f"{var}_arctic25km_daily_{year}-{month:02d}.nc"
    with netCDF4.Dataset(p) as ds:
        data = np.ma.filled(ds[var][:].astype(np.float64), np.nan)   # 자동으로 scale/offset 적용
        days = [dt.date(1970, 1, 1) + dt.timedelta(days=int(t)) for t in ds["time"][:]]
    return data, days


def week_days(year, week):
    first = dt.date(year, 1, 1) + dt.timedelta(days=7 * (week - 1))
    last = dt.date(year, 12, 31) if week == 52 else first + dt.timedelta(days=6)
    return [first + dt.timedelta(days=i) for i in range((last - first).days + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", required=True, help="YYYY-MM")
    args = ap.parse_args()
    y, m = map(int, args.month.split("-"))

    for var in OURS:
        data, days = read_ours(var, y, m)
        have = set(days)
        wf = WEEKLY_DIR / f"{var}_arctic25km_weekly_1988-2025.nc"
        with netCDF4.Dataset(wf) as ds:
            years = np.asarray(ds["year"][:])
            weeks = np.asarray(ds["week"][:])
            yflip = np.asarray(ds["y"][:])
            for w in range(1, 53):
                wd = week_days(y, w)
                if not all(d in have for d in wd):
                    continue
                idx = np.where((years == y) & (weeks == w))[0]
                if idx.size == 0:
                    print(f"{var} {y}년 {w}주차: 기존 파일에 없음")
                    continue
                ref = np.ma.filled(ds[var][int(idx[0])].astype(np.float64), np.nan)
                if yflip[0] > yflip[-1]:
                    ref = ref[::-1]
                sel = [days.index(d) for d in wd]
                mine = data[sel].mean(axis=0)   # 산술평균, NaN은 NaN으로 남음 (§4.3 ②)
                both = np.isfinite(mine) & np.isfinite(ref)
                nan_mismatch = int((np.isfinite(mine) != np.isfinite(ref)).sum())
                diff = np.abs(mine[both] - ref[both])
                print(f"{var:4s} {y}년 {w:2d}주차 ({wd[0]:%m/%d}~{wd[-1]:%m/%d}) | "
                      f"최대 차이 {diff.max():.4f} | 평균 차이 {diff.mean():.5f} | "
                      f"NaN 위치 불일치 {nan_mismatch}칸 | 비교 칸 {both.sum():,}")


if __name__ == "__main__":
    main()
