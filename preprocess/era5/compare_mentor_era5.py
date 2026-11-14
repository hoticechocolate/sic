"""
멘토님께 받은 ERA5 파일을 우리가 만든 결과(daily_sic_cnn\\era5_processed\\)와 비교  — conda 환경 `seaice`
검사만 하고 어떤 파일도 바꾸지 않음.

1) 멘토님 파일 구조 출력: 변수, 차원, 단위, 정수 저장 여부, 시간 범위, y 방향(south/north-first)
2) 우리가 이미 만든 달(1988-01~05 등)과 같은 날짜끼리 비교
     - 최대 차이 / 평균 차이 / NaN 위치 불일치
     - 위아래를 뒤집었을 때, 날짜를 하루 밀었을 때도 비교 → 방향·날짜 어긋남을 찾기 위함

실행:
    python compare_mentor_era5.py --file ..\\..\\era5_processed\\tos_era5_arctic25km_daily_1988-2025.nc --var tos
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import netCDF4
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent                     # ...\daily_sic_cnn\preprocess\era5
OURS_DIR = SCRIPT_DIR.parents[1] / "era5_processed"              # ...\daily_sic_cnn\era5_processed


def find_var(ds, want):
    if want in ds.variables:
        return ds[want]
    cands = [v for v in ds.variables.values() if v.ndim == 3]
    if len(cands) == 1:
        print(f"  ※ '{want}' 이름이 없어 3차원 변수 '{cands[0].name}'를 사용")
        return cands[0]
    raise SystemExit(f"'{want}' 변수를 찾지 못함. 3차원 변수: {[v.name for v in cands]}")


def find_coord(ds, names):
    for n in names:
        if n in ds.variables:
            return ds[n]
    return None


def stats(a, b):
    """a = 우리, b = 멘토님"""
    both = np.isfinite(a) & np.isfinite(b)
    nan_mis = int((np.isfinite(a) != np.isfinite(b)).sum())
    ours_only = int((~np.isfinite(a) & np.isfinite(b)).sum())     # 우리만 결측
    mentor_only = int((np.isfinite(a) & ~np.isfinite(b)).sum())   # 멘토님만 결측
    if both.sum() == 0:
        return np.nan, np.nan, nan_mis, 0, ours_only, mentor_only
    d = np.abs(a[both] - b[both])
    return d.max(), d.mean(), nan_mis, int(both.sum()), ours_only, mentor_only


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--var", required=True, help="tos, tas, rlds, rsds, uas, vas")
    args = ap.parse_args()

    ds = netCDF4.Dataset(args.file)
    print("=" * 70)
    print(f"[멘토님 파일] {args.file}")
    print(f"  차원: {{{', '.join(f'{k}={len(v)}' for k, v in ds.dimensions.items())}}}")
    for k, v in ds.variables.items():
        attrs = {a: v.getncattr(a) for a in ("units", "scale_factor", "add_offset", "_FillValue", "long_name")
                 if a in v.ncattrs()}
        print(f"  변수 {k:20s} {str(v.dimensions):28s} {str(v.dtype):8s} {attrs}")
    gl = {a: ds.getncattr(a) for a in ds.ncattrs()}
    if gl:
        print("  전역 속성:")
        for a, val in gl.items():
            print(f"    {a}: {str(val)[:150]}")

    var = find_var(ds, args.var)
    tv = find_coord(ds, ["time", "valid_time"])
    t_units = tv.units
    t_cal = getattr(tv, "calendar", "standard")
    times = netCDF4.num2date(tv[:], t_units, t_cal)
    dates = [dt.date(t.year, t.month, t.day) for t in times]
    print(f"  시간: {len(dates)}일, {dates[0]} ~ {dates[-1]}  (단위 '{t_units}')")
    hours = sorted({(t.hour, t.minute) for t in times[:5]})
    print(f"  시각(앞 5개): {hours}")
    yv = find_coord(ds, ["y", "projection_y_coordinate"])
    flipped = False
    if yv is not None:
        y = np.asarray(yv[:])
        flipped = y[0] > y[-1]
        print(f"  y: {y[0]:.0f} → {y[-1]:.0f}  ({'north-first' if flipped else 'south-first'})")
    else:
        print("  y 좌표 없음 → 방향은 아래 비교로 판단")
    print(f"  {var.name} 모양: {var.shape}")

    # 우리 결과와 비교
    ours = sorted(OURS_DIR.glob(f"{args.var}_arctic25km_daily_*.nc"))
    print("=" * 70)
    print(f"[비교] 우리 결과 {len(ours)}개 달")
    idx = {d: i for i, d in enumerate(dates)}
    for f in ours:
        with netCDF4.Dataset(f) as o:
            od = np.ma.filled(o[args.var][:].astype(np.float64), np.nan)
            odates = [dt.date(1970, 1, 1) + dt.timedelta(days=int(t)) for t in o["time"][:]]
        rows = {"그대로": [], "위아래 뒤집기": [], "하루 앞 날짜": [], "하루 뒤 날짜": []}
        for k, d in enumerate(odates):
            for label, dd, flip in [("그대로", d, False), ("위아래 뒤집기", d, True),
                                    ("하루 앞 날짜", d - dt.timedelta(days=1), False),
                                    ("하루 뒤 날짜", d + dt.timedelta(days=1), False)]:
                if dd not in idx:
                    continue
                m = np.ma.filled(var[idx[dd]].astype(np.float64), np.nan)
                if flipped:
                    m = m[::-1]          # 파일 좌표 기준으로 south-first로 맞춤
                if flip:
                    m = m[::-1]          # 방향 의심 시험
                rows[label].append(stats(od[k], m))
        print(f"\n  {f.name} ({odates[0]}~{odates[-1]}, {len(odates)}일)")
        for label, r in rows.items():
            if not r:
                print(f"    {label:12s}: 비교할 날짜 없음")
                continue
            r = np.array(r, dtype=float)
            print(f"    {label:12s}: 최대 차이 {np.nanmax(r[:, 0]):.4f} | 평균 차이 {np.nanmean(r[:, 1]):.5f} | "
                  f"NaN 위치 불일치(하루 평균) {r[:, 2].mean():.0f}칸 "
                  f"(우리만 결측 {r[:, 4].mean():.0f} / 멘토님만 결측 {r[:, 5].mean():.0f}) | 비교 칸 {r[:, 3].mean():,.0f}")
    print("\n'그대로'가 가장 작으면 같은 날짜·같은 방향. 다른 줄이 더 작으면 방향이나 날짜가 어긋난 것.")
    ds.close()


if __name__ == "__main__":
    main()
