"""
바람(uas, vas) 차이 진단  — conda 환경 `seaice`에서 실행, 검사만 하고 데이터는 바꾸지 않음

verify_era5_vs_weekly.py에서 uas/vas 최대 차이가 크게 나온 원인을 찾기 위한 코드.
우리 일별 결과의 7일 평균과 기존 seaicedata 주별 파일을 칸마다 비교해서

1) 차이가 큰 칸이 몇 개인지
2) 어느 위도대·경도에 있는지 (북극점 근처? 날짜변경선 근처?)
3) 풍속(크기)은 맞는데 방향만 틀린지
     → 풍속이 맞으면: 회전각 문제 / 풍속도 틀리면: 재격자화·경도 처리 문제
4) 차이 지도 그림 (diagnose_wind_<월>.png, 이 폴더에 저장)

실행:
    python diagnose_wind_vs_weekly.py --month 1988-01
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent                     # ...\preprocess\era5
OUT_DIR = SCRIPT_DIR.parents[1] / "era5_processed"
SEAICE = SCRIPT_DIR.parents[3] / "seaicedata" / "data"
BIG = 1.0          # m/s, 이보다 크면 "차이가 큰 칸"
CROP = dict(c0=44, c1=261, r0=127, r1=311)   # README 6.1 확대 영역

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def south_first(arr, y):
    return arr[..., ::-1, :] if y[0] > y[-1] else arr


def read_ours(var, y, m):
    with netCDF4.Dataset(OUT_DIR / f"{var}_arctic25km_daily_{y}-{m:02d}.nc") as ds:
        data = np.ma.filled(ds[var][:].astype(np.float64), np.nan)
        days = [dt.date(1970, 1, 1) + dt.timedelta(days=int(t)) for t in ds["time"][:]]
    return data, days


def week_days(year, week):
    first = dt.date(year, 1, 1) + dt.timedelta(days=7 * (week - 1))
    last = dt.date(year, 12, 31) if week == 52 else first + dt.timedelta(days=6)
    return [first + dt.timedelta(days=i) for i in range((last - first).days + 1)]


def read_weekly(var, year, week):
    with netCDF4.Dataset(SEAICE / "weekly" / f"{var}_arctic25km_weekly_1988-2025.nc") as ds:
        idx = np.where((np.asarray(ds["year"][:]) == year) & (np.asarray(ds["week"][:]) == week))[0]
        if idx.size == 0:
            return None
        ref = np.ma.filled(ds[var][int(idx[0])].astype(np.float64), np.nan)
        return south_first(ref, np.asarray(ds["y"][:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", required=True, help="YYYY-MM")
    args = ap.parse_args()
    y, m = map(int, args.month.split("-"))

    with netCDF4.Dataset(SEAICE / "masks" / "land_mask.nc") as ds:
        yy = np.asarray(ds["y"][:])
        lat = south_first(np.asarray(ds["lat"][:]), yy)
        lon = south_first(np.asarray(ds["lon"][:]), yy)

    u_d, days = read_ours("uas", y, m)
    v_d, _ = read_ours("vas", y, m)
    have = set(days)
    weeks = [w for w in range(1, 53) if all(d in have for d in week_days(y, w))]

    maps = []
    for w in weeks:
        sel = [days.index(d) for d in week_days(y, w)]
        u1, v1 = u_d[sel].mean(0), v_d[sel].mean(0)
        u0, v0 = read_weekly("uas", y, w), read_weekly("vas", y, w)
        if u0 is None:
            continue
        ok = np.isfinite(u1) & np.isfinite(v1) & np.isfinite(u0) & np.isfinite(v0)
        du, dv = np.abs(u1 - u0), np.abs(v1 - v0)
        dmax = np.where(ok, np.maximum(du, dv), np.nan)
        s1, s0 = np.hypot(u1, v1), np.hypot(u0, v0)
        dspeed = np.abs(s1 - s0)
        ang = np.degrees(np.arctan2(u1 * v0 - v1 * u0, u1 * u0 + v1 * v0))   # 방향 차이 (도)
        big = ok & (dmax > BIG)

        print(f"\n===== {y}년 {w}주차 ({week_days(y, w)[0]:%m/%d}~{week_days(y, w)[-1]:%m/%d}) =====")
        print(f"비교 칸 {ok.sum():,} | 차이 > {BIG} m/s 인 칸: {big.sum():,}")
        if big.sum():
            print(f"  그 칸들의 풍속 차이: 최대 {dspeed[big].max():.3f}, 평균 {dspeed[big].mean():.3f} m/s")
            print(f"  그 칸들의 방향 차이: 최대 {np.abs(ang[big]).max():.1f}°, 평균 {np.abs(ang[big]).mean():.1f}°")
            print(f"  날짜변경선 근처(|경도|>175°): {(big & (np.abs(lon) > 175)).sum()}칸")
            print("  위도대별 칸 수:")
            for lo_, hi_ in [(30, 60), (60, 70), (70, 80), (80, 85), (85, 88), (88, 90.1)]:
                n = (big & (lat >= lo_) & (lat < hi_)).sum()
                print(f"    {lo_:>4}~{min(hi_, 90):>4}°N : {n}")
            inside = big[CROP["r0"]:CROP["r1"] + 1, CROP["c0"]:CROP["c1"] + 1].sum()
            print(f"  확대 영역(README 6.1) 안: {inside}칸")
            order = np.argsort(-np.nan_to_num(dmax[big]))[:15]
            rr, cc = np.where(big)
            print("  차이가 가장 큰 칸 15개 (행, 열, 위도, 경도 | 우리 u,v | 기존 u,v | 방향차)")
            for k in order:
                r, c = rr[k], cc[k]
                print(f"    ({r:3d},{c:3d}) {lat[r, c]:6.2f}N {lon[r, c]:8.2f}E | "
                      f"{u1[r, c]:6.2f},{v1[r, c]:6.2f} | {u0[r, c]:6.2f},{v0[r, c]:6.2f} | {ang[r, c]:7.1f}°")
        maps.append((w, dmax))

    if maps:
        fig, axs = plt.subplots(1, len(maps), figsize=(6 * len(maps), 8))
        axs = np.atleast_1d(axs)
        for ax, (w, dmap) in zip(axs, maps):
            im = ax.imshow(dmap, origin="lower", cmap="magma", vmin=0, vmax=5)
            ax.contour(lat, levels=[60, 70, 80, 88], colors="white", linewidths=0.5)
            ax.add_patch(plt.Rectangle((CROP["c0"], CROP["r0"]), CROP["c1"] - CROP["c0"],
                                       CROP["r1"] - CROP["r0"], fill=False, ec="cyan", lw=1))
            ax.set_title(f"{y}년 {w}주차  바람 차이 max(|Δu|,|Δv|)")
            ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=list(axs), fraction=0.03, label="m/s (5 이상은 같은 색)")
        out = SCRIPT_DIR / f"diagnose_wind_{y}-{m:02d}.png"
        fig.savefig(out, dpi=120, bbox_inches="tight")
        print(f"\n그림 저장: {out}  (흰 선: 위도 60/70/80/88°N, 하늘색 상자: 확대 영역)")


if __name__ == "__main__":
    main()
