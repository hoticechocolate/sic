"""
학습용 캐시 만들기 (메인 README 4.6 A1·A2·A4·A5) — 서버에서 한 번 실행

.nc 파일들(SIC 일별 14,148개 + ERA5 멘토님 1988–2025 + 우리 2026 달별)을
날짜 한 줄로 맞춰서 16비트 .npy로 저장한다. 학습 코드는 이 캐시만 읽는다.

    입력  ../raw_sic_daily/sic_psn25_YYYYMMDD_*.nc
          ../era5_processed/<변수>_era5_arctic25km_daily_1988-2025.nc   (멘토님)
          ../era5_processed/<변수>_arctic25km_daily_2026-MM.nc          (우리)
    출력  ../cache/   (.gitignore의 cache/ 규칙으로 GitHub에 안 올라감)
          dates.npy            (T,)  int32   1970-01-01부터 며칠째 (1988-01-14 ~ 2026-10-10)
          sic.npy              (T, 448, 304) float16  0–1 그대로 (정규화 안 함, README 4.4), 결측 NaN 유지
          sic_available.npy    (T,)  bool    그날 SIC 파일이 있으면 True (A4)
          <변수>.npy           (T, 448, 304) float16  train 평균·표준편차로 정규화한 값
          era5_available.npy   (T,)  bool    그날 ERA5 6종이 모두 있으면 True
          tos_valid.npy        (448, 304) uint8  tos 원래 값이 있는 칸 1, 채운 칸 0 (A5 "tos 있음" 채널)
          norm_stats.json      변수별 평균·표준편차·단위 (train 1988-01-14 ~ 2015-12-31)
          cache_info.json      만든 날, 기간, 빠진 날짜, 확인 결과

처리 규칙 (README)
- 격자 448×304, south-first (SIC 원본은 north-first → 뒤집음)
- SIC: scale 0.01 적용, _FillValue·범위 밖 → NaN. 정규화하지 않음 (4.4)
- ERA5 정규화: 변수마다 숫자 하나씩(평균·표준편차), train 기간의 값이 있는 칸만으로 계산 (3장, 4.4)
- tos: 통계는 채우기 **전** 값으로 계산 → 결측 칸을 어는점 −1.8 ℃(271.35 K)로 채움 → 정규화 (A5)
- ERA5가 없는 날(파일 없음)은 그날 전체 NaN으로 두고 era5_available=False

실행 (서버, conda/파이썬에 numpy·netCDF4 필요):
    cd /workspace/dlwjdwn/daily_cnn_20260901/daily_sic_cnn/preprocess
    python build_cache.py                 # SIC + ERA5 전부 (처음 한 번)
    python build_cache.py --part sic      # SIC만 다시
    python build_cache.py --part era5     # ERA5만 다시 (정규화 통계도 다시 계산)

메모리: ERA5 한 변수를 32비트로 통째로 올려서 처리 → 약 8 GB씩 (서버 RAM 충분, README 4.6 A1)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import time
from pathlib import Path

import numpy as np

# ── 경로 (코드 위치 기준, README 1.4) ─────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent          # ...\daily_sic_cnn\preprocess
EXP_DIR = SCRIPT_DIR.parent                            # ...\daily_sic_cnn
SIC_DIR = EXP_DIR / "raw_sic_daily"
ERA5_DIR = EXP_DIR / "era5_processed"
CACHE_DIR = EXP_DIR / "cache"

# ── 고정값 (README) ──────────────────────────────────────────────
NY, NX = 448, 304
START = dt.date(1988, 1, 14)
END = dt.date(2026, 10, 10)
TRAIN = (dt.date(1988, 1, 14), dt.date(2015, 12, 31))          # 5장
VARS = ["tos", "tas", "rlds", "rsds", "uas", "vas"]
TOS_FREEZE_K = 271.35                                          # −1.8 ℃ (A5)
EPOCH = dt.date(1970, 1, 1)
SIC_RE = re.compile(r"^sic_psn25_(\d{8})_([A-Za-z0-9]+)_(.+)\.nc$")


def date_range(d0, d1):
    return [d0 + dt.timedelta(days=i) for i in range((d1 - d0).days + 1)]


# ── 파일 읽기 (테스트에서 바꿔 끼울 수 있게 함수로 분리) ──────────
def read_sic_file(p: Path) -> np.ndarray:
    """SIC 하루 (448×304, 0–1, south-first, 결측 NaN). 0단계 sic_common.load_sic와 같은 규칙."""
    import netCDF4
    with netCDF4.Dataset(p) as ds:
        v = ds["cdr_seaice_conc"]                  # scale 0.01, _FillValue 255, valid_range 자동 적용
        a = np.ma.filled(v[0] if v.ndim == 3 else v[:], np.nan).astype(np.float32)
        y = np.asarray(ds["y"][:])
    if y[0] > y[-1]:
        a = a[::-1, :]
    if a.shape != (NY, NX):
        raise SystemExit(f"[중단] {p.name} 모양이 다름: {a.shape}")
    return a


def read_era5_file(p: Path, var: str, chunk: int = 366):
    """ERA5 파일 하나 → (날짜 목록, 단위, 조각 생성기). 조각마다 (시작 번호, 배열 float32 south-first)."""
    import netCDF4
    ds = netCDF4.Dataset(p)
    if var not in ds.variables:
        ds.close()
        raise SystemExit(f"[중단] {p.name}에 '{var}' 변수가 없음: {list(ds.variables)}")
    v = ds[var]
    tv = ds["time"] if "time" in ds.variables else ds["valid_time"]
    times = netCDF4.num2date(tv[:], tv.units, getattr(tv, "calendar", "standard"))
    dates = [dt.date(t.year, t.month, t.day) for t in times]
    if "y" not in ds.variables:
        ds.close()
        raise SystemExit(f"[중단] {p.name}에 y 좌표가 없어 방향을 알 수 없음 → 확인 필요")
    y = np.asarray(ds["y"][:])
    flip = y[0] > y[-1]
    units = getattr(v, "units", "")

    def chunks():
        try:
            for i in range(0, len(dates), chunk):
                a = np.ma.filled(v[i:i + chunk], np.nan).astype(np.float32)
                if flip:
                    a = a[:, ::-1, :]
                yield i, a
        finally:
            ds.close()

    if v.shape[1:] != (NY, NX):
        ds.close()
        raise SystemExit(f"[중단] {p.name} 모양이 다름: {v.shape}")
    return dates, units, chunks()


# ── SIC ──────────────────────────────────────────────────────────
def build_sic(dates):
    idx = {}
    for p in SIC_DIR.glob("sic_psn25_*.nc"):
        m = SIC_RE.match(p.name)
        if m:
            idx[dt.datetime.strptime(m.group(1), "%Y%m%d").date()] = p
    print(f"[SIC] 파일 {len(idx):,}개 찾음 ({SIC_DIR})")
    icdr = sorted(d for d, p in idx.items() if "icdr" in p.name.lower())
    if icdr:
        print(f"  [알림] 근실시간판(icdr) 파일 {len(icdr)}개: {icdr[0]} ~ {icdr[-1]} (README 7장)")

    out = np.lib.format.open_memmap(CACHE_DIR / "sic.npy", mode="w+", dtype=np.float16, shape=(len(dates), NY, NX))
    avail = np.zeros(len(dates), bool)
    missing = []
    t0 = time.time()
    for k, d in enumerate(dates):
        p = idx.get(d)
        if p is None:
            out[k] = np.nan
            missing.append(d.isoformat())
            continue
        out[k] = read_sic_file(p).astype(np.float16)
        avail[k] = True
        if d.month == 12 and d.day == 31:
            print(f"  {d.year}년까지 ({(time.time() - t0) / 60:.1f}분)")
    out.flush()
    del out
    np.save(CACHE_DIR / "sic_available.npy", avail)
    print(f"[SIC] 저장 완료: {avail.sum():,}일 있음, 빠진 날 {len(missing)}일 {missing}")
    return dict(sic_days=int(avail.sum()), sic_missing=missing)


# ── ERA5 ─────────────────────────────────────────────────────────
def era5_files(var):
    mentor = ERA5_DIR / f"{var}_era5_arctic25km_daily_1988-2025.nc"
    ours = sorted(ERA5_DIR.glob(f"{var}_arctic25km_daily_2026-*.nc"))
    if not mentor.exists():
        raise SystemExit(f"[중단] 멘토님 파일이 없음: {mentor}")
    return [mentor] + ours


def load_era5_var(var, dates):
    """한 변수를 전체 날짜 축(T,448,304) float32로. 없는 날은 NaN. (날짜별 있음 여부, 단위) 반환."""
    pos = {d: k for k, d in enumerate(dates)}
    arr = np.full((len(dates), NY, NX), np.nan, np.float32)
    have = np.zeros(len(dates), bool)
    units = set()
    for f in era5_files(var):
        fdates, u, chunks = read_era5_file(f, var)
        units.add(u)
        n_in = 0
        for i, a in chunks:
            for j in range(a.shape[0]):
                k = pos.get(fdates[i + j])
                if k is None:
                    continue                      # 기간 밖 날짜 (예: 2026-10-11 이후)
                if have[k]:
                    raise SystemExit(f"[중단] {var} {fdates[i + j]}가 두 파일에 겹침")
                arr[k] = a[j]
                have[k] = True
                n_in += 1
        print(f"  {f.name}: {n_in:,}일 ({fdates[0]} ~ {fdates[-1]})")
    if len(units) != 1:
        raise SystemExit(f"[중단] {var} 파일마다 단위가 다름: {units}")
    return arr, have, units.pop()


def train_stats(arr, train_idx):
    """train 날짜의 값이 있는 칸만으로 평균·표준편차 (float64 누적, 조각 단위)."""
    s = ss = 0.0
    n = 0
    for k0 in range(0, len(train_idx), 365):
        a = arr[train_idx[k0:k0 + 365]].astype(np.float64)
        good = np.isfinite(a)
        s += a[good].sum()
        ss += (a[good] ** 2).sum()
        n += int(good.sum())
    mean = s / n
    std = float(np.sqrt(max(ss / n - mean ** 2, 0.0)))
    return float(mean), std, n


def build_era5(dates):
    train_idx = np.array([k for k, d in enumerate(dates) if TRAIN[0] <= d <= TRAIN[1]])
    stats, all_have, info = {}, np.ones(len(dates), bool), {}
    for var in VARS:
        t0 = time.time()
        print(f"\n[ERA5 {var}]")
        arr, have, units = load_era5_var(var, dates)
        all_have &= have
        miss = [dates[k].isoformat() for k in np.where(~have)[0]]
        print(f"  있는 날 {have.sum():,} / {len(dates):,}, 없는 날 {len(miss)}일"
              + (f" ({miss[0]} ~ {miss[-1]})" if miss else ""))

        mean, std, n = train_stats(arr, train_idx)
        stats[var] = dict(mean=mean, std=std, units=units, n_values=n)
        print(f"  train 통계 ({units}): 평균 {mean:.4f}, 표준편차 {std:.4f}  (값 {n:,}개)")

        if var == "tos":
            # A5: 자리가 시간에 따라 안 바뀌는지 확인 → tos_valid
            always = np.ones((NY, NX), bool)
            ever = np.zeros((NY, NX), bool)
            for k in np.where(have)[0]:
                f = np.isfinite(arr[k])
                always &= f
                ever |= f
            changing = int((ever & ~always).sum())
            print(f"  tos 값 있는 칸: 항상 {int(always.sum()):,} / 날에 따라 다름 {changing:,} / 전혀 없음 {int((~ever).sum()):,}")
            if changing:
                print(f"  [알림] 날짜에 따라 결측이 바뀌는 칸 {changing}개 → tos_valid는 '항상 있는 칸'만 1로 둠")
            np.save(CACHE_DIR / "tos_valid.npy", always.astype(np.uint8))
            u = units.strip().upper()
            if u.startswith("K"):
                freeze = TOS_FREEZE_K
            elif u.startswith(("C", "DEG")):
                freeze = -1.8
            else:
                raise SystemExit(f"[중단] tos 단위를 모르겠음: '{units}' → 어는점 값을 정할 수 없음")
            for k in np.where(have)[0]:
                a = arr[k]
                a[~np.isfinite(a)] = freeze
            info["tos_freeze_value"] = f"{freeze} {units}"
            info["tos_changing_cells"] = changing
        else:
            nan_days = int(sum(1 for k in np.where(have)[0] if not np.isfinite(arr[k]).all()))
            if nan_days:
                print(f"  [알림] {var}에 결측 칸이 있는 날 {nan_days}일 (README상 없어야 함) → 그대로 NaN")
            info[f"{var}_days_with_nan"] = nan_days

        out = np.lib.format.open_memmap(CACHE_DIR / f"{var}.npy", mode="w+", dtype=np.float16,
                                        shape=(len(dates), NY, NX))
        for k0 in range(0, len(dates), 365):
            out[k0:k0 + 365] = ((arr[k0:k0 + 365] - mean) / std).astype(np.float16)
        out.flush()
        del out, arr
        print(f"  저장 완료 ({(time.time() - t0) / 60:.1f}분)")

    np.save(CACHE_DIR / "era5_available.npy", all_have)
    with open(CACHE_DIR / "norm_stats.json", "w", encoding="utf-8") as f:
        json.dump(dict(period=f"{TRAIN[0]} ~ {TRAIN[1]}", note="ERA5만 정규화, SIC는 0–1 그대로",
                       vars=stats), f, ensure_ascii=False, indent=2)
    info["era5_days_all6"] = int(all_have.sum())
    return info


# ── 확인 ─────────────────────────────────────────────────────────
def check(dates, parts):
    """저장한 캐시를 다시 열어서 몇 날짜를 원본과 비교."""
    print("\n[확인] 캐시를 다시 열어 원본과 비교")
    picks = [dates[0], dt.date(2000, 7, 1), dt.date(2015, 12, 31), dt.date(2026, 7, 31), dates[-1]]
    pos = {d: k for k, d in enumerate(dates)}
    if "sic" in parts:
        sic = np.load(CACHE_DIR / "sic.npy", mmap_mode="r")
        for d in picks:
            ps = list(SIC_DIR.glob(f"sic_psn25_{d:%Y%m%d}_*.nc"))
            if not ps:
                continue
            a, c = read_sic_file(ps[0]), sic[pos[d]].astype(np.float32)
            same_nan = bool((np.isfinite(a) == np.isfinite(c)).all())
            diff = float(np.nanmax(np.abs(a - c))) if np.isfinite(a).any() else 0.0
            print(f"  SIC {d}: 결측 위치 같음 {same_nan}, 최대 차이 {diff:.5f} (16비트, 0.0005 이하면 정상)")
    if "era5" in parts:
        st = json.load(open(CACHE_DIR / "norm_stats.json", encoding="utf-8"))["vars"]
        valid = np.load(CACHE_DIR / "tos_valid.npy").astype(bool)
        for var in ["tos", "uas"]:
            c = np.load(CACHE_DIR / f"{var}.npy", mmap_mode="r")
            d = dt.date(2026, 7, 31)
            for f in era5_files(var):
                fdates, _, chunks = read_era5_file(f, var)
                if d in fdates:
                    j = fdates.index(d)
                    a = None
                    for i, part in chunks:
                        if i <= j < i + part.shape[0]:
                            a = part[j - i]
                            break
                    chunks.close()
                    back = c[pos[d]].astype(np.float32) * st[var]["std"] + st[var]["mean"]
                    ok = np.isfinite(a) & (valid if var == "tos" else True)
                    print(f"  {var} {d}: 되돌린 값 최대 차이 {float(np.abs(a[ok] - back[ok]).max()):.3f} {st[var]['units']}")
                    break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "sic", "era5"], default="all")
    ap.add_argument("--end", default=END.isoformat(), help="마지막 날짜 (기본 2026-10-10)")
    args = ap.parse_args()
    end = dt.date.fromisoformat(args.end)
    dates = date_range(START, end)
    parts = ["sic", "era5"] if args.part == "all" else [args.part]
    CACHE_DIR.mkdir(exist_ok=True)
    print(f"기간 {dates[0]} ~ {dates[-1]} ({len(dates):,}일), 만들 것: {parts}, 저장: {CACHE_DIR}")

    np.save(CACHE_DIR / "dates.npy", np.array([(d - EPOCH).days for d in dates], np.int32))
    info_path = CACHE_DIR / "cache_info.json"
    info = json.load(open(info_path, encoding="utf-8")) if info_path.exists() else {}
    info.update(start=dates[0].isoformat(), end=dates[-1].isoformat(), n_days=len(dates),
                train=f"{TRAIN[0]} ~ {TRAIN[1]}")
    t0 = time.time()
    if "sic" in parts:
        info.update(build_sic(dates))
        info["sic_built"] = dt.datetime.now().isoformat(timespec="seconds")
    if "era5" in parts:
        info.update(build_era5(dates))
        info["era5_built"] = dt.datetime.now().isoformat(timespec="seconds")
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    check(dates, parts)
    print(f"\n끝 ({(time.time() - t0) / 60:.1f}분). 캐시: {CACHE_DIR}")


if __name__ == "__main__":
    main()
