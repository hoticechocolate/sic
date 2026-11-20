"""
ERA5 평년값 만들기 (메인 README 4.3, 4.6.6 D) — 서버에서 한 번 실행, build_cache.py 다음에

예측 기간에 ERA5 = 0 대신 넣을 "그 날짜의 평년 날씨" (사용자 결정 2026-11-20)
    ① 기간    train 1988-01-14 ~ 2015-12-31 만 (val·test 날씨가 섞이지 않게)
    ② 모양    칸마다, 날짜(월·일)마다 지도 한 장 → 366장 × 6종 (2/29 포함)
    ③ 부드럽게 앞뒤 15일(31일 창)에 들어오는 train 날짜를 모두 평균 (12/31과 1/1은 이어짐)
    값은 캐시와 같은 정규화된 값 (cache/<변수>.npy의 평균이라 정규화를 다시 할 필요 없음)

    입력  ../cache/dates.npy, era5_available.npy, <변수>.npy   (build_cache.py 결과)
    출력  ../cache/era5_clim.npy   (366, 6, 448, 304) float16, 약 0.6 GB
              순서: 1/1, 1/2, …, 2/29, …, 12/31 (윤년 달력), 변수: tos, tas, rlds, rsds, uas, vas
          ../cache/era5_clim_info.json  만든 날, 기간, 창 크기, 날짜별로 평균에 들어간 날 수

실행 (서버):
    cd /workspace/dlwjdwn/daily_cnn_20260901/daily_sic_cnn/preprocess
    python -u build_era5_clim.py 2>&1 | tee build_era5_clim.log
메모리: 변수 하나씩 (16비트 약 4 GB + 합계 64비트 약 0.4 GB)
"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
CACHE_DIR = SCRIPT_DIR.parent / "cache"
VARS = ["tos", "tas", "rlds", "rsds", "uas", "vas"]
TRAIN = (dt.date(1988, 1, 14), dt.date(2015, 12, 31))
EPOCH = dt.date(1970, 1, 1)
HALF = 15                                                     # 앞뒤 15일 → 31일 창 (③)
NSLOT = 366


def slot(d: dt.date) -> int:
    """월·일 → 0~365 (윤년 달력 기준, 2/29 = 59). train_cnn.py의 clim_slot과 같아야 함."""
    return (dt.date(2000, d.month, d.day) - dt.date(2000, 1, 1)).days


def smooth(a: np.ndarray) -> np.ndarray:
    """첫 축(366)을 따라 앞뒤 HALF칸 합 (둥글게 이어서)"""
    out = np.zeros_like(a)
    for s in range(-HALF, HALF + 1):
        out += np.roll(a, s, axis=0)
    return out


def main():
    t0 = time.time()
    dates = [EPOCH + dt.timedelta(days=int(x)) for x in np.load(CACHE_DIR / "dates.npy")]
    ok = np.load(CACHE_DIR / "era5_available.npy")
    use = [k for k, d in enumerate(dates) if TRAIN[0] <= d <= TRAIN[1] and ok[k]]
    slots = np.array([slot(dates[k]) for k in use])
    cnt = np.bincount(slots, minlength=NSLOT).astype(np.float64)          # 날짜(월·일)마다 train 날 수
    cnt_s = smooth(cnt)                                                   # 31일 창에 들어간 날 수
    print(f"train 날짜 {len(use):,}일 ({dates[use[0]]} ~ {dates[use[-1]]}), 창 {2 * HALF + 1}일")
    print(f"  창마다 들어간 날 수: 최소 {int(cnt_s.min())}, 최대 {int(cnt_s.max())}")

    H, W = np.load(CACHE_DIR / f"{VARS[0]}.npy", mmap_mode="r").shape[1:]
    out = np.lib.format.open_memmap(CACHE_DIR / "era5_clim.npy", mode="w+", dtype=np.float16,
                                    shape=(NSLOT, len(VARS), H, W))
    for i, v in enumerate(VARS):
        t1 = time.time()
        arr = np.load(CACHE_DIR / f"{v}.npy", mmap_mode="r")
        tot = np.zeros((NSLOT, H, W), np.float64)
        for k, s in zip(use, slots):                                      # 날짜별 합
            tot[s] += arr[k]
        clim = smooth(tot) / cnt_s[:, None, None]
        if not np.isfinite(clim).all():
            raise SystemExit(f"[중단] {v} 평년값에 NaN이 있음 (캐시 확인)")
        out[:, i] = clim.astype(np.float16)
        print(f"  {v:5s} 평균 {clim.mean():+.3f}, 7/31 {clim[slot(dt.date(2000, 7, 31))].mean():+.3f}, "
              f"1/31 {clim[slot(dt.date(2000, 1, 31))].mean():+.3f} (정규화 값)  {time.time() - t1:.0f}초")
    out.flush()
    with open(CACHE_DIR / "era5_clim_info.json", "w", encoding="utf-8") as f:
        json.dump(dict(made=dt.datetime.now().isoformat(timespec="seconds"), train=[str(TRAIN[0]), str(TRAIN[1])],
                       train_days=len(use), window_days=2 * HALF + 1, vars=VARS,
                       slot_order="윤년 달력 1/1 … 12/31 (2/29 = 59)",
                       days_per_slot=cnt.astype(int).tolist(), days_per_window=cnt_s.astype(int).tolist()),
                  f, ensure_ascii=False, indent=1)
    print(f"끝 ({(time.time() - t0) / 60:.1f}분). 저장: {CACHE_DIR / 'era5_clim.npy'}")


if __name__ == "__main__":
    main()
