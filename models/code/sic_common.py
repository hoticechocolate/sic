"""
일별 SIC 실험 공통 코드 — 모든 모델(PER·CLIM·CNN …)이 같이 쓰는 읽기·영역·항적·예측 파일 형식

경로는 이 파일 위치 기준 (메인 README 1.4)
    이 파일        : daily_cnn_20260901\\daily_sic_cnn\\models\\code\\sic_common.py
    EXP_DIR        : daily_sic_cnn\\
    ROOT           : daily_cnn_20260901\\ 의 한 층 위 (USB면 E:\\) → seaicedata\\

필요 패키지: numpy, netCDF4 (conda 환경 `seaice`)
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import re
import zipfile
from pathlib import Path

import numpy as np

# ── 경로 ─────────────────────────────────────────────────────────
CODE_DIR = Path(__file__).resolve().parent                 # ...\daily_sic_cnn\models\code
EXP_DIR = CODE_DIR.parents[1]                              # ...\daily_sic_cnn
WORK_DIR = CODE_DIR.parents[2]                             # ...\daily_cnn_20260901
ROOT = CODE_DIR.parents[3]                                 # E:\
SIC_DIR = EXP_DIR / "raw_sic_daily"
MASK_DIR = ROOT / "seaicedata" / "data" / "masks"
PRED_DIR = EXP_DIR / "results" / "predictions"
COMP_DIR = EXP_DIR / "results" / "comparison"
TRACK_ZIP = WORK_DIR / "0901sic" / "ship_tracks.zip"
TRACK_CSV_IN_ZIP = "ship_tracks/panstar_acro_2026_points_sic.csv"

# ── 고정값 (메인 README) ─────────────────────────────────────────
NY, NX = 448, 304
ICE = 0.15                                   # 15% 빙연 (6.3)
CELL_KM2 = 625.0                             # 25 km × 25 km
CROP = dict(r0=127, r1=311, c0=44, c1=261)   # 6.1 확대 영역 (south-first, 양끝 포함) → 185 × 218
BASE_DATE = dt.date(2026, 7, 31)             # 4.1 기준일
END_DATE = dt.date(2026, 9, 30)              # 4.1 예측 끝 (실행할 때 바꿀 수 있음)
ENTRY_DATE = dt.date(2026, 8, 31)            # 6.2 아크로호 북극권 진입
TRANSIT = (dt.date(2026, 8, 31), dt.date(2026, 9, 9))   # 6.2 출항길 북극권 통과
TRAIN = (dt.date(1988, 1, 14), dt.date(2015, 12, 31))   # 5장 train (CLIM 기간, 사용자 결정 2026-11-13)

FILE_RE = re.compile(r"^sic_psn25_(\d{8})_([A-Za-z0-9]+)_(.+)\.nc$")


def parse_date(s: str) -> dt.date:
    return dt.date.fromisoformat(s)


def date_range(d0: dt.date, d1: dt.date) -> list[dt.date]:
    return [d0 + dt.timedelta(days=i) for i in range((d1 - d0).days + 1)]


# ── SIC 읽기 ─────────────────────────────────────────────────────
_SIC_INDEX: dict[dt.date, Path] | None = None


def sic_index() -> dict[dt.date, Path]:
    """raw_sic_daily 안의 파일을 날짜 → 경로로 정리 (한 번만 읽음)."""
    global _SIC_INDEX
    if _SIC_INDEX is None:
        if not SIC_DIR.exists():
            raise SystemExit(f"[중단] SIC 폴더가 없습니다: {SIC_DIR}")
        idx = {}
        for p in SIC_DIR.glob("sic_psn25_*.nc"):
            m = FILE_RE.match(p.name)
            if m:
                idx[dt.datetime.strptime(m.group(1), "%Y%m%d").date()] = p
        _SIC_INDEX = idx
    return _SIC_INDEX


def has_sic(d: dt.date) -> bool:
    return d in sic_index()


def load_sic(d: dt.date) -> np.ndarray:
    """그날 SIC (448×304, 0–1, south-first, 결측·육지 = NaN). 메인 README 2.1 그대로."""
    import netCDF4
    p = sic_index().get(d)
    if p is None:
        raise FileNotFoundError(f"{d} SIC 파일 없음")
    if "icdr" in p.name.lower():
        print(f"  [알림] {p.name}: 근실시간판(icdr) 파일 (README 7장)")
    with netCDF4.Dataset(p) as ds:
        v = ds["cdr_seaice_conc"]          # scale_factor 0.01, _FillValue 255, valid_range 자동 적용
        a = np.ma.filled(v[0] if v.ndim == 3 else v[:], np.nan).astype(np.float32)
        y = np.asarray(ds["y"][:])
    if y[0] > y[-1]:                       # north-first → south-first
        a = a[::-1, :]
    assert a.shape == (NY, NX), f"{p.name} 모양이 다름: {a.shape}"
    return np.ascontiguousarray(a)


# ── 평가 영역 ────────────────────────────────────────────────────
def load_eval_region() -> np.ndarray:
    """확대 영역(6.1) ∩ active_09 → True인 칸만 평가."""
    import netCDF4
    p = MASK_DIR / "monthly" / "active_mask_09.nc"
    if not p.exists():
        raise SystemExit(f"[중단] 평가 마스크가 없습니다: {p}")
    with netCDF4.Dataset(p) as ds:
        act = np.asarray(ds["active"][:]).astype(bool)
        y = np.asarray(ds["y"][:])
    if y[0] > y[-1]:
        act = act[::-1, :]
    crop = np.zeros((NY, NX), bool)
    crop[CROP["r0"]:CROP["r1"] + 1, CROP["c0"]:CROP["c1"] + 1] = True
    return act & crop


# ── 항적 ─────────────────────────────────────────────────────────
_TRACK: list[dict] | None = None


def load_track() -> list[dict]:
    """ship_tracks.zip 안 csv에서 격자 안(in_grid=1) 점만."""
    global _TRACK
    if _TRACK is None:
        with zipfile.ZipFile(TRACK_ZIP) as z:
            text = z.read(TRACK_CSV_IN_ZIP).decode("utf-8-sig")
        rows = [r for r in csv.DictReader(io.StringIO(text)) if r["in_grid"] == "1"]
        for r in rows:
            r["col"], r["row"] = int(r["col"]), int(r["row_southfirst"])
        _TRACK = rows
    return _TRACK


def track_cells(d: dt.date) -> tuple[np.ndarray, np.ndarray]:
    """그날(UTC) 아크로호가 지나간 칸 (같은 칸은 한 번만). (행 배열, 열 배열)"""
    key = d.isoformat()
    cells = sorted({(p["row"], p["col"]) for p in load_track() if p["time_utc"].startswith(key)})
    if not cells:
        return np.array([], int), np.array([], int)
    r, c = zip(*cells)
    return np.array(r), np.array(c)


# ── 예측 파일 형식 (모든 모델 공통) ──────────────────────────────
#   results\predictions\<모델 이름>_base<YYYYMMDD>.npz
#     model     : 모델 이름 (예: "PER", "CLIM", "CNN3")
#     base_date : 기준일 "YYYY-MM-DD"
#     dates     : 예측 날짜 문자열 배열 (기준일 다음 날부터)
#     sic       : (날짜 수, 448, 304) float32, 0–1, south-first, 모르는 칸 NaN
def pred_path(model: str, base: dt.date) -> Path:
    return PRED_DIR / f"{model}_base{base:%Y%m%d}.npz"


def save_prediction(model: str, base: dt.date, dates: list[dt.date], sic: np.ndarray) -> Path:
    assert sic.shape == (len(dates), NY, NX), sic.shape
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    p = pred_path(model, base)
    np.savez_compressed(p, model=model, base_date=base.isoformat(),
                        dates=np.array([d.isoformat() for d in dates]),
                        sic=sic.astype(np.float32))
    return p


def load_prediction(p: Path) -> dict:
    with np.load(p) as z:
        return dict(model=str(z["model"]), base_date=parse_date(str(z["base_date"])),
                    dates=[parse_date(s) for s in z["dates"]], sic=z["sic"])
