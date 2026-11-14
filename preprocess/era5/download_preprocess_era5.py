"""
ERA5 일별 6개 변수 다운로드 + 전처리 스크립트  — 사용자 PC, conda 환경 `seaice`에서 실행

여러 달(기본 3개월)씩 반복:
  ① CDS에서 원본 받기 (한 번에 3개월)  → daily_sic_cnn\\era5_raw\\          (임시)
  ② 전처리 (README 2.2 / DATA_README §4.2)
       좌표계 GeogCS(6367470) 지정 → iris Linear로 448×304 극 투영 격자에 재격자화
       → uas/vas 격자 방향 회전 → strd/ssrd ÷3600 → south-first → tos만 육지·해안·호수 NaN
       → tos 결측 위치를 멘토님 1988–2025 tos 파일과 맞춤
  ③ 달별로 나눠 정수로 줄여 저장 (DATA_README §7) → daily_sic_cnn\\era5_processed\\
  ④ 저장된 파일을 다시 열어 확인
  ⑤ era5_raw\\의 원본 삭제 → 다음 묶음

  * 3개월씩 받는 이유: CDS 대기 시간이 길어서(한 번에 23분~1시간 이상) 요청 횟수를 줄이기 위함
    (사용자 결정 2026-10-31). CDS 공지에 따라 요청은 하나씩 차례로만 보낸다.

실행 (Anaconda Prompt):
    conda activate seaice
    cd C:\\sic\\daily_cnn_20260901\\daily_sic_cnn\\preprocess\\era5
    python download_preprocess_era5.py --start 1988-01 --end 1988-01     # 시험: 한 달만
    python download_preprocess_era5.py                                     # 전체 (1988-01 ~ 2026-10)

옵션:
    --keep-raw   원본을 지우지 않음 (문제 확인용)
    --overwrite  이미 처리된 달도 다시 처리 (era5_raw에 원본이 남아 있으면 다시 받지 않고 그걸 씀)
    --months-per-request N   한 번에 받을 달 수 (기본 3, 같은 해 안에서만 묶음)

이미 6개 변수 파일이 모두 있는 달은 건너뜀 → 중간에 끊겨도 다시 실행하면 이어서 진행
"""
from __future__ import annotations

import argparse
import calendar
import datetime as dt
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

# ── 경로 ─────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent                    # ...\daily_sic_cnn\preprocess\era5
RAW_DIR = SCRIPT_DIR.parents[1] / "era5_raw"                     # ...\daily_sic_cnn\era5_raw (임시)
OUT_DIR = SCRIPT_DIR.parents[1] / "era5_processed"               # ...\daily_sic_cnn\era5_processed (README 1.2, 멘토님 자료와 같은 폴더)
LAND_MASK_NC = SCRIPT_DIR.parents[3] / "seaicedata" / "data" / "masks" / "land_mask.nc"
MENTOR_TOS_NC = OUT_DIR / "tos_era5_arctic25km_daily_1988-2025.nc"
#   멘토님 1988–2025 tos 파일: 이 파일의 결측 위치를 우리 tos에 그대로 적용 (README 2.4, 사용자 결정 2026-11-07)
#   SCRIPT_DIR.parents[3] = E:\  (era5 → preprocess → daily_sic_cnn → daily_cnn_20260901 → E:\)

# ── 기간 (README 2.2) ───────────────────────────────────────────
START = dt.date(1988, 1, 14)
END = dt.date(2026, 10, 10)

# ── CDS 요청 (README 2.2, CDS "Show API request code"로 확인한 이름) ──
DATASET = "derived-era5-single-levels-daily-statistics"
CDS_VARIABLES = [
    "2m_temperature",
    "sea_surface_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "surface_solar_radiation_downwards",
    "surface_thermal_radiation_downwards",
]
AREA = [90, -180, 30, 180]   # [북, 서, 남, 동]

# 파일 안 변수 이름 → 우리 이름
SHORT_TO_OURS = {"t2m": "tas", "sst": "tos", "u10": "uas", "v10": "vas",
                 "ssrd": "rsds", "strd": "rlds"}
OURS = ["tos", "tas", "rlds", "rsds", "uas", "vas"]

# 정수 저장 (DATA_README §7): (scale_factor, add_offset)
PACK = {"tos": (0.01, 273.0), "tas": (0.01, 273.0),
        "rlds": (0.02, 300.0), "rsds": (0.02, 300.0),
        "uas": (0.002, 0.0), "vas": (0.002, 0.0)}
UNITS = {"tos": "K", "tas": "K", "rlds": "W m-2", "rsds": "W m-2",
         "uas": "m s-1", "vas": "m s-1"}
FILL_I16 = -32768

# ── 목표 격자 (DATA_README §4.2) ────────────────────────────────
NX, NY = 304, 448
X = -3837500.0 + 25000.0 * np.arange(NX)          # -3,837,500 → +3,737,500
Y = -5337500.0 + 25000.0 * np.arange(NY)          # -5,337,500 → +5,837,500 (south-first)
ERA5_RADIUS = 6367470.0
SURF_LAKE, SURF_COAST, SURF_LAND = 75, 200, 250   # README §6 surface_type 클래스


# ── 준비 ─────────────────────────────────────────────────────────
def check_environment():
    if not LAND_MASK_NC.exists():
        sys.exit(f"[중단] 육지 마스크 파일이 없습니다: {LAND_MASK_NC}")
    if not MENTOR_TOS_NC.exists():
        sys.exit(f"[중단] 멘토님 tos 파일이 없습니다 (결측 위치 기준): {MENTOR_TOS_NC}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)


def load_nan_mask() -> np.ndarray:
    """육지·해안·호수 = True. seaicedata land_mask.nc의 surface_type (south-first)."""
    import netCDF4
    with netCDF4.Dataset(LAND_MASK_NC) as ds:
        st = np.asarray(ds["surface_type"][:])
        y = np.asarray(ds["y"][:])
    if y[0] > y[-1]:
        st = st[::-1, :]
    assert st.shape == (NY, NX), f"surface_type 모양이 다름: {st.shape}"
    return np.isin(st, [SURF_LAKE, SURF_COAST, SURF_LAND])


def load_mentor_tos_mask() -> np.ndarray:
    """멘토님 tos 파일의 결측 위치 (True = 결측, south-first).
    처음·가운데·마지막 날의 결측 위치가 같은지 확인한다 (시간 불변이어야 그대로 쓸 수 있음)."""
    import netCDF4
    with netCDF4.Dataset(MENTOR_TOS_NC) as ds:
        v = ds["tos"]
        n = v.shape[0]
        masks = [np.ma.getmaskarray(v[i]) | ~np.isfinite(np.ma.filled(v[i].astype(float), np.nan))
                 for i in (0, n // 2, n - 1)]
        y = np.asarray(ds["y"][:])
    if not all(np.array_equal(masks[0], m) for m in masks[1:]):
        diff = [int((masks[0] != m).sum()) for m in masks[1:]]
        sys.exit(f"[중단] 멘토님 tos 결측 위치가 날짜마다 다름 (차이 {diff}칸). 그대로 적용할 수 없어 멈춤.")
    mask = masks[0]
    if y[0] > y[-1]:
        mask = mask[::-1, :]
    assert mask.shape == (NY, NX), f"멘토님 tos 모양이 다름: {mask.shape}"
    return mask


def build_target():
    """448×304 NSIDC 극 투영 격자 cube + 격자칸 회전각(라디안)."""
    import iris.coords
    import iris.cube
    from iris.analysis.cartography import gridcell_angles
    from iris.coord_systems import GeogCS, PolarStereographic

    hughes = GeogCS(semi_major_axis=6378273.0, semi_minor_axis=6356889.449)
    cs = PolarStereographic(central_lat=90.0, central_lon=-45.0,
                            false_easting=0.0, false_northing=0.0,
                            true_scale_lat=70.0, ellipsoid=hughes)
    ycoord = iris.coords.DimCoord(Y, standard_name="projection_y_coordinate", units="m", coord_system=cs)
    xcoord = iris.coords.DimCoord(X, standard_name="projection_x_coordinate", units="m", coord_system=cs)
    target = iris.cube.Cube(np.zeros((NY, NX), np.float32),
                            dim_coords_and_dims=[(ycoord, 0), (xcoord, 1)])

    # 목표 격자 각 칸의 경위도 → 격자칸 회전각 (DATA_README §4.2 ③)
    import cartopy.crs as ccrs
    #   격자를 사방으로 한 칸씩 넓혀서 계산한 뒤 넓힌 칸은 잘라 낸다.
    #   (넓히지 않으면 맨 왼쪽·오른쪽 열에서 이웃이 없어 각도가 180° 뒤집힘
    #    — 1988-01 진단에서 확인, 사용자 결정 2026-10-31)
    Xp = np.concatenate([[X[0] - 25000.0], X, [X[-1] + 25000.0]])
    Yp = np.concatenate([[Y[0] - 25000.0], Y, [Y[-1] + 25000.0]])
    xx, yy = np.meshgrid(Xp, Yp)
    ll = ccrs.PlateCarree().transform_points(cs.as_cartopy_crs(), xx, yy)
    lons, lats = ll[..., 0], ll[..., 1]
    ang = gridcell_angles(lons, lats)
    theta = np.deg2rad(np.asarray(ang.data, dtype=np.float64))[1:-1, 1:-1]
    assert theta.shape == (NY, NX), f"회전각 모양이 다름: {theta.shape}"
    return target, theta, lats[1:-1, 1:-1]


# ── 다운로드 ─────────────────────────────────────────────────────
def month_days(year: int, month: int) -> list[int]:
    n = calendar.monthrange(year, month)[1]
    days = [d for d in range(1, n + 1) if START <= dt.date(year, month, d) <= END]
    return days


def raw_name(year: int, months: list[int]) -> Path:
    return RAW_DIR / f"era5_{year}{months[0]:02d}-{months[-1]:02d}.download"


def download_chunk(year: int, months: list[int], days: list[int]) -> Path:
    """같은 해의 여러 달을 한 번에 요청. days는 모든 달에 공통으로 적용됨
    (없는 날짜, 예: 2월 30일은 CDS가 건너뜀 — 받은 뒤 날짜 수를 달마다 확인함)."""
    import cdsapi
    target = raw_name(year, months)
    request = {
        "product_type": "reanalysis",
        "variable": CDS_VARIABLES,
        "year": str(year),
        "month": [f"{m:02d}" for m in months],
        "day": [f"{d:02d}" for d in days],
        "daily_statistic": "daily_mean",
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "area": AREA,
    }
    if target.exists():
        if is_complete_download(target):
            print(f"  남아 있는 원본 사용: {target.name}")
            return target
        print(f"  남아 있는 원본이 깨져 있음 → 다시 받음: {target.name}")
    # 받는 동안은 임시 이름(.part)으로 받고, 다 받은 뒤 확인되면 진짜 이름으로 바꿈
    #   → 도중에 끊겨도 반쪽 파일이 "완료된 원본"으로 쓰이지 않음 (사용자 결정 2026-10-31)
    part = target.with_suffix(".download.part")
    client = cdsapi.Client()
    last = None
    for attempt in range(1, 4):
        try:
            client.retrieve(DATASET, request).download(str(part))
            if not is_complete_download(part):
                raise IOError("받은 파일이 완전하지 않음")
            part.replace(target)
            return target
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"  다운로드 실패 ({attempt}/3): {type(e).__name__}: {e}")
            time.sleep(60 * attempt)
    raise RuntimeError(f"{target.name} 다운로드 3번 실패: {last}")


def is_complete_download(path: Path) -> bool:
    """zip이면 압축 안 파일이 모두 온전한지, 아니면 netCDF 파일 머리말이 맞는지 확인."""
    try:
        if path.stat().st_size == 0:
            return False
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                return z.testzip() is None and any(n.endswith(".nc") for n in z.namelist())
        with open(path, "rb") as f:
            head = f.read(8)
        return head.startswith(b"\x89HDF") or head.startswith(b"CDF")
    except Exception:  # noqa: BLE001
        return False


def unpack(download: Path) -> list[Path]:
    """받은 파일이 zip이면 풀고, 아니면 그대로. .nc 경로 목록 반환."""
    work = download.with_suffix("")
    work.mkdir(exist_ok=True)
    if zipfile.is_zipfile(download):
        with zipfile.ZipFile(download) as z:
            z.extractall(work)
    else:
        shutil.copy(download, work / "data.nc")
    return sorted(work.rglob("*.nc"))


# ── 전처리 ───────────────────────────────────────────────────────
def load_cubes(nc_files: list[Path]) -> dict:
    import iris
    from iris.coord_systems import GeogCS
    cubes = {}
    for f in nc_files:
        for c in iris.load(str(f)):
            name = SHORT_TO_OURS.get(c.var_name)
            if name is None:
                continue
            for cn in ("latitude", "longitude"):
                c.coord(cn).coord_system = GeogCS(ERA5_RADIUS)     # §4.2 ①
            # 경도 -180~180: 끝점이 겹치면 하나 빼고 원형 좌표로 지정
            lon = c.coord("longitude").points
            if np.isclose(lon[-1] - lon[0], 360.0):
                c = c[..., :-1]
            c.coord("longitude").circular = True
            cubes[name] = c
    missing = [v for v in OURS if v not in cubes]
    if missing:
        names = []
        for f in nc_files:
            names += [c.var_name for c in iris.load(str(f))]
        raise RuntimeError(f"변수를 찾지 못함: {missing} / 파일 안 이름: {names}")
    return cubes


def regrid(cube, target) -> np.ndarray:
    import iris.analysis
    out = cube.regrid(target, iris.analysis.Linear(extrapolation_mode="nan"))   # §4.2 ②
    data = np.ma.filled(np.ma.asarray(out.data, dtype=np.float32), np.nan)
    if data.ndim == 2:
        data = data[None]
    return data   # (time, y, x) — Y가 오름차순이라 south-first (§4.2 ⑤)


def cube_dates(cube) -> list[dt.date]:
    tc = cube.coord(axis="T")
    return [dt.date(d.year, d.month, d.day) for d in tc.units.num2date(tc.points)]


def process_chunk(nc_files, target, theta, nan_mask, tos_mask):
    """여러 달을 한 번에 전처리. (날짜 목록, {변수: (time, y, x)}) 반환."""
    cubes = load_cubes(nc_files)
    dates = cube_dates(cubes[OURS[0]])
    for v in OURS:
        if cube_dates(cubes[v]) != dates:
            raise RuntimeError(f"{v}: 다른 변수와 날짜가 다름")
    out = {}
    for v in OURS:
        arr = regrid(cubes[v], target)
        if arr.shape[0] != len(dates):
            raise RuntimeError(f"{v}: 날짜 수가 다름 {arr.shape[0]} != {len(dates)}")
        out[v] = arr
    # §4.2 ③ 바람 회전 (격자 정렬 성분)
    u, v = out["uas"], out["vas"]
    c, s = np.cos(theta)[None], np.sin(theta)[None]
    out["uas"] = (u * c + v * s).astype(np.float32)
    out["vas"] = (-u * s + v * c).astype(np.float32)
    # §4.2 ④ J m-2 → W m-2
    out["rsds"] = out["rsds"] / 3600.0
    out["rlds"] = out["rlds"] / 3600.0
    # 육지·해안·호수 NaN: tos만 적용 (사용자 결정 2026-10-31, 기존 seaicedata 파일과 동일)
    #   기존 주별 파일 확인 결과 tas·rlds·rsds·uas·vas는 육지에도 값이 있고 tos만 육지가 NaN
    out["tos"][:, nan_mask] = np.nan
    # tos 결측 위치를 멘토님 1988–2025 자료와 맞춤 (README 2.4, 사용자 결정 2026-11-07)
    #   멘토님 자료에서 결측인 칸 → 우리도 결측으로
    out["tos"][:, tos_mask] = np.nan
    #   반대로 멘토님은 값이 있는데 우리만 결측인 칸은 채울 수 없음 → 개수만 알림
    ours_only = (np.isnan(out["tos"]).any(axis=0) & ~tos_mask).sum()
    if ours_only:
        print(f"  [알림] tos: 멘토님 자료엔 값이 있는데 우리만 결측인 칸 {ours_only}개 (채우지 않음)")
    return dates, out


# ── 저장 ─────────────────────────────────────────────────────────
def out_path(var: str, year: int, month: int) -> Path:
    return OUT_DIR / f"{var}_arctic25km_daily_{year}-{month:02d}.nc"


def write_var(var: str, data: np.ndarray, dates: list[dt.date], year: int, month: int):
    import netCDF4
    scale, offset = PACK[var]
    packed = np.round((data - offset) / scale)
    packed = np.where(np.isfinite(packed), packed, FILL_I16)
    if np.nanmax(np.abs(packed[packed != FILL_I16]), initial=0) > 32767:
        raise RuntimeError(f"{var}: int16 범위를 넘는 값이 있음")
    packed = packed.astype(np.int16)

    final = out_path(var, year, month)
    part = final.with_suffix(".nc.part")
    with netCDF4.Dataset(part, "w", format="NETCDF4") as ds:
        ds.createDimension("time", len(dates))
        ds.createDimension("y", NY)
        ds.createDimension("x", NX)
        t = ds.createVariable("time", "i4", ("time",))
        t.units = "days since 1970-01-01"
        t.calendar = "standard"
        t[:] = [(d - dt.date(1970, 1, 1)).days for d in dates]
        yv = ds.createVariable("y", "f8", ("y",)); yv.units = "m"; yv[:] = Y
        xv = ds.createVariable("x", "f8", ("x",)); xv.units = "m"; xv[:] = X
        yv.comment = "south-first (ascending)"
        crs = ds.createVariable("crs", "i4")
        crs.grid_mapping_name = "polar_stereographic"
        crs.straight_vertical_longitude_from_pole = -45.0
        crs.standard_parallel = 70.0
        crs.latitude_of_projection_origin = 90.0
        crs.semi_major_axis = 6378273.0
        crs.semi_minor_axis = 6356889.449
        crs.epsg_code = "EPSG:3411"
        var_nc = ds.createVariable(var, "i2", ("time", "y", "x"), zlib=True, complevel=4,
                                   shuffle=True, chunksizes=(1, NY, NX), fill_value=FILL_I16)
        var_nc.set_auto_maskandscale(False)
        var_nc.scale_factor = scale
        var_nc.add_offset = offset
        var_nc.units = UNITS[var]
        var_nc.grid_mapping = "crs"
        var_nc[:] = packed
        ds.source = "ERA5 derived-era5-single-levels-daily-statistics, daily_mean, utc+00:00, 1_hourly"
        ds.processing = "README 2.2 / DATA_README 4.2 (iris Linear, wind rotation, /3600), packed per DATA_README 7"
    part.replace(final)


def verify_written(var: str, year: int, month: int, n_days: int) -> bool:
    import netCDF4
    p = out_path(var, year, month)
    if not p.exists():
        return False
    try:
        with netCDF4.Dataset(p) as ds:
            return ds[var].shape == (n_days, NY, NX)
    except Exception:  # noqa: BLE001
        return False


# ── 실행 ─────────────────────────────────────────────────────────
def iter_months(a: dt.date, b: dt.date):
    y, m = a.year, a.month
    while (y, m) <= (b.year, b.month):
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=f"{START:%Y-%m}", help="YYYY-MM")
    ap.add_argument("--end", default=f"{END:%Y-%m}", help="YYYY-MM")
    ap.add_argument("--keep-raw", action="store_true", help="원본을 지우지 않음")
    ap.add_argument("--overwrite", action="store_true",
                    help="이미 처리된 달도 다시 처리 (남아 있는 원본이 있으면 다시 받지 않음)")
    ap.add_argument("--months-per-request", type=int, default=3,
                    help="한 번에 받을 달 수 (기본 3, 같은 해 안에서만 묶음)")
    args = ap.parse_args()
    a = dt.datetime.strptime(args.start, "%Y-%m").date()
    b = dt.datetime.strptime(args.end, "%Y-%m").date()

    check_environment()
    print("목표 격자·회전각·육지 마스크 준비 중...")
    target, theta, _ = build_target()
    nan_mask = load_nan_mask()
    print(f"  육지·해안·호수 칸: {nan_mask.sum():,}")
    tos_mask = load_mentor_tos_mask()
    print(f"  멘토님 tos 결측 칸: {tos_mask.sum():,}")
    print(f"저장 위치: {OUT_DIR}\n")

    # 처리할 달 고르기
    todo = []
    for y, m in iter_months(a, b):
        days = month_days(y, m)
        if not days:
            continue
        if not args.overwrite and all(verify_written(v, y, m, len(days)) for v in OURS):
            print(f"{y}-{m:02d} 이미 있음 → 건너뜀")
            continue
        todo.append((y, m))

    # 묶음 만들기: 같은 해의 연속된 달을 최대 N개씩. 기간이 덜 찬 달(1988-01, 2026-10)은 따로.
    chunks = []
    for y, m in todo:
        full = len(month_days(y, m)) == calendar.monthrange(y, m)[1]
        last = chunks[-1] if chunks else None
        if (full and last and last["full"] and last["year"] == y
                and last["months"][-1] == m - 1 and len(last["months"]) < args.months_per_request):
            last["months"].append(m)
        else:
            chunks.append({"year": y, "months": [m], "full": full})
    print(f"\n처리할 달 {len(todo)}개 → 요청 {len(chunks)}번 (한 번에 최대 {args.months_per_request}개월)\n")

    for i, ch in enumerate(chunks, 1):
        y, ms = ch["year"], ch["months"]
        need = {m: [dt.date(y, m, d) for d in month_days(y, m)] for m in ms}
        all_days = sorted({d.day for v in need.values() for d in v})
        tag = f"[{i}/{len(chunks)}] {y}-{ms[0]:02d}" + (f"~{ms[-1]:02d}" if len(ms) > 1 else "")
        t0 = time.time()
        print(f"{tag} 다운로드 요청 (CDS 대기 시간이 길 수 있음)...")
        dl = download_chunk(y, ms, all_days)
        print(f"  받음 {dl.stat().st_size / 1e6:.0f} MB ({(time.time() - t0) / 60:.1f}분) → 전처리...")
        dates, data = process_chunk(unpack(dl), target, theta, nan_mask, tos_mask)

        # 달별로 나눠 저장
        for m in ms:
            idx = [k for k, d in enumerate(dates) if d in set(need[m])]
            got = [dates[k] for k in idx]
            if got != need[m]:
                missing = sorted(set(need[m]) - set(got))
                sys.exit(f"[중단] {y}-{m:02d} 날짜가 모자람 (빠진 날 {len(missing)}개, 예: {missing[:3]}). "
                         f"원본은 남겨 둠: {dl}")
            for v in OURS:
                write_var(v, data[v][idx], got, y, m)

        ok = all(verify_written(v, y, m, len(need[m])) for m in ms for v in OURS)
        if not ok:
            sys.exit(f"[중단] {tag} 저장 확인 실패. 원본은 남겨 둠: {dl}")
        if args.keep_raw:
            print("  --keep-raw: 원본 유지")
        else:
            dl.unlink()
            shutil.rmtree(dl.with_suffix(""), ignore_errors=True)
            print("  저장 확인 → era5_raw 원본 삭제")
        print(f"  완료 ({(time.time() - t0) / 60:.1f}분)")

    print("\n끝. 시험 실행이었다면 verify_era5_vs_weekly.py로 기존 자료와 비교하세요.")


if __name__ == "__main__":
    main()
