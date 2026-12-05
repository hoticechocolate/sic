"""
대표 모델 C의 예측 SIC 지도, 관측 SIC 지도, 오차 지도를 날짜마다 한 장씩 그림 (사용자 결정 2026-11-28)

대상
    연도: 2017 ~ 2026, 각 해 기준일 7/31 → 8/1 ~ 9/30 (61일)
    모델: C = CNN3_r10_doy (best.pt, epoch 28) 만 (사용자 결정: 일단 CNN만)
    관측: raw_sic_daily의 그날 SIC. 관측이 없는 날은 예측 지도만 (관측·오차 지도 없음)
    오차 지도: 예측 − 관측 (%p), 칸마다 색 (사용자 결정: 날짜별 오차 지도만)
    → 그림 하나씩 따로: 최대 10년 × 61일 × 3 = 1,830장

그림 모양 (사용자 결정: 0901sic_plot/plot_sic_track_20260901.py의 "전체 격자" 칸과 같게)
    남색 바다, 흰~파랑 SIC(0~100%), 노란선 15% 빙연, 회색 육지·진회색 해안·하늘색 호수, 빨강 polar hole
    육지·해안·호수·polar hole은 그날 관측 SIC 파일의 surface_type_mask를 씀 (예측 지도도 같은 날 것)
        G02202 V6: cdr_supplementary 그룹 안 (README 2.1), 값 50 바다 · 75 호수 · 100 polar hole · 200 해안 · 250 육지
        해마다 첫날 값 종류·칸 수를 출력해 확인 (육지·해안 칸 수가 해마다 같아야 함)
        관측이 없는 날의 예측 지도는 가장 가까운 관측 날의 것을 빌림
    격자 전체만 그림 (확대 없음, 사용자 결정: 가)

항적 (사용자 결정 2026-11-28)
    2026 PANSTAR ACRO 항적(ship_tracks.zip의 panstar_acro_2026_points_sic.csv, 격자 안 점)을
    항적 있는 버전은 실제로 간 2026년에만 그림, 항적 없는 버전은 모든 해 (사용자 결정 2026-11-28)
    --no-track-only: 항적 없는 버전만 그림 (2026 항적 있는 관측·예측 지도는 시험 때 이미 그려서 다시 안 그림)
    항적 파일의 날짜 그대로: 격자 안 첫 점(8/23)부터 그날까지 지나온 길을 모두 그림 (출항 흰 실선, 복항 회색 점선),
    그날(UTC) 구간은 빨간 굵은 선 + 시작·끝 점. 8/22 이전 날은 항적 없음

오차 지도
    빨강 = 예측이 관측보다 많음, 파랑 = 적음, −50 ~ +50 %p (RdBu_r, 사용자 요청 "보기 편하게 정해 달라" 2026-11-28 → Claude가 정함)
    50 %p 넘는 칸은 가장 진한 색 (색 막대 양끝 화살표)
    예측·관측 둘 다 0인 칸(둘 다 얼음 없음)은 바다색(남색)으로 둠, 육지는 같은 회색, polar hole은 검정 (빨강 오차와 헷갈리지 않게)
    항적은 같은 방식, 색만 바꿈: 지나온 길 노랑(출항 실선, 복항 점선), 그날 구간 초록 굵은 선 (남색 바다·흰 오차 0 위에서 다 보이게)
    제목에 그날 평가 영역(6.1) MAE·IIEE·편향 (metrics.py daily_metrics, evaluate_predictions.py와 같은 계산)

저장
    ../../results/maps/2026/<OBS | C | C_error>/sic_<YYYYMMDD>.png            항적 있음 (2026만)
    ../../results/maps_notrack/<연도>/<OBS | C | C_error>/sic_<YYYYMMDD>.png  항적 없음 (같은 그림에서 항적과 제목의 항적 줄만 뺌, 사용자 결정 2026-11-28)
    (둘 다 GitHub에는 안 올림, .gitignore)

실행 (서버, 예측 파일이 먼저 있어야 함: results/predictions/<모델>_base<YYYY>0731.npz)
    cd /workspace/dlwjdwn/daily_cnn_20260901/daily_sic_cnn/models/code
    nohup python -u plot_maps.py > plot_maps.log 2>&1 &
    일부만: python -u plot_maps.py --years 2026 --kinds C_error   (2026은 항적 있음·없음 둘 다)
    항적 없는 버전만: python -u plot_maps.py --no-track-only
"""
from __future__ import annotations

import argparse
import datetime as dt
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from metrics import daily_metrics  # noqa: E402
from sic_common import (CELL_KM2, EXP_DIR, ICE, has_sic, load_eval_region, load_prediction, load_sic,  # noqa: E402
                        load_track, pred_path, sic_index)

# 한글 글꼴: evaluate_predictions.py와 같음
from matplotlib import font_manager  # noqa: E402
_have = {f.name for f in font_manager.fontManager.ttflist}
_kor = next((n for n in ["Malgun Gothic", "NanumGothic", "NanumBarunGothic", "AppleGothic",
                         "Noto Sans CJK KR", "Noto Sans KR"] if n in _have), None)
if _kor:
    plt.rcParams["font.family"] = _kor
else:
    print("[알림] 한글 글꼴이 없어 그림의 한글이 깨질 수 있음 (서버: apt-get install -y fonts-nanum 후 ~/.cache/matplotlib 삭제)")
plt.rcParams["axes.unicode_minus"] = False

MODELS = {"C": ("CNN3_r10_doy", "C (CNN 3일, epoch 28)"),
          "CNN3D": ("CNN3D3_r10_doy_b61", "3D CNN (3일, epoch 20)")}       # 최종 예측 모델 (사용자 결정 2026-12-05)
OUT_DIR = EXP_DIR / "results" / "maps"
OUT_DIR_NOTRACK = EXP_DIR / "results" / "maps_notrack"     # 항적 없는 같은 그림 (사용자 결정 2026-11-28)
TRACK_YEAR = 2026
ERR_LIM = 50                                   # 오차 지도 색 범위 ±%p

# surface_type_mask 클래스 (plot_sic_track_20260901.py와 같음)
SURF_LAKE, SURF_POLEHOLE, SURF_COAST, SURF_LAND = 75, 100, 200, 250


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=list(range(2017, 2027)))
    ap.add_argument("--kinds", nargs="+", default=["OBS", "C", "C_error"],
                    choices=["OBS", "C", "C_error", "CNN3D", "CNN3D_error"])
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--no-track-only", action="store_true", help="항적 없는 버전(maps_notrack)만 그림")
    return ap.parse_args()


def load_surface(d: dt.date) -> np.ndarray:
    """그날 관측 파일의 surface_type_mask (south-first). 그룹 안에 있어도 찾음."""
    import netCDF4
    p = sic_index()[d]
    with netCDF4.Dataset(p) as ds:
        def find(g):
            if "surface_type_mask" in g.variables:
                return g.variables["surface_type_mask"]
            for sub in g.groups.values():
                v = find(sub)
                if v is not None:
                    return v
            return None
        v = find(ds)
        if v is None:
            raise KeyError(f"{p.name}에 surface_type_mask 없음")
        v.set_auto_mask(False)
        s = np.asarray(v[0] if v.ndim == 3 else v[:])
        y = np.asarray(ds["y"][:])
    return s[::-1, :] if y[0] > y[-1] else s


def nearest_obs(d: dt.date) -> dt.date:
    """관측이 없는 날: 육지 모양을 빌려올 가장 가까운 관측 날"""
    return min(sic_index(), key=lambda x: abs((x - d).days))


def track_until(track, d: dt.date):
    """2026 항적을 d의 해로 옮겨: (그날까지 지나온 점, 그날 점). 날짜 비교는 2026의 같은 월·일로."""
    key = d.replace(year=TRACK_YEAR).isoformat()
    upto = [p for p in track if p["time_utc"][:10] <= key]
    today = [p for p in upto if p["time_utc"][:10] == key]
    return upto, today


def xy(points):
    return np.array([p["col"] for p in points]), np.array([p["row"] for p in points])


def draw_sic(ax, sic, surf):
    """plot_sic_track_20260901.py의 draw_sic과 같음"""
    ax.imshow(np.zeros_like(sic), origin="lower", cmap=ListedColormap(["#0b2545"]))
    im = ax.imshow(np.where(sic > 0, sic * 100, np.nan), origin="lower",
                   cmap="Blues_r", vmin=0, vmax=100)
    land = np.full(sic.shape, np.nan)
    land[surf == SURF_LAND] = 0
    land[surf == SURF_COAST] = 1
    land[surf == SURF_LAKE] = 2
    ax.imshow(land, origin="lower",
              cmap=ListedColormap(["#9a9a8f", "#6e6e66", "#7fa7c9"]), vmin=0, vmax=2)
    ax.imshow(np.where(surf == SURF_POLEHOLE, 1.0, np.nan), origin="lower",
              cmap=ListedColormap(["#e4572e"]))
    ax.contour(np.nan_to_num(sic), levels=[ICE], colors="#ffd166", linewidths=0.8)
    ax.set_xticks([]); ax.set_yticks([])
    return im


def draw_error(ax, err, both_zero, surf):
    """예측 − 관측 (%p) 지도. 둘 다 0인 칸은 바다색, 육지는 draw_sic과 같은 색, polar hole 검정"""
    ax.imshow(np.zeros_like(err), origin="lower", cmap=ListedColormap(["#0b2545"]))
    im = ax.imshow(np.where(both_zero, np.nan, err), origin="lower", cmap="RdBu_r", vmin=-ERR_LIM, vmax=ERR_LIM)
    land = np.full(err.shape, np.nan)
    land[surf == SURF_LAND] = 0
    land[surf == SURF_COAST] = 1
    land[surf == SURF_LAKE] = 2
    ax.imshow(land, origin="lower",
              cmap=ListedColormap(["#9a9a8f", "#6e6e66", "#7fa7c9"]), vmin=0, vmax=2)
    ax.imshow(np.where(surf == SURF_POLEHOLE, 1.0, np.nan), origin="lower", cmap=ListedColormap(["#000000"]))
    ax.set_xticks([]); ax.set_yticks([])
    return im


def draw_track(ax, upto, today, d: dt.date, error_map=False):
    """지나온 길(출항 흰 실선, 복항 회색 점선) + 그날 구간 빨간 굵은 선. 오차 지도는 노랑·초록"""
    c_out, c_ret, c_day = ("#ffd166", "#ffd166", "#1a9850") if error_map else ("#ffffff", "#c7c7c7", "#ff3b3b")
    for leg, color, label in [("outbound", c_out, "출항 (지나온 길)"),
                              ("return", c_ret, "복항 (지나온 길)")]:
        pts = [p for p in upto if p["leg"] == leg]
        if pts:
            x, y = xy(pts)
            ax.plot(x, y, color=color, lw=0.9, alpha=0.7, ls="-" if leg == "outbound" else "--", label=label)
    if today:
        x, y = xy(today)
        ax.plot(x, y, color=c_day, lw=2.6, label=f"{d:%m-%d} 구간 (UTC)")
        ax.scatter([x[0], x[-1]], [y[0], y[-1]], s=28, color=c_day, edgecolor="white", zorder=5)
    if upto:
        ax.legend(loc="lower left", fontsize=8, facecolor="#0b2545", labelcolor="white", framealpha=0.8)


def plot_one(sic, surf, upto, today, d, title, out, dpi, err=None):
    """sic 지도 한 장. err=(오차 %p, 둘 다 0인 칸)을 주면 오차 지도"""
    fig, ax = plt.subplots(figsize=(7.5, 9))
    if err is None:
        im = draw_sic(ax, sic, surf)
        draw_track(ax, upto, today, d)
    else:
        im = draw_error(ax, err[0], err[1], surf)
        draw_track(ax, upto, today, d, error_map=True)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, extend="neither" if err is None else "both")
    cb.set_label("SIC (%)" if err is None else "예측 - 관측 (%p)")   # 보통 하이픈 (나눔고딕에 − 없음)
    ax.set_title(title, fontsize=10)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main():
    args = get_args()
    t0 = time.time()
    track = load_track()
    region = load_eval_region()
    n_done, missing = 0, []
    for y in args.years:
        base = dt.date(y, 7, 31)
        preds = {}
        for k in sorted({k.replace("_error", "") for k in args.kinds if k != "OBS"}):   # C_error는 C 예측을 씀
            p = pred_path(MODELS[k][0], base)
            if not p.exists():
                missing.append(str(p.name)); print(f"[건너뜀] {p.name} 없음 → 먼저 예측"); continue
            preds[k] = load_prediction(p)
        track_note = "항적: 2026 PANSTAR ACRO (Global Fishing Watch)"
        versions = [(OUT_DIR_NOTRACK, False)]                                     # 항적 없음 (모든 해)
        if y == TRACK_YEAR and not args.no_track_only:
            versions.append((OUT_DIR, True))                                      # 항적 있음 (2026만)
        for i in range(61):
            d = base + dt.timedelta(days=i + 1)
            obs_ok = has_sic(d)
            if not obs_ok:
                print(f"[알림] {d} 관측 SIC 없음 → 예측 지도만"); missing.append(f"OBS {d}")
            surf = load_surface(d) if obs_ok else load_surface(nearest_obs(d))
            if i == 0:
                u, c = np.unique(surf, return_counts=True)
                print(f"[{y}] 육지 구분 확인 {d}: " + ", ".join(f"{int(a)}={int(b):,}칸" for a, b in zip(u, c)))
            obs = load_sic(d) if obs_ok else None
            upto, today = track_until(track, d)
            for k in args.kinds:
                mk = k.replace("_error", "")
                if k == "OBS":
                    if obs is None:
                        continue
                    sic, head, err = obs, f"관측 SIC {d}", None
                elif mk not in preds:
                    continue
                else:
                    pr = preds[mk]
                    sic = pr["sic"][pr["dates"].index(d)]
                    head = f"{MODELS[mk][1]} 예측 SIC {d}  (기준일 {base}, 예측 {i + 1}일째)"
                    err = None
                    if k.endswith("_error"):
                        if obs is None:
                            continue
                        ok = np.isfinite(sic) & np.isfinite(obs)
                        e = np.where(ok, (sic - obs) * 100, np.nan)
                        err = (e, ok & (sic == 0) & (obs == 0))
                        m = daily_metrics(sic, obs, region)
                        head = (f"오차 = {MODELS[mk][1]} 예측 - 관측, {d}  (예측 {i + 1}일째)\n"
                                f"평가 영역 MAE {m['mae_pct']:.1f}%p · IIEE {m['iiee_km2'] / 1e6:.3f}백만 km² · "
                                f"편향 {m['bias_pct']:+.1f}%p")
                for out_root, with_track in versions:
                    tr_up, tr_day = (upto, today) if with_track else ([], [])
                    note = f"  ·  {track_note}" if with_track else ""
                    if err is None:
                        sie = np.nansum(sic >= ICE) * CELL_KM2 / 1e6
                        title = (f"{head}\nSIE {sie:.2f}백만 km²{note}\n"
                                 f"노란선: 15% 빙연 · 빨강 사각: polar hole · 회색: 육지")
                    else:
                        title = (f"{head}\n" + (f"{track_note}\n" if note else "") +
                                 f"빨강: 예측이 많음 · 파랑: 예측이 적음 · 남색: 둘 다 얼음 없음 · 검정 사각: polar hole · 회색: 육지")
                    plot_one(sic, surf, tr_up, tr_day, d, title, out_root / str(y) / k / f"sic_{d:%Y%m%d}.png",
                             args.dpi, err=err)
                    n_done += 1
        print(f"[{y}] 끝 (누적 {n_done}장, {(time.time() - t0) / 60:.1f}분)")
    print(f"[끝] {n_done}장 저장: {OUT_DIR}, {OUT_DIR_NOTRACK}  ({(time.time() - t0) / 60:.1f}분)")
    if missing:
        print(f"[빠진 것] {len(missing)}개: " + ", ".join(missing[:20]))


if __name__ == "__main__":
    main()
