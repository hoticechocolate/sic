"""
예측 평가 + 날짜별 차이 곡선 (메인 README 6.2, 6.3) — conda 환경 `seaice`

results\\predictions\\ 안의 <모델>_base<기준일>.npz 를 모두 읽어서
날마다 실제 SIC와 비교한다. 모델이 늘어나면 다시 실행만 하면 곡선에 추가된다.

평가 칸: 확대 영역(행 127~311, 열 44~261) ∩ active_09 ∩ 예측·실제 둘 다 값이 있는 칸
실제 SIC가 없는 날(2026-08-09, 08-10)은 빈칸으로 둔다 (5장)

결과 (results\\comparison\\)
- metrics_base<기준일>.csv : 날짜 × 모델별 지표 전부 + 기술 점수
- curves_base<기준일>.png  : IIEE(O/U), MAE, 편향, SIE 차이, F1, 항적 MAE 곡선
- skill_base<기준일>.png   : 기술 점수 (IIEE·MAE × PER 대비·CLIM 대비)
- 화면: 모델마다 기술 점수가 처음 0 아래로 내려간 날

실행:
    cd /d E:\\daily_cnn_20260901\\daily_sic_cnn\\models\\code
    python evaluate_predictions.py                     # 기준일 2026-07-31
    python evaluate_predictions.py --base 2026-07-31 --no-show
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from metrics import daily_metrics, skill
from sic_common import (BASE_DATE, COMP_DIR, ENTRY_DATE, PRED_DIR, TRANSIT, has_sic,
                        load_eval_region, load_prediction, load_sic, parse_date, track_cells)

# 한글 글꼴: 있는 것을 순서대로 찾아 씀 (노트북 = 맑은 고딕, 서버 = 나눔고딕, 2026-11-16)
from matplotlib import font_manager
_have = {f.name for f in font_manager.fontManager.ttflist}
_kor = next((n for n in ["Malgun Gothic", "NanumGothic", "NanumBarunGothic", "AppleGothic",
                         "Noto Sans CJK KR", "Noto Sans KR"] if n in _have), None)
if _kor:
    plt.rcParams["font.family"] = _kor
else:
    print("[알림] 한글 글꼴이 없어 그림의 한글이 깨질 수 있음 (서버: apt-get install -y fonts-nanum 후 ~/.cache/matplotlib 삭제)")
plt.rcParams["axes.unicode_minus"] = False

REFS = ["PER", "CLIM"]
SKILL_ON = [("iiee_km2", "IIEE"), ("mae_pct", "MAE")]


def load_all(base: dt.date) -> list[dict]:
    files = sorted(PRED_DIR.glob(f"*_base{base:%Y%m%d}.npz"))
    preds = [load_prediction(p) for p in files]
    order = {m: i for i, m in enumerate(REFS)}                 # PER, CLIM을 맨 앞에
    preds.sort(key=lambda p: (order.get(p["model"], len(REFS)), p["model"]))
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE_DATE.isoformat())
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    base = parse_date(args.base)

    preds = load_all(base)
    if not preds:
        raise SystemExit(f"[중단] {PRED_DIR}에 *_base{base:%Y%m%d}.npz 가 없습니다 (먼저 run_baselines.py)")
    print(f"기준일 {base}, 모델 {len(preds)}개: {[p['model'] for p in preds]}")

    region = load_eval_region()
    print(f"평가 영역: {int(region.sum()):,}칸 (확대 영역 ∩ active_09)\n")

    all_dates = sorted({d for p in preds for d in p["dates"]})
    truth = {}
    for d in all_dates:
        if has_sic(d):
            truth[d] = load_sic(d)
        else:
            print(f"  [알림] {d} 실제 SIC 없음 → 이 날은 비교에서 뺌")

    # 날짜 × 모델 지표
    rows = {}                                                  # (모델, 날짜) → dict
    for p in preds:
        for k, d in enumerate(p["dates"]):
            r = dict(model=p["model"], date=d.isoformat(), lead_day=(d - base).days)
            if d in truth:
                r.update(daily_metrics(p["sic"][k], truth[d], region, track_cells(d)))
            rows[(p["model"], d)] = r

    # 기술 점수 (PER 대비, CLIM 대비 × IIEE, MAE)
    for (m, d), r in rows.items():
        for ref in REFS:
            for key, name in SKILL_ON:
                rr = rows.get((ref, d), {})
                r[f"skill_{name}_vs_{ref}"] = skill(r.get(key, np.nan), rr.get(key, np.nan))

    # CSV
    COMP_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = COMP_DIR / f"metrics_base{base:%Y%m%d}.csv"
    fields = []
    for r in rows.values():
        fields += [k for k in r if k not in fields]
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows.values():
            w.writerow(r)
    print(f"\n저장: {out_csv}")

    # 기술 점수가 처음 0 아래로 내려간 날
    print("\n기술 점수가 처음 0 아래로 내려간 날 (그 전날까지가 '믿을 수 있는 마지막 날', 6.2)")
    for p in preds:
        for ref in REFS:
            if p["model"] == ref or not any((ref, d) in rows for d in p["dates"]):
                continue
            for _, name in SKILL_ON:
                first = next((d for d in p["dates"]
                              if np.isfinite(rows[(p["model"], d)][f"skill_{name}_vs_{ref}"])
                              and rows[(p["model"], d)][f"skill_{name}_vs_{ref}"] < 0), None)
                txt = f"{first} (예측 {(first - base).days}일째)" if first else "기간 내내 0 이상"
                print(f"  {p['model']:6s} {name:4s} vs {ref:4s}: {txt}")

    # 그림
    def series(m, key):
        return [rows[(m, d)].get(key, np.nan) for d in all_dates if (m, d) in rows]

    def mark(ax):
        ax.axvspan(TRANSIT[0], TRANSIT[1] + dt.timedelta(days=1), color="#ffd166", alpha=0.25, lw=0)
        ax.axvline(ENTRY_DATE, color="#e4572e", lw=1.2, ls="--")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
        ax.grid(alpha=0.3)

    def x_of(m):
        return [d for d in all_dates if (m, d) in rows]

    panels = [("iiee_km2", "IIEE (km²)"), ("mae_pct", "MAE (%p)"), ("bias_pct", "편향 예측−실제 (%p)"),
              ("sie_diff_km2", "SIE 차이 예측−실제 (km²)"), ("f1", "F1 (15% 기준)"),
              ("track_mae_pct", "항적 위 MAE (%p)")]
    fig, axs = plt.subplots(3, 2, figsize=(14, 12), sharex=True)
    for ax, (key, title) in zip(axs.flat, panels):
        for p in preds:
            m = p["model"]
            line, = ax.plot(x_of(m), series(m, key), lw=1.6, label=m)
            if key == "iiee_km2":   # IIEE는 O/U도 점선으로
                ax.plot(x_of(m), series(m, "iiee_o_km2"), lw=0.8, ls=":", color=line.get_color())
                ax.plot(x_of(m), series(m, "iiee_u_km2"), lw=0.8, ls="-.", color=line.get_color())
        if key in ("bias_pct", "sie_diff_km2"):
            ax.axhline(0, color="k", lw=0.8)
        ax.set_title(title + ("   (실선 전체 · 점선 O 과대 · 일점쇄선 U 과소)" if key == "iiee_km2" else ""),
                     fontsize=10)
        mark(ax)
    axs.flat[0].legend(fontsize=9)
    fig.suptitle(f"날짜별 예측 오차 — 기준일 {base} (빨간 점선: 진입 8/31, 노란 띠: 북극권 통과 8/31~9/9)",
                 fontsize=12)
    fig.tight_layout()
    out1 = COMP_DIR / f"curves_base{base:%Y%m%d}.png"
    fig.savefig(out1, dpi=130, bbox_inches="tight")
    print(f"\n저장: {out1}")

    fig2, axs2 = plt.subplots(2, 2, figsize=(14, 8), sharex=True, sharey=True)
    for i, ref in enumerate(REFS):
        for j, (_, name) in enumerate(SKILL_ON):
            ax = axs2[i, j]
            for p in preds:
                if p["model"] == ref:
                    continue
                ax.plot(x_of(p["model"]), series(p["model"], f"skill_{name}_vs_{ref}"), lw=1.6, label=p["model"])
            ax.axhline(0, color="k", lw=1)
            ax.set_title(f"기술 점수 {name}, {ref} 대비 (0보다 크면 {ref}보다 나음)", fontsize=10)
            mark(ax)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=9)
    fig2.suptitle(f"기술 점수 = 1 − 모델 오차 ÷ 기준 오차 — 기준일 {base}", fontsize=12)
    fig2.tight_layout()
    out2 = COMP_DIR / f"skill_base{base:%Y%m%d}.png"
    fig2.savefig(out2, dpi=130, bbox_inches="tight")
    print(f"저장: {out2}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
