"""
XGBoost (3일) — 칸마다 따로 내일 SIC 변화량을 예측 (메인 README 4.2 순서 6, 사용자 결정 2026-11-28)

train_lgbm.py를 복사해 나무 모델만 LightGBM → XGBoost로 바꿈 (사용자 결정 2026-11-28)
    특징·ERA5 지우기·학습 칸·연도·멈춤 값·예측·61일 val은 train_lgbm.py와 똑같음
    XGBoost 설정: 나무를 LightGBM과 같은 방식으로 키움 (오차를 가장 많이 줄이는 잎부터 나눔, 잎 최대 63개)
        tree_method="hist", grow_policy="lossguide", max_leaves=63, max_depth=0
        학습률 0.05, 나무 최대 3,000개, val 손실이 50번 연속 안 좋아지면 멈춤, 시드 42, 서버 CPU 16스레드
    손실: 제곱 오차 (LightGBM L2와 같음). val 기록은 RMSE로 받아 제곱해서 L2로 저장 → LightGBM history.csv와 같은 단위
    변수 중요도: total_gain (LightGBM "gain"과 같은 뜻: 그 변수로 나눌 때 줄어든 손실의 합)
    저장 모델: model.json (val 최저 나무 수까지만 잘라 저장)

이하 train_lgbm.py 설명 그대로 (LightGBM → XGBoost로 읽기)

CNN·U-Net은 지도 전체를 한 번에 보지만, LightGBM은 칸 하나씩 "최근 값들 → 내일 변화량"을 결정 나무로 배운다.

입력 (칸마다 31개, 사용자 결정 ①)
    3일 × [SIC, ERA5 6종(tos, tas, rlds, rsds, uas, vas), "ERA5 있음"]   24개  (C와 같은 정보를 칸별로)
    "tos 있음" 1개, 예측할 날짜 sin·cos 2개                              3개   (C와 같음)
    오늘 SIC의 주변 평균: 3×3칸, 9×9칸 (육지·빈칸 빼고)                  2개   (이웃 정보)
    위치: 행·열 번호                                                     2개
예측할 것: 내일 SIC − 오늘 SIC (변화량) → 내일 = 오늘 + 변화량, 0~1로 자름 (사용자 결정 ②, C와 같음)

예측 기간 ERA5 연습 (사용자 결정 ③, README 4.3)
    LightGBM은 하루씩 학습하므로, 학습 줄마다 최근 m일의 ERA5를 0으로 지우고 "ERA5 없음"(0)으로 표시
    m = 0, 1, 2, 3 을 실제 61일 예측에서 생기는 비율대로: 1/61, 1/61, 1/61, 58/61
    (예측 1일째 0일, 2일째 1일, 3일째 2일, 4 ~ 61일째 3일 모두 없음)

학습 자료 (사용자 결정 ④)
    칸: active_09 마스크(9월에 얼음이 생길 수 있는 칸, 격자 전체) 중 입력 3일·정답이 모두 있는 바다 칸
    train 1988-01-14 ~ 2015-12-31 하루에 칸 --cells-per-day개(기본 2,000)를 무작위로 → 약 2,000만 줄
    val 2016-2020 하루에 --val-cells-per-day개(기본 500) → 약 90만 줄 (멈춤 판단용)

LightGBM 설정 (사용자 결정 ⑤)
    L2 손실, 학습률 0.05, 잎 63개, 나무 최대 3,000개, val 손실이 --early-stop(기본 50)번 연속 안 좋아지면 멈춤
    서버 CPU로 학습 (--threads, 기본 16)

예측 (6.2)
    기준일까지 실제 관측, 그 뒤로 하루씩 이어서 예측 (예측을 다시 넣고, 주변 평균도 예측 지도에서 다시 계산)
    active_09 밖의 바다 칸은 학습하지 않은 칸이라 마지막 관측값을 그대로 둠 (PER과 같음)
    61일 val 오차: 학습 뒤 val 해 2016–2020 각 7/31에서 61일 → 평가 영역 MAE·IIEE (README 4.5, train_cnn.py와 같은 계산)

저장
    ../trained/<이름>/model.json, config.json, importance.csv, importance.png, val61.json, history.csv(나무 수별 val 손실)
    ../../results/predictions/<이름>_base<기준일>.npz  (evaluate_predictions.py가 바로 읽음)

입력 날 수 바꾸기 (사용자 결정 2026-11-27): --days 7
    특징 수 = 날 수 × 8 + 7 (3일 31개, 7일 63개)
    ERA5 지우기 비율도 날 수에 맞춤: m = 0 … 날 수−1 은 각 1/61, m = 날 수(모두 지움)는 (61 − 날 수)/61
    예측만 할 때(--predict-only)도 학습 때와 같은 --days를 줘야 함 (config.json과 다르면 멈춤)
    python -u train_xgb.py --days 7 --name XGB7

실행 (서버, 먼저 pip install xgboost)
    cd /workspace/dlwjdwn/daily_cnn_20260901/daily_sic_cnn/models/code
    nohup python -u train_xgb.py --name XGB3 > train_XGB3.log 2>&1 &
    val 해 예측: python -u train_xgb.py --predict-only --name XGB3 --base 2016-07-31 --end 2016-09-30
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from metrics import daily_metrics  # noqa: E402
from sic_common import EXP_DIR, MASK_DIR, NX, NY, load_eval_region, parse_date, save_prediction  # noqa: E402


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="XGB3")
    ap.add_argument("--days", type=int, default=3, help="입력 날 수 (3: C와 같음)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cells-per-day", type=int, default=2000, help="train 하루에 뽑는 칸 수 (④)")
    ap.add_argument("--val-cells-per-day", type=int, default=500, help="val 하루에 뽑는 칸 수")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=63, help="잎 최대 개수 (max_leaves, LightGBM num_leaves와 같음)")
    ap.add_argument("--trees", type=int, default=3000)
    ap.add_argument("--early-stop", type=int, default=50, help="val 손실이 몇 번 연속 안 좋아지면 멈출지 (⑤)")
    ap.add_argument("--threads", type=int, default=16, help="CPU 스레드 수 (공용 서버라 전부 쓰지 않음)")
    ap.add_argument("--base", default="2026-07-31", help="예측 기준일")
    ap.add_argument("--end", default="2026-09-30", help="예측 끝 날짜")
    ap.add_argument("--predict-only", action="store_true", help="학습 없이 model.json으로 예측만")
    return ap.parse_args()


ARGS = get_args()

CACHE_DIR = EXP_DIR / "cache"
TRAINED_DIR = EXP_DIR / "models" / "trained"
ERA5_VARS = ["tos", "tas", "rlds", "rsds", "uas", "vas"]
TRAIN = (dt.date(1988, 1, 14), dt.date(2015, 12, 31))     # 5장 (train_cnn.py와 같음)
VAL = (dt.date(2016, 1, 1), dt.date(2020, 12, 31))
EPOCH0 = dt.date(1970, 1, 1)
DAYS = ARGS.days                                           # 입력 날 수 (기본 3, C와 같음)
VAL61_YEARS = [2016, 2017, 2018, 2019, 2020]
VAL61_STEPS = 61
MASK_P = np.array([1] * DAYS + [VAL61_STEPS - DAYS], float) / VAL61_STEPS   # 최근 m일 ERA5 지우기 m = 0 … DAYS (③)

FEATURES = ([f"sic_d{d}" for d in range(DAYS)]
            + [f"{v}_d{d}" for d in range(DAYS) for v in ERA5_VARS]
            + [f"era5flag_d{d}" for d in range(DAYS)]
            + ["tos_valid", "doy_sin", "doy_cos", "nb3", "nb9", "row", "col"])   # d0 = 가장 오래된 날, d2 = 오늘


def doy_features(dates):
    """train_cnn.py와 같음: 2π × (1년 중 며칠째 − 1) / 365.25 의 sin·cos"""
    a = np.array([2 * np.pi * (d.timetuple().tm_yday - 1) / 365.25 for d in dates], np.float32)
    return np.stack([np.sin(a), np.cos(a)], axis=1)


def load_active_full() -> np.ndarray:
    """active_09 (격자 전체, 확대 영역으로 자르지 않음) — 학습할 칸 (④)"""
    import netCDF4
    p = MASK_DIR / "monthly" / "active_mask_09.nc"
    with netCDF4.Dataset(p) as ds:
        act = np.asarray(ds["active"][:]).astype(bool)
        y = np.asarray(ds["y"][:])
    return act[::-1, :] if y[0] > y[-1] else act


def box_mean(sic: np.ndarray, k: int) -> np.ndarray:
    """k×k 칸 평균, NaN(육지·빈칸)은 빼고. 값이 하나도 없으면 NaN. (448,304) → (448,304)"""
    ok = np.isfinite(sic)
    v = np.where(ok, sic, 0.0).astype(np.float64)
    r = k // 2

    def box(a):
        p = np.pad(a, ((r + 1, r), (r + 1, r)))
        c = p.cumsum(0).cumsum(1)
        return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]

    s, n = box(v), box(ok.astype(np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / n, np.nan).astype(np.float32)


class Cache:
    """build_cache.py 결과를 디스크에서 바로 읽음 (mmap) — 필요한 날만 메모리로"""
    def __init__(self):
        t0 = time.time()
        days = np.load(CACHE_DIR / "dates.npy")
        self.dates = [EPOCH0 + dt.timedelta(days=int(d)) for d in days]
        self.pos = {d: k for k, d in enumerate(self.dates)}
        self.sic = np.load(CACHE_DIR / "sic.npy", mmap_mode="r")                       # (T,448,304) 0–1, NaN
        self.era5 = [np.load(CACHE_DIR / f"{v}.npy", mmap_mode="r") for v in ERA5_VARS]  # 6 × (T,448,304)
        self.sic_ok = np.load(CACHE_DIR / "sic_available.npy")
        self.era5_ok = np.load(CACHE_DIR / "era5_available.npy")
        self.tos_valid = np.load(CACHE_DIR / "tos_valid.npy").astype(np.float32)
        self.doy = doy_features(self.dates)
        print(f"[캐시] {len(self.dates):,}일 (디스크에서 필요한 날만 읽음), {time.time() - t0:.0f}초")

    def sic_day(self, k):
        return np.asarray(self.sic[k], np.float32)

    def era5_day(self, k):
        e = np.stack([np.asarray(a[k], np.float32) for a in self.era5])                   # (6,448,304)
        return np.nan_to_num(e, nan=0.0)

    def sample_days(self, period):
        """마지막 입력 날 k: 입력 k-2 … k 의 SIC·ERA5 와 정답 k+1 의 SIC가 모두 있고 기간 안"""
        out = []
        for k, d in enumerate(self.dates):
            if k - DAYS + 1 < 0 or k + 1 >= len(self.dates):
                continue
            if self.dates[k - DAYS + 1] < period[0] or self.dates[k + 1] > period[1]:
                continue
            ins = range(k - DAYS + 1, k + 1)
            if all(self.sic_ok[i] and self.era5_ok[i] for i in ins) and self.sic_ok[k + 1]:
                out.append(k)
        return out


ROW, COL = np.meshgrid(np.arange(NY, dtype=np.float32), np.arange(NX, dtype=np.float32), indexing="ij")


def make_features(sics, eras, flags, tos_valid, doy, rr, cc):
    """칸 (rr, cc)의 특징 31개. sics: 3일 SIC 지도 목록, eras: 3일 (6,H,W), flags: 3일 0/1, doy: (2,) 예측할 날"""
    n = len(rr)
    X = np.empty((n, len(FEATURES)), np.float32)
    j = 0
    for s in sics:
        X[:, j] = s[rr, cc]; j += 1
    for d in range(DAYS):
        for i in range(len(ERA5_VARS)):
            X[:, j] = eras[d][i, rr, cc] * flags[d]; j += 1                # 없음이면 0 (4.3)
    for f in flags:
        X[:, j] = f; j += 1
    today = sics[-1]
    X[:, j] = tos_valid[rr, cc]; j += 1
    X[:, j] = doy[0]; X[:, j + 1] = doy[1]; j += 2
    X[:, j] = box_mean(today, 3)[rr, cc]; X[:, j + 1] = box_mean(today, 9)[rr, cc]; j += 2
    X[:, j] = ROW[rr, cc]; X[:, j + 1] = COL[rr, cc]; j += 2
    assert j == len(FEATURES)
    return X


def build_set(cache, ks, active, per_day, rng, label):
    """학습 줄 만들기: 하루에 칸 per_day개, 줄마다 최근 m일 ERA5 지우기 (③)"""
    t0 = time.time()
    Xs, ys, ms = [], [], []
    for n, k in enumerate(ks):
        sics = [cache.sic_day(i) for i in range(k - DAYS + 1, k + 1)]
        tgt = cache.sic_day(k + 1)
        ok = active & np.isfinite(tgt)
        for s in sics:
            ok &= np.isfinite(s)
        rr, cc = np.nonzero(ok)
        if len(rr) == 0:
            continue
        pick = rng.choice(len(rr), size=min(per_day, len(rr)), replace=False)
        rr, cc = rr[pick], cc[pick]
        eras = [cache.era5_day(i) for i in range(k - DAYS + 1, k + 1)]
        m = rng.choice(DAYS + 1, size=len(rr), p=MASK_P)                   # 최근 m일 ERA5 지우기
        doy = cache.doy[k + 1]
        X = make_features(sics, eras, [1.0] * DAYS, cache.tos_valid, doy, rr, cc)
        base = len(sics) * 1                                                # ERA5 열 시작
        for d in range(DAYS):                                               # d번째 날(0=가장 오래됨)은 m > DAYS-1-d 이면 지움
            gone = m > (DAYS - 1 - d)
            X[gone, base + d * len(ERA5_VARS): base + (d + 1) * len(ERA5_VARS)] = 0.0
            X[gone, base + DAYS * len(ERA5_VARS) + d] = 0.0                 # "ERA5 없음"
        Xs.append(X); ys.append((tgt[rr, cc] - sics[-1][rr, cc]).astype(np.float32)); ms.append(m)
        if (n + 1) % 1000 == 0:
            print(f"  [{label}] {n + 1:,}/{len(ks):,}일 ({time.time() - t0:.0f}초)")
    X, y, m = np.concatenate(Xs), np.concatenate(ys), np.concatenate(ms)
    print(f"[{label}] {len(ks):,}일 → {len(y):,}줄, 지운 날 수 비율 m=0..{DAYS}: "
          f"{np.round(np.bincount(m, minlength=DAYS + 1) / len(m), 4)}  ({time.time() - t0:.0f}초)")
    return X, y


def predict_from(model, cache, active, base, steps):
    """기준일 base까지 실제 관측, steps일 이어서 예측 → (steps,448,304), 0~1, 빈칸 NaN"""
    k = cache.pos[base]
    ins = range(k - DAYS + 1, k + 1)
    bad = [cache.dates[i].isoformat() for i in ins if not (cache.sic_ok[i] and cache.era5_ok[i])]
    if bad:
        raise SystemExit(f"[중단] 입력 날 자료 없음: {bad}")
    sics = [cache.sic_day(i) for i in ins]
    eras = [cache.era5_day(i) for i in ins]
    flags = [1.0] * DAYS
    sea = np.isfinite(sics[-1])                                            # train_cnn.py와 같음: 기준일에 값이 있는 칸
    sics = [np.where(sea, np.nan_to_num(s, nan=0.0), np.nan).astype(np.float32) for s in sics]
    use = sea & active                                                     # 모델로 예측할 칸
    rr, cc = np.nonzero(use)
    zero = np.zeros((len(ERA5_VARS), NY, NX), np.float32)
    out = np.full((steps, NY, NX), np.nan, np.float32)
    for i in range(steps):
        day = base + dt.timedelta(days=i + 1)
        doy = doy_features([day])[0]
        X = make_features(sics, eras, flags, cache.tos_valid, doy, rr, cc)
        today = sics[-1]
        nxt = today.copy()                                                 # active 밖은 마지막 값 그대로
        nxt[rr, cc] = np.clip(today[rr, cc] + model.inplace_predict(X), 0.0, 1.0)
        out[i] = nxt
        sics = sics[1:] + [nxt]; eras = eras[1:] + [zero]; flags = flags[1:] + [0.0]   # 다음 날: ERA5 없음
    return out


def val61(model, cache, active, region):
    """train_cnn.py의 val61과 같은 계산: 해마다 7/31에서 61일 → 평가 영역 MAE(%p)·IIEE(km²)의 61일 평균"""
    per_year = {}
    for y in VAL61_YEARS:
        base = dt.date(y, 7, 31)
        preds = predict_from(model, cache, active, base, VAL61_STEPS)
        maes, iiees = [], []
        for i in range(VAL61_STEPS):
            k = cache.pos[base + dt.timedelta(days=i + 1)]
            if not cache.sic_ok[k]:
                continue
            m = daily_metrics(preds[i], cache.sic_day(k), region)
            maes.append(m["mae_pct"]); iiees.append(m["iiee_km2"])
        per_year[y] = dict(mae_pct=float(np.mean(maes)), iiee_km2=float(np.mean(iiees)))
        print(f"  [61일 val] {y}: MAE {per_year[y]['mae_pct']:.2f}%p, IIEE {per_year[y]['iiee_km2'] / 1e6:.3f}백만km²")
    return dict(mae_pct=float(np.mean([v["mae_pct"] for v in per_year.values()])),
                iiee_km2=float(np.mean([v["iiee_km2"] for v in per_year.values()])), years=per_year)


def main():
    import xgboost as xgb
    t_all = time.time()
    out_dir = TRAINED_DIR / ARGS.name
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Cache()
    active = load_active_full()
    print(f"[칸] active_09 {int(active.sum()):,}칸 (학습·예측하는 칸), 입력 {DAYS}일, 특징 {len(FEATURES)}개")

    if not ARGS.predict_only:
        rng = np.random.default_rng(ARGS.seed)
        tr_days, va_days = cache.sample_days(TRAIN), cache.sample_days(VAL)
        print(f"[날] train {len(tr_days):,}일, val {len(va_days):,}일")
        Xtr, ytr = build_set(cache, tr_days, active, ARGS.cells_per_day, rng, "train")
        Xva, yva = build_set(cache, va_days, active, ARGS.val_cells_per_day, rng, "val")
        with open(out_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(dict(vars(ARGS), features=FEATURES, mask_p=MASK_P.tolist(), days=DAYS,
                           n_train=len(ytr), n_val=len(yva)), f, ensure_ascii=False, indent=2)
        params = dict(objective="reg:squarederror", eval_metric="rmse", eta=ARGS.lr,
                      tree_method="hist", grow_policy="lossguide", max_leaves=ARGS.leaves, max_depth=0,
                      nthread=ARGS.threads, seed=ARGS.seed)
        dtr = xgb.QuantileDMatrix(Xtr, ytr, feature_names=FEATURES)
        dva = xgb.QuantileDMatrix(Xva, yva, feature_names=FEATURES, ref=dtr)
        del Xtr, ytr                                                        # 메모리 (LightGBM free_raw_data와 같은 뜻)
        hist = {}
        t0 = time.time()
        model = xgb.train(params, dtr, num_boost_round=ARGS.trees, evals=[(dtr, "train"), (dva, "val")],
                          early_stopping_rounds=ARGS.early_stop, evals_result=hist, verbose_eval=100)
        n_best = model.best_iteration + 1                                   # XGBoost는 0부터 셈 → 나무 개수
        print(f"[학습 끝] 나무 {n_best}개 (val 최저), val L2 {model.best_score ** 2:.6f}, "
              f"{(time.time() - t0) / 60:.1f}분")
        model = model[:n_best]                                              # val 최저까지만 남김
        model.set_param({"nthread": ARGS.threads})                          # 예측도 16스레드
        model.save_model(str(out_dir / "model.json"))
        with open(out_dir / "history.csv", "w", encoding="utf-8") as f:
            f.write("tree,train_l2,val_l2\n")
            for i, (a, b) in enumerate(zip(hist["train"]["rmse"], hist["val"]["rmse"]), 1):
                f.write(f"{i},{a ** 2},{b ** 2}\n")
        score = model.get_score(importance_type="total_gain")
        imp = np.array([score.get(f, 0.0) for f in FEATURES])
        order = np.argsort(imp)[::-1]
        with open(out_dir / "importance.csv", "w", encoding="utf-8") as f:
            f.write("feature,gain,share\n")
            for i in order:
                f.write(f"{FEATURES[i]},{imp[i]},{imp[i] / imp.sum()}\n")
        fig, ax = plt.subplots(figsize=(7, 9))
        ax.barh([FEATURES[i] for i in order[::-1]], imp[order[::-1]] / imp.sum())
        ax.set_xlabel("gain share"); ax.set_title(f"{ARGS.name} feature importance")
        fig.tight_layout(); fig.savefig(out_dir / "importance.png", dpi=120); plt.close(fig)
        print("[변수 중요도 상위 10] " + ", ".join(f"{FEATURES[i]} {imp[i] / imp.sum():.1%}" for i in order[:10]))
        region = load_eval_region()
        v61 = val61(model, cache, active, region)
        print(f"[61일 val] 다섯 해 평균 MAE {v61['mae_pct']:.2f}%p, IIEE {v61['iiee_km2'] / 1e6:.3f}백만km²")
        with open(out_dir / "val61.json", "w", encoding="utf-8") as f:
            json.dump(v61, f, ensure_ascii=False, indent=2)
    else:
        cfg = out_dir / "config.json"
        if cfg.exists():
            trained_days = json.load(open(cfg, encoding="utf-8")).get("days", 3)
            if trained_days != DAYS:
                raise SystemExit(f"[중단] {ARGS.name}은 입력 {trained_days}일로 학습됨 → --days {trained_days}로 실행")
        model = xgb.Booster()
        model.load_model(str(out_dir / "model.json"))
        model.set_param({"nthread": ARGS.threads})

    base, end = parse_date(ARGS.base), parse_date(ARGS.end)
    steps = (end - base).days
    preds = predict_from(model, cache, active, base, steps)
    dates = [base + dt.timedelta(days=i + 1) for i in range(steps)]
    p = save_prediction(ARGS.name, base, dates, preds)
    print(f"[예측] {dates[0]} ~ {dates[-1]} ({steps}일) 저장: {p}  (전체 {(time.time() - t_all) / 60:.1f}분)")
    print("다음: python -u evaluate_predictions.py --no-show  → 곡선에 이 모델이 추가됨")


if __name__ == "__main__":
    main()
