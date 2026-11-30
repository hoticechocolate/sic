"""
CNN 학습 + 기준일부터 이어서 예측 (메인 README 4.3 ~ 4.6, 1단계) — 서버에서 실행

기본값 = README 4.6에서 정한 CNN(3일) 설정
    입력      직전 3일 × 하루 8장(SIC, tos, tas, rlds, rsds, uas, vas, "ERA5 있음" 표시) + "tos 있음" 1장 = 25장
    모델      Conv 3×3 48채널 → ReLU → Dropout2d 0.1  (×3층) → Conv 1×1 → 변화량 1장
    예측      내일 SIC = 오늘 SIC + 변화량 (B4)
    0~1 처리  손실은 자르기 전 값으로, 다음 날 입력으로 넘길 때와 최종 예측만 clamp (B3)
    손실      MSE, 정답 SIC가 있는 칸(바다)만 (C1, C2)
    이어 보기 5일 (C7) — 예측한 날을 다시 넣을 때 ERA5 = 0, "ERA5 없음" (4.3)
    학습      배치 16, Adam 0.001, val 손실이 3 epoch 안 줄면 학습률 ½, 30 epoch 끝까지 (C3 ~ C5)
    샘플      train(1988-01-14 ~ 2015-12-31)·val(2016 ~ 2020) 기간 안의 모든 날 중
              입력 3일 + 이어 볼 5일에 SIC·ERA5가 다 있는 날 (D1, D2, A4)
    저장      models/trained/<이름>/ : best.pt(val 최저), last.pt(마지막), history.csv, loss.png, config.json
    예측      val 최저 모델로 기준일(7/31) 다음 날부터 끝 날(9/30)까지 이어서 → results/predictions/<이름>_base<기준일>.npz (D4)

실행 (서버):
    cd /workspace/dlwjdwn/daily_cnn_20260901/daily_sic_cnn/models/code
    nvidia-smi                                      # 빈 GPU 확인
    python -u train_cnn.py --gpu 2 2>&1 | tee train_CNN3.log
    python -u train_cnn.py --gpu 2 --predict-only   # 학습 없이 저장된 best.pt로 예측만

나중에 비교할 실험 (README 4.6.5) 은 옵션만 바꿔서:
    --days 7 --name CNN7  /  --layers 5 --channels 64  /  --batchnorm  /  --target direct  /  --loss mae  /  --rollout 10

날짜(계절) 입력 C (사용자 결정 2026-11-19): --doy
    예측할 날(내일)의 "1년 중 며칠째"를 sin·cos 지도 2장으로 입력에 추가 (25 → 27장)
    이어서 예측할 때도 실제 날짜를 계속 넣음 (ERA5처럼 0으로 비우지 않음)
    python -u train_cnn.py --gpu 2 --rollout 10 --doy --name CNN3_r10_doy

ERA5 평년값 D (사용자 결정 2026-11-20): --era5-clim
    예측한 날을 다시 넣을 때 ERA5 = 0 대신 그 날짜의 평년값 (cache/era5_clim.npy, 먼저 preprocess/build_era5_clim.py)
    학습 때 이어 보는 구간도 똑같이 평년값. "ERA5 있음" 표시는 그대로 0 (= 실제 날씨 아님)
    python -u train_cnn.py --gpu 2 --rollout 10 --doy --era5-clim --name CNN3_r10_doy_clim

61일 val 오차 (사용자 결정 2026-11-21, README 4.5)
    epoch마다 val 해 2016–2020 각 7/31에서 61일 이어서 예측 → 평가 영역의 MAE·IIEE를 61일·5개 해 평균
    history.csv에 val61_mae_pct, val61_iiee_km2 추가, 해별 값은 val61_years.csv, 그림 val61.png
    61일 MAE 최저 모델은 best61.pt로 따로 저장 (기록용). 예측에는 지금처럼 best.pt(10일 val 손실 최저)를 씀
    --ckpt best61 --pred-name <다른 이름>: best61.pt로 예측해서 따로 저장 (사용자 결정 2026-11-28, ConvLSTM 비교용)

10일 val 손실과 61일 IIEE 두 기준으로 각각 고름 (사용자 결정 2026-11-28, README 4.5)
    best.pt = 10일 val 손실 최저 → 학습 끝의 2026 예측에 씀 (지금까지와 같음, 이전 모델과 비교용)
    best61_iiee.pt = 61일 IIEE 최저 → 학습 뒤 따로 예측: --predict-only --ckpt best61_iiee --pred-name <이름>_iiee
    best61.pt(61일 MAE 최저)·last.pt도 계속 저장
    epoch마다 epochs/ep01.pt … ep30.pt 저장 → 나중에 기준을 바꿔도 다시 학습할 필요 없음. --ckpt ep12 처럼 고를 수 있음
    주의: best61_iiee는 val 해(2016–2020)로 고름 → val 해 평가는 좋게 보이는 쪽으로 치우침, 공정한 비교는 2026·test

U-Net (2단계, 사용자 결정 2026-11-21): --arch unet
    C 설정 그대로, 모델 구조만 U-Net. 4단계(해상도 4개 = 3번 줄임), 시작 채널 --unet-ch (단계마다 2배)
    단계마다 [Conv 3×3 → ReLU → Dropout2d] × 2, 배치 정규화 없음 (C와 같음)
    줄이기: 최댓값 풀링 2×2 / 키우기: 양선형 보간 2배 → Conv 3×3 → ReLU, 줄이기 전 지도를 옆에 이어 붙임
    출력: Conv 1×1 → 변화량 1장 (C와 같음). --layers, --channels는 쓰지 않음
    python -u train_cnn.py --gpu 2 --rollout 10 --doy --arch unet --unet-ch 16 --name UNet3_r10_doy

메모리 아끼기 (사용자 결정 2026-11-21): --checkpoint
    학습할 때 이어 보는 날마다 모델 안의 중간 결과를 버렸다가, 기울기를 구할 때 그날 계산을 다시 함
    (torch.utils.checkpoint, Dropout 무작위 상태도 그대로 다시 씀) → 결과는 같고 메모리는 크게 줄고 약 30 % 느려짐
    U-Net이 GPU 메모리가 모자라서 추가 (2026-11-21)

배치 정규화 (U-Net 과적합 줄이기, 사용자 결정 2026-11-23): --arch unet --batchnorm
    U-Net 블록: [Conv 3×3 → 배치 정규화 → ReLU → Dropout2d] × 2, 키우기: 보간 → Conv 3×3 → 배치 정규화 → ReLU
    --checkpoint와 같이 쓸 때, 다시 계산하는 동안에는 배치 정규화의 이동 평균을 고치지 않음 (두 번 고쳐지는 것 막기)
    python -u train_cnn.py --gpu 2 --rollout 10 --doy --arch unet --unet-ch 16 --batchnorm --checkpoint --name UNet3_r10_doy_bn

ConvLSTM (2단계, README 4.2 순서 5, 사용자 결정 2026-11-27): --arch convlstm
    하루씩 차례로 읽으며 "기억"(숨은 상태 지도 h·c)을 다음 날로 넘김. --days = 기준일 전에 먼저 읽히는 날 수 (3, 다음에 14)
    하루 입력 = [SIC, ERA5 6종, "ERA5 있음"] + "tos 있음" + 그날 읽고 예측할 다음 날의 sin·cos = 11장 (C와 같은 정보)
    --lstm-layers 2 × --lstm-hidden 32, 커널 3×3, 층 사이·출력 앞 Dropout2d, 출력 Conv 1×1 → 변화량
    읽기: 입력 첫날 … 마지막 날을 차례로 넣음 (마지막 날을 넣은 뒤 나온 값이 첫 예측), 그 뒤로는 예측을 다시 넣음 (ERA5 = 0, "없음")
    이어 보기 10일 동안 기억도 계속 이어짐. --era5-clim은 쓰지 않음
    python -u train_cnn.py --gpu 2 --days 3 --rollout 10 --doy --arch convlstm --checkpoint --name ConvLSTM3_r10_doy

ConvGRU (2단계, README 4.2 순서 6, 사용자 결정 2026-11-28): --arch convgru
    ConvLSTM과 같은 방식(하루씩 읽기, 이어 보기, 입력 11장, 2층 × 숨은 32, Dropout 위치)에 기억 구조만 GRU
    기억 h 하나, 문 2개: 갱신 z·리셋 r = σ(Conv3×3([입력, h])), 새 내용 n = tanh(Conv3×3([입력, r·h])), h = (1−z)·n + z·h
    층 수·숨은 채널은 --lstm-layers, --lstm-hidden을 같이 씀. 파라미터 92,673개 (ConvLSTM 123,553개)
    python -u train_cnn.py --gpu 2 --days 3 --rollout 10 --doy --arch convgru --checkpoint --name ConvGRU3_r10_doy

3D CNN (2단계, README 4.2 순서 6, 사용자 결정 2026-11-30): --arch cnn3d
    C와 같은 크기(--layers 3 × --channels 48, ReLU, Dropout 0.1)에서 합성곱만 3×3 → 3(날짜)×3×3
    입력을 (하루 11장 × 날짜 3) 덩어리로 봄: 하루 8장 + 날짜와 상관없는 3장(tos 있음, 예측할 날 sin·cos)을 날마다 똑같이 붙임
    마지막에 날짜 축 전체를 합치는 합성곱(커널 = 날 수, 날마다 다른 가중치) → ReLU → Dropout → 1×1 → 변화량 (사용자 결정: 다)
    이어서 예측(rollout)은 C와 같음 (모델 안에서 입력 모양만 바꿈). 파라미터 145,825개 (C 53,329개)
    python -u train_cnn.py --gpu 2 --rollout 10 --doy --arch cnn3d --checkpoint --name CNN3D3_r10_doy
"""
from __future__ import annotations

import argparse
import contextlib
import os
import sys


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=None, help="저장 이름 (기본: CNN<days>)")
    ap.add_argument("--gpu", default="2", help="쓸 GPU 번호 (nvidia-smi 기준, C8)")
    ap.add_argument("--seed", type=int, default=42)                       # C9
    ap.add_argument("--days", type=int, default=3)                        # 4.2
    ap.add_argument("--arch", choices=["cnn", "unet", "convlstm", "convgru", "cnn3d"], default="cnn",
                    help="모델 구조 (unet·convlstm·convgru·cnn3d: 2단계)")
    ap.add_argument("--lstm-hidden", type=int, default=32, help="ConvLSTM·ConvGRU 숨은 채널 수")
    ap.add_argument("--lstm-layers", type=int, default=2, help="ConvLSTM·ConvGRU 층 수")
    ap.add_argument("--unet-ch", type=int, default=16, help="U-Net 시작 채널 (단계마다 2배)")
    ap.add_argument("--unet-levels", type=int, default=4, help="U-Net 단계 수 (해상도 개수)")
    ap.add_argument("--layers", type=int, default=3)                      # B1
    ap.add_argument("--channels", type=int, default=48)                   # B1
    ap.add_argument("--act", choices=["relu", "leakyrelu", "gelu"], default="relu")   # B2
    ap.add_argument("--target", choices=["delta", "direct"], default="delta")        # B4
    ap.add_argument("--loss", choices=["mse", "mae"], default="mse")      # C1
    ap.add_argument("--batch", type=int, default=16)                      # C3
    ap.add_argument("--lr", type=float, default=1e-3)                     # C4
    ap.add_argument("--epochs", type=int, default=30)                     # C5
    ap.add_argument("--dropout", type=float, default=0.1)                 # C6
    ap.add_argument("--batchnorm", action="store_true")                   # C6-2 (기본: 없음)
    ap.add_argument("--rollout", type=int, default=5)                     # C7
    ap.add_argument("--doy", action="store_true", help="예측할 날의 날짜(sin·cos 2장) 입력 추가 (C)")
    ap.add_argument("--era5-clim", action="store_true", help="예측한 날의 ERA5 = 0 대신 평년값 (D)")
    ap.add_argument("--checkpoint", action="store_true", help="메모리 아끼기: 학습 때 날마다 중간 결과를 다시 계산")
    ap.add_argument("--base", default="2026-07-31", help="예측 기준일")
    ap.add_argument("--end", default="2026-09-30", help="예측 끝 날짜")
    ap.add_argument("--predict-only", action="store_true", help="학습 없이 best.pt로 예측만")
    ap.add_argument("--ckpt", default="best",
                    help="예측에 쓸 저장 모델: best(10일 val 최저, 기본), best61_iiee(61일 IIEE 최저), "
                         "best61(61일 MAE 최저), last(마지막), epNN(그 epoch, 예: ep12)")
    ap.add_argument("--pred-name", default=None,
                    help="예측 파일에 붙일 이름 (기본: --name). 예) --ckpt best61 --pred-name ConvLSTM3_r10_doy_b61")
    return ap.parse_args()


ARGS = parse_args()
# GPU 고르기: torch를 불러오기 전에 정해야 함 (C8)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = ARGS.gpu
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import datetime as dt  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

from metrics import daily_metrics  # noqa: E402
from sic_common import EXP_DIR, NX, NY, load_eval_region, parse_date, save_prediction  # noqa: E402

CACHE_DIR = EXP_DIR / "cache"
TRAINED_DIR = EXP_DIR / "models" / "trained"
ERA5_VARS = ["tos", "tas", "rlds", "rsds", "uas", "vas"]
TRAIN = (dt.date(1988, 1, 14), dt.date(2015, 12, 31))     # 5장
VAL = (dt.date(2016, 1, 1), dt.date(2020, 12, 31))
EPOCH0 = dt.date(1970, 1, 1)
VAL61_YEARS = [2016, 2017, 2018, 2019, 2020]               # 61일 val 오차: 각 해 7/31 시작 (사용자 결정 2026-11-21)
VAL61_STEPS = 61                                           # 8/1 ~ 9/30
PER_DAY = 1 + len(ERA5_VARS) + 1                           # SIC + ERA5 6 + "ERA5 있음" = 8


# ── 재현성 (C9) ──────────────────────────────────────────────────
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── 날짜(계절) 특징 (C) ──────────────────────────────────────────
def doy_features(dates):
    """날짜 목록 → (N,2) [sin, cos] of 2π × (1년 중 며칠째 − 1) / 365.25"""
    a = np.array([2 * np.pi * (d.timetuple().tm_yday - 1) / 365.25 for d in dates], np.float32)
    return np.stack([np.sin(a), np.cos(a)], axis=1)


def clim_slot(d):
    """월·일 → 0~365 (윤년 달력, 2/29 = 59). build_era5_clim.py의 slot과 같아야 함 (D)"""
    return (dt.date(2000, d.month, d.day) - dt.date(2000, 1, 1)).days


# ── 캐시 읽기 (A1) ───────────────────────────────────────────────
class Cache:
    def __init__(self, era5_clim=False):
        t0 = time.time()
        print(f"[캐시] {CACHE_DIR} 읽는 중 (메모리에 16비트로 올림)")
        days = np.load(CACHE_DIR / "dates.npy")
        self.dates = [EPOCH0 + dt.timedelta(days=int(d)) for d in days]
        self.pos = {d: k for k, d in enumerate(self.dates)}
        self.sic = np.load(CACHE_DIR / "sic.npy")                          # (T,448,304) 0–1, NaN
        self.era5 = np.empty((len(self.dates), len(ERA5_VARS), NY, NX), np.float16)       # (T,6,448,304)
        for i, v in enumerate(ERA5_VARS):                                    # 복사본을 덜 만들려고 하나씩
            self.era5[:, i] = np.load(CACHE_DIR / f"{v}.npy", mmap_mode="r")
            np.nan_to_num(self.era5[:, i], copy=False, nan=0.0)              # ERA5 없는 날 대비 (현재 없음)
        self.sic_ok = np.load(CACHE_DIR / "sic_available.npy")
        self.era5_ok = np.load(CACHE_DIR / "era5_available.npy")
        self.tos_valid = np.load(CACHE_DIR / "tos_valid.npy").astype(np.float32)          # (448,304)
        self.doy = doy_features(self.dates)                                  # (T,2) sin·cos (C)
        self.slot = np.array([clim_slot(d) for d in self.dates])             # (T,) 평년값 자리 (D)
        self.clim = None
        if era5_clim:
            p = CACHE_DIR / "era5_clim.npy"
            if not p.exists():
                raise SystemExit(f"[중단] {p} 없음 → 먼저 preprocess/build_era5_clim.py")
            self.clim = np.load(p)                                           # (366,6,448,304) 16비트
            print(f"[캐시] ERA5 평년값 {self.clim.shape} 읽음 (D)")
        gb = (self.sic.nbytes + self.era5.nbytes) / 1e9
        print(f"[캐시] {len(self.dates):,}일, {gb:.1f} GB, {time.time() - t0:.0f}초")

    def sample_starts(self, period, days, rollout):
        """t = 마지막 입력 날. 입력 t-days+1 … t 와 정답 t+1 … t+rollout 이 모두 기간 안에 있고 자료가 다 있는 t."""
        out = []
        for k, d in enumerate(self.dates):
            if k - days + 1 < 0 or self.dates[k - days + 1] < period[0]:
                continue
            if k + rollout >= len(self.dates) or self.dates[k + rollout] > period[1]:
                continue
            ins = range(k - days + 1, k + 1)
            outs = range(k + 1, k + rollout + 1)
            if all(self.sic_ok[i] and self.era5_ok[i] for i in ins) and all(self.sic_ok[j] for j in outs):
                out.append(k)
        return np.array(out)

    def batch(self, ks, days, rollout, device):
        """배치 k들 → 입력(B, days, 8, H, W), 바다 표시(B,H,W), 정답(B, rollout, H, W)  (GPU, float32)"""
        ks = np.asarray(ks)
        ins = ks[:, None] + np.arange(-days + 1, 1)[None]                 # (B, days)
        outs = ks[:, None] + np.arange(1, rollout + 1)[None]              # (B, rollout)
        sic_in = torch.from_numpy(self.sic[ins]).to(device).float()       # (B,days,H,W) NaN 포함
        era = torch.from_numpy(self.era5[ins]).to(device).float()         # (B,days,6,H,W)
        sea = torch.isfinite(sic_in[:, -1])                               # 마지막 입력 날 SIC가 있는 칸
        sic_in = torch.nan_to_num(sic_in, nan=0.0)                         # A4: 빈칸 0
        flag = torch.ones_like(sic_in[:, :, None])                        # "ERA5 있음" = 1
        x = torch.cat([sic_in[:, :, None], era, flag], dim=2)             # (B,days,8,H,W)
        y = torch.from_numpy(self.sic[outs]).to(device).float()            # (B,rollout,H,W) NaN = 손실 제외
        return x, sea, y


# ── 모델 (B1, B2, C6, C6-2) ─────────────────────────────────────
# ── 배치 정규화 + 메모리 아끼기 (2026-11-23) ──────────────────────
# checkpoint는 기울기를 구할 때 앞 계산을 한 번 더 함 → 그때 배치 정규화의 이동 평균(예측 때 쓰는 값)이
# 한 번 더 고쳐지는 것을 막음. 정규화 결과(배치 평균·분산 사용)는 처음 계산과 같음.
# 다시 계산할 때도 처음과 똑같은 함수(이동 평균 자리 포함)를 부르고 momentum만 0으로 줌
# → 이동 평균 = (1 − 0) × 이동 평균 + 0 × 배치 값 = 그대로 (2026-11-23 고침: None을 넘기면
#   checkpoint가 "저장한 값 개수가 다름" 에러를 냄)
_RECOMPUTE = [False]


@contextlib.contextmanager
def _recompute_ctx():
    _RECOMPUTE[0] = True
    try:
        yield
    finally:
        _RECOMPUTE[0] = False


def _ckpt_context():
    return contextlib.nullcontext(), _recompute_ctx()                    # (처음 계산, 다시 계산)


class BN2d(nn.BatchNorm2d):
    def forward(self, x):
        if self.training and _RECOMPUTE[0]:
            return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias,
                                True, 0.0, self.eps)                        # momentum 0 → 이동 평균 그대로
        return super().forward(x)


class SimpleCNN(nn.Module):
    def __init__(self, in_ch, ch, layers, act, dropout, batchnorm):
        super().__init__()
        acts = dict(relu=nn.ReLU, leakyrelu=lambda: nn.LeakyReLU(0.01), gelu=nn.GELU)
        blocks, c = [], in_ch
        for _ in range(layers):
            blocks.append(nn.Conv2d(c, ch, 3, padding=1))
            if batchnorm:
                blocks.append(BN2d(ch))
            blocks.append(acts[act]())
            if dropout > 0:
                blocks.append(nn.Dropout2d(dropout))
            c = ch
        blocks.append(nn.Conv2d(ch, 1, 1))
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x)[:, 0]


class CNN3D(nn.Module):
    """3D CNN (2단계). 입력은 C와 같은 (B, days*8 + extra, H, W) → 안에서 (B, 8+extra, days, H, W)로 바꿈.
    extra(tos 있음, sin·cos)는 날짜와 상관없어서 날마다 똑같이 붙임.
    [Conv3d 3×3×3 → ReLU → Dropout3d] × layers → 날짜 축 합치기 Conv3d (days×1×1) → ReLU → Dropout2d → Conv2d 1×1"""
    def __init__(self, days, per_day, extra, ch, layers, act, dropout):
        super().__init__()
        acts = dict(relu=nn.ReLU, leakyrelu=lambda: nn.LeakyReLU(0.01), gelu=nn.GELU)
        self.days, self.per_day = days, per_day
        blocks, c = [], per_day + extra
        for _ in range(layers):
            blocks.append(nn.Conv3d(c, ch, 3, padding=1))
            blocks.append(acts[act]())
            if dropout > 0:
                blocks.append(nn.Dropout3d(dropout))
            c = ch
        self.net = nn.Sequential(*blocks)
        self.merge = nn.Conv3d(ch, ch, (days, 1, 1))                    # 날짜 축 전체 → 1, 날마다 다른 가중치
        self.post = nn.Sequential(acts[act](), nn.Dropout2d(dropout) if dropout > 0 else nn.Identity())
        self.out = nn.Conv2d(ch, 1, 1)

    def forward(self, x):
        B, _, H, W = x.shape
        n = self.days * self.per_day
        d = x[:, :n].reshape(B, self.days, self.per_day, H, W).transpose(1, 2)      # (B, 8, days, H, W)
        e = x[:, n:, None].expand(-1, -1, self.days, -1, -1)                        # (B, extra, days, H, W)
        h = self.merge(self.net(torch.cat([d, e], dim=1)))[:, :, 0]                 # (B, ch, H, W)
        return self.out(self.post(h))[:, 0]


class UNet(nn.Module):
    """U-Net (2단계). 단계마다 [Conv3×3 → (배치 정규화) → 활성화 → Dropout2d] × 2.
    줄이기: MaxPool 2×2, 키우기: 양선형 보간 2배 → Conv3×3 → (배치 정규화) → 활성화, 같은 단계의 줄이기 전 지도와 이어 붙임."""
    def __init__(self, in_ch, base, levels, act, dropout, batchnorm=False):
        super().__init__()
        acts = dict(relu=nn.ReLU, leakyrelu=lambda: nn.LeakyReLU(0.01), gelu=nn.GELU)

        def conv(i, o):                                                   # Conv3×3 → (배치 정규화) → 활성화
            return [nn.Conv2d(i, o, 3, padding=1)] + ([BN2d(o)] if batchnorm else []) + [acts[act]()]

        def block(i, o):
            mods = conv(i, o)
            if dropout > 0:
                mods.append(nn.Dropout2d(dropout))
            mods += conv(o, o)
            if dropout > 0:
                mods.append(nn.Dropout2d(dropout))
            return nn.Sequential(*mods)

        ch = [base * 2 ** i for i in range(levels)]                     # 예: 16, 32, 64, 128
        self.enc = nn.ModuleList()
        c = in_ch
        for o in ch:
            self.enc.append(block(c, o))
            c = o
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(levels - 1, 0, -1):
            self.up.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                         *conv(ch[i], ch[i - 1])))
            self.dec.append(block(2 * ch[i - 1], ch[i - 1]))
        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, enc in enumerate(self.enc):
            x = enc(x)
            if i < len(self.enc) - 1:
                skips.append(x)
                x = self.pool(x)
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], dim=1))
        return self.out(x)[:, 0]


class ConvLSTMNet(nn.Module):
    """ConvLSTM (2단계). step(하루 입력, h1, c1, h2, c2, …) → (변화량 (B,H,W), 새 h1, c1, …)
    층마다 Conv3×3([입력, h]) → 4개 문(i, f, o, g). 층 사이·출력 앞에만 Dropout2d (기억 h·c 자체에는 안 씀)."""
    def __init__(self, in_ch, hidden, layers, dropout):
        super().__init__()
        self.hidden = hidden
        self.cells = nn.ModuleList(nn.Conv2d((in_ch if l == 0 else hidden) + hidden, 4 * hidden, 3, padding=1)
                                   for l in range(layers))
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.head = nn.Conv2d(hidden, 1, 1)

    def init_state(self, B, H, W, device):
        return [torch.zeros(B, self.hidden, H, W, device=device) for _ in range(2 * len(self.cells))]

    def step(self, x, *state):
        new, inp = [], x
        for l, conv in enumerate(self.cells):
            h, c = state[2 * l], state[2 * l + 1]
            i, f, o, g = torch.chunk(conv(torch.cat([inp, h], dim=1)), 4, dim=1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(c)
            new += [h, c]
            inp = self.drop(h)
        return (self.head(inp)[:, 0], *new)


class ConvGRUNet(nn.Module):
    """ConvGRU (2단계). step(하루 입력, h1, h2, …) → (변화량 (B,H,W), 새 h1, h2, …) — ConvLSTMNet과 같은 사용법
    층마다 Conv3×3([입력, h]) → 문 2개(z 갱신, r 리셋), Conv3×3([입력, r·h]) → 새 내용 n, h = (1−z)·n + z·h.
    층 사이·출력 앞에만 Dropout2d (기억 h 자체에는 안 씀)."""
    def __init__(self, in_ch, hidden, layers, dropout):
        super().__init__()
        self.hidden = hidden
        ins = [(in_ch if l == 0 else hidden) + hidden for l in range(layers)]
        self.gates = nn.ModuleList(nn.Conv2d(c, 2 * hidden, 3, padding=1) for c in ins)
        self.cands = nn.ModuleList(nn.Conv2d(c, hidden, 3, padding=1) for c in ins)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.head = nn.Conv2d(hidden, 1, 1)

    def init_state(self, B, H, W, device):
        return [torch.zeros(B, self.hidden, H, W, device=device) for _ in range(len(self.gates))]

    def step(self, x, *state):
        new, inp = [], x
        for l, (gate, cand) in enumerate(zip(self.gates, self.cands)):
            h = state[l]
            z, r = torch.chunk(torch.sigmoid(gate(torch.cat([inp, h], dim=1))), 2, dim=1)
            n = torch.tanh(cand(torch.cat([inp, r * h], dim=1)))
            h = (1 - z) * n + z * h
            new.append(h)
            inp = self.drop(h)
        return (self.head(inp)[:, 0], *new)


def rollout_lstm(model, x, sea, steps, tos_valid, target, doy=None, ckpt=False):
    """ConvLSTM·ConvGRU 이어서 예측. x(B,days,8,H,W)를 하루씩 읽고(마지막 날을 읽은 뒤 나온 값이 첫 예측),
    그 뒤 steps−1일은 예측을 다시 넣음 (ERA5 = 0, "없음"). doy: (B, days−1+steps, 2) 넣는 날마다 '다음 날'의 sin·cos.
    반환: 자르기 전 예측 steps개 (rollout()과 같은 모양)"""
    B, D = x.shape[:2]
    H, W = x.shape[-2:]
    state = model.init_state(B, H, W, x.device)
    raws, cur = [], None
    for j in range(D - 1 + steps):
        if j < D:
            cur = x[:, j]                                                 # 실제 관측한 날
        parts = [cur, tos_valid.expand(B, 1, H, W)]
        if doy is not None:
            parts.append(doy[:, j][:, :, None, None].expand(B, 2, H, W))
        inp = torch.cat(parts, dim=1)
        if ckpt and torch.is_grad_enabled():
            res = checkpoint(model.step, inp, *state, use_reentrant=False, context_fn=_ckpt_context)
        else:
            res = model.step(inp, *state)
        out, state = res[0], list(res[1:])
        if j < D - 1:                                                     # 먼저 읽는 날: 기억만 쌓음
            continue
        today = cur[:, 0]
        raw = today + out if target == "delta" else out
        raws.append(raw)
        if len(raws) == steps:
            break
        nxt = torch.clamp(raw, 0.0, 1.0) * sea                            # 다음 날로: 0~1, 빈칸 자리는 0
        cur = torch.cat([nxt[:, None], torch.zeros_like(cur[:, 1:])], dim=1)   # ERA5 = 0, "ERA5 없음" = 0
    return raws


def step_input(window, tos_valid, doy=None):
    """window: 길이 days의 (B,8,H,W) 목록 → (B, days*8+1 [+2], H, W). doy: (B,2) 예측할 날의 sin·cos (C)"""
    B = window[0].shape[0]
    parts = window + [tos_valid.expand(B, 1, -1, -1)]
    if doy is not None:
        H, W = window[0].shape[-2:]
        parts.append(doy[:, :, None, None].expand(B, 2, H, W))
    return torch.cat(parts, dim=1)


def rollout(model, x, sea, steps, tos_valid, target, doy=None, clim=None, ckpt=False):
    """입력 x(B,days,8,H,W)에서 steps일 이어서 예측. 자르기 전 예측 목록(손실용) 반환 (B3, 4.3).
    doy: (B, steps, 2) 각 단계에서 예측할 날의 sin·cos, 없으면 None (C)
    clim: (평년값 GPU 텐서 (366,6,H,W), 자리 (B, steps)) 각 단계에서 예측한 날의 평년값, 없으면 ERA5 = 0 (D)
    ckpt: True면 날마다 모델 안의 중간 결과를 버리고 기울기 구할 때 다시 계산 (메모리 아끼기, 결과 같음)"""
    window = [x[:, i] for i in range(x.shape[1])]
    raws = []
    for i in range(steps):
        today = window[-1][:, 0]                                          # 오늘 SIC (빈칸 0)
        inp = step_input(window, tos_valid, None if doy is None else doy[:, i])
        if ckpt and torch.is_grad_enabled():
            out = checkpoint(model, inp, use_reentrant=False,              # preserve_rng_state 기본 True → Dropout 같게
                             context_fn=_ckpt_context)                       # 다시 계산할 때 배치 정규화 이동 평균 고치지 않음
        else:
            out = model(inp)
        raw = today + out if target == "delta" else out                   # B4
        raws.append(raw)
        nxt = torch.clamp(raw, 0.0, 1.0) * sea                            # 다음 날로: 0~1, 빈칸 자리는 0
        if clim is None:
            era0 = torch.zeros_like(window[-1][:, 1:1 + len(ERA5_VARS)])  # ERA5 = 0
        else:
            era0 = clim[0][clim[1][:, i]].float()                         # 예측한 날의 평년값 (D)
        flag0 = torch.zeros_like(nxt[:, None])                            # "ERA5 없음"
        window = window[1:] + [torch.cat([nxt[:, None], era0, flag0], dim=1)]
    return raws


def masked_loss(raws, y, kind):
    """이어 본 날들의 평균. 정답이 NaN인 칸(육지 등)은 뺌 (C2)."""
    total = 0.0
    for i, raw in enumerate(raws):
        t = y[:, i]
        m = torch.isfinite(t)
        d = raw[m] - t[m]
        total = total + ((d ** 2).mean() if kind == "mse" else d.abs().mean())
    return total / len(raws)


def run_epoch(model, cache, ks, args, device, tos_valid, opt=None, clim_t=None):
    train = opt is not None
    model.train(train)
    if train:
        ks = np.random.permutation(ks)                                    # 날짜 섞기 (C3)
    losses, n = 0.0, 0
    with torch.set_grad_enabled(train):
        for i in range(0, len(ks), args.batch):
            kb = ks[i:i + args.batch]
            x, sea, y = cache.batch(kb, args.days, args.rollout, device)
            outs = np.asarray(kb)[:, None] + np.arange(1, args.rollout + 1)[None]   # 예측할 날 t+1 … t+rollout
            if args.arch in ("convlstm", "convgru"):                       # 넣는 날마다 '다음 날' 날짜
                nxts = np.asarray(kb)[:, None] + np.arange(-args.days + 2, args.rollout + 1)[None]
                doy = torch.from_numpy(cache.doy[nxts]).to(device) if args.doy else None
                raws = rollout_lstm(model, x, sea, args.rollout, tos_valid, args.target, doy,
                                    ckpt=args.checkpoint and train)
            else:
                doy = torch.from_numpy(cache.doy[outs]).to(device) if args.doy else None          # (C)
                clim = (clim_t, torch.from_numpy(cache.slot[outs]).to(device)) if clim_t is not None else None   # (D)
                raws = rollout(model, x, sea, args.rollout, tos_valid, args.target, doy, clim,
                               ckpt=args.checkpoint and train)
            loss = masked_loss(raws, y, args.loss)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            losses += float(loss.detach()) * len(kb)
            n += len(kb)
    return losses / n


# ── 기준일부터 이어서 예측 (6.2) ─────────────────────────────────
@torch.no_grad()
def predict_from(model, cache, args, device, tos_valid, base, steps, clim_t=None):
    """기준일 base까지 실제 관측을 넣고 steps일 이어서 예측 → (steps, H, W) numpy, 0~1, 빈칸 NaN"""
    k = cache.pos[base]
    ins = range(k - args.days + 1, k + 1)
    bad = [cache.dates[i].isoformat() for i in ins if not (cache.sic_ok[i] and cache.era5_ok[i])]
    if bad:
        raise SystemExit(f"[중단] 기준일 입력 날짜에 자료가 없음: {bad}")
    model.eval()
    sic_in = torch.from_numpy(cache.sic[list(ins)]).to(device).float()[None]
    era = torch.from_numpy(cache.era5[list(ins)]).to(device).float()[None]
    sea = torch.isfinite(sic_in[:, -1])
    sic_in = torch.nan_to_num(sic_in, nan=0.0)
    x = torch.cat([sic_in[:, :, None], era, torch.ones_like(sic_in[:, :, None])], dim=2)
    fut = [base + dt.timedelta(days=i + 1) for i in range(steps)]
    doy = torch.from_numpy(doy_features(fut)).to(device)[None] if args.doy else None    # 미래 날짜도 정확히 앎 (C)
    clim = None
    if clim_t is not None:                                                 # 예측한 날마다 그 날짜의 평년값 (D)
        clim = (clim_t, torch.tensor([[clim_slot(d) for d in fut]], device=device))
    if args.arch in ("convlstm", "convgru"):
        nxt_days = [base + dt.timedelta(days=j - args.days + 2) for j in range(args.days - 1 + steps)]
        doy_l = torch.from_numpy(doy_features(nxt_days)).to(device)[None] if args.doy else None
        raws = rollout_lstm(model, x, sea, steps, tos_valid, args.target, doy_l)
    else:
        raws = rollout(model, x, sea, steps, tos_valid, args.target, doy, clim)
    preds = torch.stack([torch.clamp(r, 0, 1) for r in raws], 1)[0]        # 최종 예측: 0~1 (B3)
    preds = torch.where(sea[0][None], preds, torch.full_like(preds, float("nan")))   # 빈칸 자리는 NaN
    return preds.cpu().numpy()


def forecast(model, cache, args, device, tos_valid, clim_t=None):
    base, end = parse_date(args.base), parse_date(args.end)
    steps = (end - base).days
    preds = predict_from(model, cache, args, device, tos_valid, base, steps, clim_t)
    dates = [base + dt.timedelta(days=i + 1) for i in range(steps)]
    p = save_prediction(args.pred_name or args.name, base, dates, preds)
    print(f"[예측] {dates[0]} ~ {dates[-1]} ({steps}일) 저장: {p}")


def val61(model, cache, args, device, tos_valid, region, clim_t=None):
    """61일 val 오차: 해마다 7/31에서 61일 예측 → 평가 영역 MAE(%p)·IIEE(km²)의 61일 평균 (실제 SIC 없는 날은 뺌)"""
    per_year = {}
    for y in VAL61_YEARS:
        base = dt.date(y, 7, 31)
        preds = predict_from(model, cache, args, device, tos_valid, base, VAL61_STEPS, clim_t)
        maes, iiees = [], []
        for i in range(VAL61_STEPS):
            k = cache.pos[base + dt.timedelta(days=i + 1)]
            if not cache.sic_ok[k]:
                continue
            m = daily_metrics(preds[i], cache.sic[k].astype(np.float32), region)
            maes.append(m["mae_pct"]); iiees.append(m["iiee_km2"])
        per_year[y] = (float(np.mean(maes)), float(np.mean(iiees)))
    mae = float(np.mean([v[0] for v in per_year.values()]))
    iiee = float(np.mean([v[1] for v in per_year.values()]))
    return mae, iiee, per_year


def plot_val61(hist, out):
    ep = [h["epoch"] for h in hist]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, title in [(axs[0], "val_loss", "val loss (10-day rollout)"),
                           (axs[1], "val61_mae_pct", "61-day val MAE (%p)"),
                           (axs[2], "val61_iiee_km2", "61-day val IIEE (km2)")]:
        ax.plot(ep, [h[key] for h in hist], marker="o", ms=3)
        b = min(hist, key=lambda h: h[key])
        ax.axvline(b["epoch"], color="gray", ls="--", lw=1, label=f"min (epoch {b['epoch']})")
        ax.set_title(title); ax.set_xlabel("epoch"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def plot_history(hist, out):
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ep, [h["train_loss"] for h in hist], label="train")
    ax.plot(ep, [h["val_loss"] for h in hist], label="val")
    best = min(hist, key=lambda h: h["val_loss"])
    ax.axvline(best["epoch"], color="gray", ls="--", lw=1, label=f"val best (epoch {best['epoch']})")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.set_yscale("log"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def main():
    args = ARGS
    args.name = args.name or f"CNN{args.days}"
    set_seed(args.seed)
    if not torch.cuda.is_available():
        raise SystemExit("[중단] GPU를 찾지 못함 (--gpu 번호 확인)")
    device = torch.device("cuda:0")                                       # CUDA_VISIBLE_DEVICES로 고른 GPU
    print(f"GPU {args.gpu}: {torch.cuda.get_device_name(0)}  |  설정: {vars(args)}")

    out_dir = TRAINED_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Cache(args.era5_clim)
    tos_valid = torch.from_numpy(cache.tos_valid).to(device)[None, None]  # (1,1,H,W)
    clim_t = torch.from_numpy(cache.clim).to(device) if cache.clim is not None else None   # GPU에 16비트, 약 0.6 GB (D)
    in_ch = args.days * PER_DAY + 1 + (2 if args.doy else 0)
    if args.arch in ("convlstm", "convgru"):
        if args.era5_clim:
            raise SystemExit(f"[중단] --arch {args.arch}은 --era5-clim을 쓰지 않음")
        in_ch = PER_DAY + 1 + (2 if args.doy else 0)                      # 하루 입력 (11장)
        Net, nm = (ConvLSTMNet, "ConvLSTM") if args.arch == "convlstm" else (ConvGRUNet, "ConvGRU")
        model = Net(in_ch, args.lstm_hidden, args.lstm_layers, args.dropout).to(device)
        desc = f"{nm} {args.lstm_layers}층 × 숨은 {args.lstm_hidden}, 먼저 읽는 날 {args.days}일"
    elif args.arch == "cnn3d":
        if args.era5_clim or args.batchnorm:
            raise SystemExit("[중단] --arch cnn3d는 --era5-clim·--batchnorm을 쓰지 않음")
        model = CNN3D(args.days, PER_DAY, 1 + (2 if args.doy else 0), args.channels, args.layers,
                      args.act, args.dropout).to(device)
        desc = f"3D CNN 은닉 {args.layers}층 × {args.channels} (커널 3×3×3), 날짜 {args.days}일 → 날짜 축 합성곱"
    elif args.arch == "unet":
        div = 2 ** (args.unet_levels - 1)
        if NY % div or NX % div:
            raise SystemExit(f"[중단] 격자 {NY}×{NX}가 {div}로 나누어지지 않음 (--unet-levels 확인)")
        model = UNet(in_ch, args.unet_ch, args.unet_levels, args.act, args.dropout, args.batchnorm).to(device)
        desc = (f"U-Net {args.unet_levels}단계, 채널 {[args.unet_ch * 2 ** i for i in range(args.unet_levels)]}"
                + (", 배치 정규화" if args.batchnorm else ""))
    else:
        model = SimpleCNN(in_ch, args.channels, args.layers, args.act, args.dropout, args.batchnorm).to(device)
        desc = f"은닉 {args.layers}층 × {args.channels}"
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[모델] 입력 {in_ch}장, {desc}, 파라미터 {n_par:,}개")

    if not args.predict_only:
        region = load_eval_region()                                       # 61일 val 오차용 평가 영역 (6.1)
        tr = cache.sample_starts(TRAIN, args.days, args.rollout)
        va = cache.sample_starts(VAL, args.days, args.rollout)
        print(f"[샘플] train {len(tr):,}개, val {len(va):,}개 (입력 {args.days}일 + 이어 보기 {args.rollout}일)")
        with open(out_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(dict(vars(args), in_channels=in_ch, params=n_par, train_samples=len(tr),
                           val_samples=len(va), started=dt.datetime.now().isoformat(timespec="seconds")),
                      f, ensure_ascii=False, indent=2)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)   # C4
        hist, best, rising, best61, best61i = [], float("inf"), 0, float("inf"), float("inf")
        (out_dir / "epochs").mkdir(exist_ok=True)
        years_rows = []
        for ep in range(1, args.epochs + 1):
            t0 = time.time()
            trl = run_epoch(model, cache, tr, args, device, tos_valid, opt, clim_t)
            val = run_epoch(model, cache, va, args, device, tos_valid, None, clim_t)
            lr = opt.param_groups[0]["lr"]
            sched.step(val)
            rising = rising + 1 if hist and val > hist[-1]["val_loss"] else 0
            v61_mae, v61_iiee, v61_years = val61(model, cache, args, device, tos_valid, region, clim_t)
            years_rows += [(ep, y, a, b) for y, (a, b) in v61_years.items()]
            hist.append(dict(epoch=ep, train_loss=trl, val_loss=val, val61_mae_pct=v61_mae,
                             val61_iiee_km2=v61_iiee, lr=lr, sec=round(time.time() - t0, 1)))
            mark = ""
            if val < best:
                best = val
                torch.save(model.state_dict(), out_dir / "best.pt")
                mark = "  ← val 최저, best.pt 저장"
            if v61_mae < best61:
                best61 = v61_mae
                torch.save(model.state_dict(), out_dir / "best61.pt")
                mark += "  ← 61일 MAE 최저, best61.pt 저장"
            if v61_iiee < best61i:
                best61i = v61_iiee
                torch.save(model.state_dict(), out_dir / "best61_iiee.pt")
                mark += "  ← 61일 IIEE 최저, best61_iiee.pt 저장"
            torch.save(model.state_dict(), out_dir / "epochs" / f"ep{ep:02d}.pt")
            print(f"epoch {ep:2d}/{args.epochs} | train {trl:.6f} | val {val:.6f} | "
                  f"61일 MAE {v61_mae:.2f}%p IIEE {v61_iiee / 1e6:.3f}백만km² | lr {lr:.2e} | {hist[-1]['sec']:.0f}초{mark}")
            if rising >= 5:
                print(f"  [경고] val 손실이 {rising}번 연속 올랐음 → 과적합 의심 (README 4.5)")
            torch.save(model.state_dict(), out_dir / "last.pt")
            with open(out_dir / "history.csv", "w", encoding="utf-8") as f:
                f.write("epoch,train_loss,val_loss,val61_mae_pct,val61_iiee_km2,lr,sec\n")
                for h in hist:
                    f.write(f"{h['epoch']},{h['train_loss']},{h['val_loss']},{h['val61_mae_pct']},"
                            f"{h['val61_iiee_km2']},{h['lr']},{h['sec']}\n")
            with open(out_dir / "val61_years.csv", "w", encoding="utf-8") as f:
                f.write("epoch,year,mae_pct,iiee_km2\n")
                for r in years_rows:
                    f.write(",".join(str(v) for v in r) + "\n")
            plot_history(hist, out_dir / "loss.png")
            plot_val61(hist, out_dir / "val61.png")
        b61 = min(hist, key=lambda h: h["val61_mae_pct"])
        b61i = min(hist, key=lambda h: h["val61_iiee_km2"])
        print(f"[학습 끝] val 최저 {best:.6f} (epoch {min(hist, key=lambda h: h['val_loss'])['epoch']})"
              f" | 61일 MAE 최저 {b61['val61_mae_pct']:.2f}%p (epoch {b61['epoch']})"
              f" | 61일 IIEE 최저 {b61i['val61_iiee_km2'] / 1e6:.3f}백만km² (epoch {b61i['epoch']})")

    ck = out_dir / "epochs" / f"{args.ckpt}.pt" if args.ckpt.startswith("ep") else out_dir / f"{args.ckpt}.pt"
    if not ck.exists():
        raise SystemExit(f"[중단] {ck} 없음")
    model.load_state_dict(torch.load(ck, map_location=device))
    print(f"[예측 모델] {ck.name}" + (f" → 예측 이름 {args.pred_name}" if args.pred_name else ""))
    forecast(model, cache, args, device, tos_valid, clim_t)
    print("다음: python -u evaluate_predictions.py --no-show  → 곡선에 이 모델이 추가됨")


if __name__ == "__main__":
    sys.exit(main())
