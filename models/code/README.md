# code — 모델·평가 코드
실행: conda activate seaice 후 이 폴더에서 실행

sic_common.py          : 공통 — 경로, SIC 일별 읽기, 평가 영역(확대 영역 ∩ active_09), 항적 칸, 예측 파일 형식
metrics.py             : 날짜별 지표 — IIEE(O/U), MAE, 편향, SIE 차이, 정확도·정밀도·재현율·F1, 항적 MAE, 기술 점수
run_baselines.py       : 기준 예측 PER·CLIM 만들기 → ../../results/predictions/
evaluate_predictions.py: predictions 안의 모든 모델 평가 → ../../results/comparison/ (CSV + 곡선 그림)
train_cnn.py           : CNN 학습 + 기준일부터 이어서 예측 → ../trained/<이름>/, ../../results/predictions/ (메인 README 4.6)

순서: python run_baselines.py → python train_cnn.py --gpu <빈 GPU> → python evaluate_predictions.py --no-show
새 모델은 예측을 같은 형식(<모델>_base<기준일>.npz)으로 저장하면 evaluate_predictions.py 곡선에 자동으로 추가됨
자세한 내용: 메인 README 4.2, 6장
