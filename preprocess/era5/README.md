# era5 — ERA5 전처리 코드
download_preprocess_era5.py : 한 달씩 받기 → 전처리 → ../../era5_processed/ 저장 → 원본 삭제
compare_mentor_era5.py      : 멘토님 ERA5와 우리 결과 비교
verify_era5_vs_weekly.py    : 결과를 7일 평균 내서 기존 seaicedata 주별 파일과 비교
diagnose_wind_vs_weekly.py  : 바람(uas, vas) 차이 진단
실행: conda activate seaice 후 이 폴더에서 실행
저장·읽기 경로: 코드 위치 기준 ../../era5_processed/ (2026-11-13 수정)
자세한 내용: 메인 README 1.4, 2.2, 2.3, 2.4, 7
