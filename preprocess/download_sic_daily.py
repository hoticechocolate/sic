"""
G02202 V6 일별 SIC (북반구) 다운로드 스크립트  — 사용자 PC에서 실행

받는 곳 : https://noaadata.apps.nsidc.org/NOAA/G02202_V6/north/daily/<연도>/
기간    : 1988-01-14 ~ 2026-10-10   (메인 README 2.1)
저장    : daily_sic_cnn\\raw_sic_daily\\   (받은 파일 그대로, 연도 구분 없이 한 폴더)

실행:
    cd C:\\sic\\daily_cnn_20260901\\daily_sic_cnn\\preprocess
    python download_sic_daily.py              # 전체 받기
    python download_sic_daily.py --dry-run    # 받을 목록만 확인 (다운로드 안 함)
    python download_sic_daily.py --years 1988 # 특정 연도만 (테스트용)

특징:
- 이미 받은 파일(크기가 맞는 것)은 건너뜀 → 중간에 끊겨도 다시 실행하면 이어서 받음
- 받는 중인 파일은 .part로 저장했다가 다 받으면 이름을 바꿈 → 깨진 파일이 남지 않음
- 실패한 파일은 3번까지 재시도, 그래도 실패하면 download_report.csv에 기록
- 끝나면 기간 안에서 파일이 없는 날짜를 missing_dates.csv로 저장
  (README §5: 1988-01-14 이후는 위성 결측 구간이 없음 → 빠진 날이 있으면 확인 필요)
- 파일 이름에 'icdr'(근실시간판)이 있으면 경고 (README 7장)

필요 패키지: 없음 (파이썬 기본 기능만 사용)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
from pathlib import Path

# ── 설정 ─────────────────────────────────────────────────────────
BASE_URL = "https://noaadata.apps.nsidc.org/NOAA/G02202_V6/north/daily/"
START = dt.date(1988, 1, 14)
END = dt.date(2026, 10, 10)

SCRIPT_DIR = Path(__file__).resolve().parent          # ...\daily_sic_cnn\preprocess
OUT_DIR = SCRIPT_DIR.parent / "raw_sic_daily"          # ...\daily_sic_cnn\raw_sic_daily
REPORT_CSV = OUT_DIR / "download_report.csv"
MISSING_CSV = OUT_DIR / "missing_dates.csv"

WORKERS = 4          # 동시에 받는 파일 수 (서버에 부담 주지 않도록 작게)
RETRIES = 3
TIMEOUT = 60         # 초

# sic_psn25_YYYYMMDD_<센서>_<버전>.nc
FILE_RE = re.compile(r"^sic_psn25_(\d{8})_([A-Za-z0-9]+)_(.+)\.nc$")


# ── 목록 읽기 ────────────────────────────────────────────────────
class _LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            for k, v in attrs:
                if k == "href" and v:
                    self.links.append(v)


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "sic-research-download/1.0"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return r.read()


def list_year(year: int) -> list[str]:
    """연도 폴더 안의 .nc 파일 이름 목록."""
    html = fetch(f"{BASE_URL}{year}/").decode("utf-8", errors="replace")
    p = _LinkParser()
    p.feed(html)
    names = {Path(h.split("?")[0]).name for h in p.links}
    return sorted(n for n in names if FILE_RE.match(n))


def remote_size(url: str) -> int | None:
    req = urllib.request.Request(url, method="HEAD",
                                 headers={"User-Agent": "sic-research-download/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            n = r.headers.get("Content-Length")
            return int(n) if n else None
    except Exception:
        return None


# ── 다운로드 ─────────────────────────────────────────────────────
def download_one(year: int, name: str) -> tuple[str, str, str]:
    """(파일이름, 결과, 메모) 반환. 결과: downloaded / skipped / failed"""
    url = f"{BASE_URL}{year}/{name}"
    dest = OUT_DIR / name
    size = remote_size(url)

    if dest.exists() and (size is None or dest.stat().st_size == size):
        return name, "skipped", "이미 있음"

    part = dest.with_suffix(dest.suffix + ".part")
    last_err = ""
    for attempt in range(1, RETRIES + 1):
        try:
            data = fetch(url)
            if size is not None and len(data) != size:
                raise IOError(f"크기 불일치 {len(data)} != {size}")
            part.write_bytes(data)
            part.replace(dest)
            return name, "downloaded", f"{len(data):,} bytes"
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(2 * attempt)
    if part.exists():
        part.unlink()
    return name, "failed", last_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="목록만 확인하고 받지 않음")
    ap.add_argument("--years", type=int, nargs="*", help="특정 연도만 (예: --years 1988 1989)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    years = args.years or list(range(START.year, END.year + 1))

    # 1) 받을 목록 만들기
    targets: list[tuple[int, str]] = []
    dates_found: dict[dt.date, list[str]] = {}
    for y in years:
        try:
            names = list_year(y)
        except urllib.error.HTTPError as e:
            print(f"[{y}] 목록 실패: HTTP {e.code}")
            continue
        except Exception as e:  # noqa: BLE001
            print(f"[{y}] 목록 실패: {type(e).__name__}: {e}")
            continue
        kept = 0
        for n in names:
            d = dt.datetime.strptime(FILE_RE.match(n).group(1), "%Y%m%d").date()
            if START <= d <= END:
                targets.append((y, n))
                dates_found.setdefault(d, []).append(n)
                kept += 1
        print(f"[{y}] 서버 파일 {len(names)}개 → 기간 안 {kept}개")

    print(f"\n받을 파일: {len(targets):,}개")

    # 경고: 같은 날짜에 파일이 여러 개 / 근실시간판
    multi = {d: v for d, v in dates_found.items() if len(v) > 1}
    if multi:
        print(f"[확인 필요] 같은 날짜에 파일이 2개 이상인 날: {len(multi)}일 (예: {next(iter(multi.items()))})")
    icdr = [n for _, n in targets if "icdr" in n.lower()]
    if icdr:
        print(f"[확인 필요] 근실시간판(icdr) 파일 {len(icdr)}개 (예: {icdr[0]})")

    # 빠진 날짜 (선택한 연도 범위 안에서)
    lo = max(START, dt.date(min(years), 1, 1))
    hi = min(END, dt.date(max(years), 12, 31))
    all_days = [lo + dt.timedelta(days=i) for i in range((hi - lo).days + 1)]
    missing = [d for d in all_days if d not in dates_found]
    if dates_found:
        print(f"서버에 있는 마지막 날짜: {max(dates_found)}")
    print(f"기간 안에 파일이 없는 날짜: {len(missing)}일")

    if args.dry_run:
        print("\n--dry-run: 다운로드하지 않고 끝냄")
        return

    with open(MISSING_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["date"])
        w.writerows([[d.isoformat()] for d in missing])

    # 2) 다운로드
    results = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(download_one, y, n) for y, n in targets]
        for i, fut in enumerate(as_completed(futs), 1):
            name, status, note = fut.result()
            results.append((name, status, note))
            if status == "failed":
                print(f"  실패: {name}  {note}")
            if i % 200 == 0 or i == len(futs):
                el = time.time() - t0
                print(f"  진행 {i:,}/{len(futs):,}  ({el / 60:.1f}분)")

    with open(REPORT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "status", "note"])
        w.writerows(sorted(results))

    n_dl = sum(r[1] == "downloaded" for r in results)
    n_sk = sum(r[1] == "skipped" for r in results)
    n_fail = sum(r[1] == "failed" for r in results)
    print("\n── 결과 ──")
    print(f"새로 받음 {n_dl:,} / 건너뜀 {n_sk:,} / 실패 {n_fail:,}")
    print(f"빠진 날짜 {len(missing)}일 → {MISSING_CSV}")
    print(f"상세 기록 → {REPORT_CSV}")
    if n_fail:
        print("실패한 파일이 있으면 같은 명령으로 한 번 더 실행하세요 (받은 파일은 건너뜀).")
        sys.exit(1)


if __name__ == "__main__":
    main()
