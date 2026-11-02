"""리더보드 점수 기록 (제출 후): outputs/submission_log.csv 맨 아래에 한 줄 추가. 기존 행은 고치지 않는다.

    python src/log_leaderboard.py --round 1 --name e4ens5_mirror --lb-s <리더보드 S> --submitted-at "2026-11-02 11:05"
                                  [--lb-w <리더보드 W>] [--lb-ae <절대오차 합 kWh>] [--lb-norm <정규화 점수>]
                                  [--log <기록 csv>]

- 회차 1~20 (리더보드 제출 총 20회 제한). 같은 회차가 이미 기록돼 있으면 쓰지 않고 멈춘다.
- 제출 폴더 outputs/submissions/<이름>/ 의 forecast.csv·composition.csv SHA256을 계산해 함께 기록한다 (폴더는 읽기만).
- --lb-s는 필수. --lb-w·--lb-ae·--lb-norm은 선택이고 없으면 "미표시"로 적는다 (2026-11-02 화면 확인: 리더보드에 표시되지 않음).
- 리더보드 W ÷ 10 = 로컬 단위 W. 설명회(10/12 "목적함수")의 W에는 0.10이 없고, 로컬 W(src/scoring.py)는 0.10을 포함한다.
- local_S 열: 같은 폴더의 생성 기록(train_final·make_dg_submission이 쓴 "생성만(미제출)" 줄)의 local_S. 없으면 NA.
  같은 폴더에 check 열이 "정정 메모"인 줄이 있으면 가장 마지막 정정 메모의 local_S를 쓰고 출력에 [정정 메모 값 사용] 표시.
- 열은 train_final과 같은 5열 [date, file, method, local_S, check]. date = 제출 날짜, check = "제출 완료".
- --log: 기록 파일 (기본 outputs/submission_log.csv). 시험 실행은 임시 파일로만 한다.
- 엑셀로 열어 저장하지 않는다 (인코딩·따옴표 깨짐). 이 스크립트는 utf-8-sig로 이어 쓰기만 한다.
"""
from __future__ import annotations
import argparse, csv, datetime, hashlib, os, re, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUB = os.path.join(ROOT, "outputs", "submissions")
LOG = os.path.join(ROOT, "outputs", "submission_log.csv")
N_MAX = 20                                           # 리더보드 제출 총 횟수 제한 (CLAUDE.md)
LB_W_SCALE = 10.0                                    # 리더보드 W = 로컬 W × 10 (CLAUDE.md 규정 확인)
COLS = ["date", "file", "method", "local_S", "check"]
MISSING = "미표시"                                    # 리더보드에 표시되지 않아 입력하지 않은 항목


def sha256(p: str) -> str:
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest().upper()


def round_tag(n: int) -> str:
    return f"리더보드 제출 #{n}/{N_MAX}"


def optional_fields(a) -> str:
    """선택 항목 문구. 값이 있으면 기존 형식 그대로, 없으면 "미표시"."""
    w = MISSING if a.lb_w is None else f"{a.lb_w:,.0f} (로컬 단위 W÷{LB_W_SCALE:.0f} = {a.lb_w / LB_W_SCALE:,.0f})"
    ae = MISSING if a.lb_ae is None else f"{a.lb_ae:,.1f} kWh"
    norm = MISSING if a.lb_norm is None else f"{a.lb_norm:.4f}"
    return f"리더보드 W {w} | 절대오차 합 {ae} | 정규화 점수 {norm}"


def build_row(a, log: pd.DataFrame) -> tuple[list, str]:
    """기록할 한 줄과 local_S 출처 표시(정정 메모 값을 쓰면 "[정정 메모 값 사용] …", 아니면 "")."""
    folder = os.path.join(SUB, a.name)
    files = {k: os.path.join(folder, f"{k}.csv") for k in ("forecast", "composition")}
    miss = [p for p in files.values() if not os.path.exists(p)]
    if miss:
        sys.exit(f"[중단] 제출 파일 없음: {miss}")
    if not 1 <= a.round <= N_MAX:
        sys.exit(f"[중단] 회차는 1~{N_MAX}: {a.round}")
    pat = re.compile(rf"^{re.escape(round_tag(a.round))}(\s|\||$)")
    if log.method.astype(str).str.match(pat).any():
        sys.exit(f"[중단] {a.round}회차 기록이 이미 있음 (기존 행은 고치지 않음)")
    try:
        t = datetime.datetime.strptime(a.submitted_at, "%Y-%m-%d %H:%M")
    except ValueError:
        sys.exit(f"[중단] 제출 시각 형식은 'YYYY-MM-DD HH:MM' (KST): {a.submitted_at}")
    rel = f"outputs/submissions/{a.name}/"
    made = log[(log.file == rel) & log.method.astype(str).str.contains("생성만(미제출)", regex=False)]
    local_s = str(made.local_S.iloc[-1]) if len(made) else "NA"
    fixed = log[(log.file == rel) & (log.check == "정정 메모")]
    note = ""
    if len(fixed):                                   # 생성 기록 값이 틀려 정정 메모를 남긴 폴더 → 마지막 정정 값
        note = f"[정정 메모 값 사용] 생성 기록 값 {local_s} 대신 정정 메모({fixed.date.iloc[-1]}) 값"
        local_s = str(fixed.local_S.iloc[-1])
    h = {k: sha256(p) for k, p in files.items()}
    method = (f"{round_tag(a.round)} | 제출 {t:%Y-%m-%d %H:%M} KST | 리더보드 S {a.lb_s:,.0f} | {optional_fields(a)} | "
              f"forecast SHA256 {h['forecast']} | composition SHA256 {h['composition']}")
    return [f"{t:%Y-%m-%d}", rel, method, local_s, "제출 완료"], note


def main() -> int:
    ap = argparse.ArgumentParser(description="리더보드 점수를 submission_log.csv에 한 줄 추가 (기존 행 수정 없음)")
    ap.add_argument("--round", type=int, required=True, help=f"제출 회차 1~{N_MAX}")
    ap.add_argument("--name", required=True, help="제출 폴더 이름 (outputs/submissions/<이름>)")
    ap.add_argument("--lb-s", type=float, required=True, help="리더보드 정산금 S (원)")
    ap.add_argument("--lb-w", type=float, help="리더보드 W (원, 0.10 미포함 정의). 없으면 미표시")
    ap.add_argument("--lb-ae", type=float, help="리더보드 절대오차 합 (kWh). 없으면 미표시")
    ap.add_argument("--lb-norm", type=float, help="리더보드 정규화 점수. 없으면 미표시")
    ap.add_argument("--submitted-at", required=True, help="제출 시각 'YYYY-MM-DD HH:MM' (KST)")
    ap.add_argument("--log", default=LOG, help="기록 파일 (기본 outputs/submission_log.csv, 시험은 임시 파일)")
    a = ap.parse_args()

    if not os.path.exists(a.log):
        sys.exit(f"[중단] 기록 파일 없음: {a.log}")
    log = pd.read_csv(a.log, dtype=str, encoding="utf-8-sig")
    if list(log.columns) != COLS:
        sys.exit(f"[중단] 기록 파일 열이 다름: {list(log.columns)} (기대 {COLS})")
    n0 = len(log)
    row, note = build_row(a, log)
    with open(a.log, "a", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerow(row)
    after = pd.read_csv(a.log, dtype=str, encoding="utf-8-sig")
    if len(after) != n0 + 1 or not after.iloc[:n0].equals(log):
        sys.exit("[오류] 기록 후 확인 실패: 행 수가 1 늘지 않았거나 기존 행이 달라짐")
    print(f"기록 완료: {a.log} ({n0} → {len(after)}행)")
    for k, v in zip(COLS, row):
        print(f"  {k}: {v}")
    if note:
        print(f"  {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
