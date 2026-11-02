"""[FX-SUB] F1 제출 조건 검사 (읽기 전용, 파일을 쓰지 않는다). 규칙: CLAUDE.md [FX-SUB] (2026-11-02 19:53 고정).

    python src/check_fx_sub.py e4csfx5_mirror_dg      # outputs/submissions/<이름>
    python src/check_fx_sub.py <폴더 경로>             # 시험용

조건 (모두 만족해야 제출한다. 하나라도 어긋나면 제출하지 않고 원인을 찾는다):
  1) check_submission 종료 코드 0
  2) official_validator 종료 코드 0
  3) 연간 예측 합계가 e4cs5_mirror_dg(60,578.6 MWh) 대비 ±3% 이내
  4) 묶음별 시간대(ts의 시) 합계의 최댓값 시각이 ts 11~14시
  5) ts 21~5시 예측 합계 0
종료 코드: 0 = 모두 통과, 1 = 하나라도 실패, 2 = 입력 오류.
"""
from __future__ import annotations
import os, subprocess, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUB = os.path.join(ROOT, "outputs", "submissions")
REF_NAME, REF_MWH, TOL = "e4cs5_mirror_dg", 60578.6, 0.03
PEAK_HOURS = (11, 12, 13, 14)
NIGHT_HOURS = (21, 22, 23, 0, 1, 2, 3, 4, 5)


def hour_table(path: str) -> pd.DataFrame:
    """forecast.csv → 묶음 × ts의 시 합계 (kWh). ts 문자열의 시(KST)를 그대로 읽는다."""
    f = pd.read_csv(path, dtype={"ts": str})
    if list(f.columns) != ["group", "ts", "forecast_kwh"]:
        sys.exit(f"[입력 오류] 열이 다름: {list(f.columns)}")
    hour = f.ts.str.slice(11, 13).astype(int)
    if not f.ts.str.endswith("+09:00").all():
        sys.exit("[입력 오류] ts가 +09:00(KST)이 아닌 행이 있음")
    return f.assign(hour=hour).groupby(["group", "hour"]).forecast_kwh.sum().unstack("group")


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    arg = sys.argv[1]
    d = arg if os.path.isdir(arg) else os.path.join(SUB, arg)
    files = {k: os.path.join(d, f"{k}.csv") for k in ("forecast", "composition")}
    if not all(os.path.exists(p) for p in files.values()):
        print(f"[입력 오류] 제출 파일 없음: {d}")
        return 2
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    res = []
    r1 = subprocess.run([sys.executable, os.path.join(ROOT, "src", "check_submission.py"), d], cwd=ROOT, env=env, capture_output=True)
    res.append(("1) check_submission 종료 코드 0", r1.returncode == 0, f"종료 코드 {r1.returncode}"))
    r2 = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "official_validator.py"), "--composition", files["composition"],
                         "--forecast", files["forecast"], "--data", os.path.join(ROOT, "data", "raw")], cwd=ROOT, env=env, capture_output=True)
    res.append(("2) official_validator 종료 코드 0", r2.returncode == 0, f"종료 코드 {r2.returncode}"))

    ref_mwh = hour_table(os.path.join(SUB, REF_NAME, "forecast.csv")).sum().sum() / 1000
    if round(ref_mwh, 1) != REF_MWH:
        print(f"[입력 오류] {REF_NAME} 합계 {ref_mwh:,.1f} MWh ≠ 규칙 값 {REF_MWH:,.1f} MWh")
        return 2
    h = hour_table(files["forecast"])
    tot = h.sum().sum() / 1000
    diff = tot / REF_MWH - 1
    res.append((f"3) 연간 합계 ±{TOL:.0%} 이내", abs(diff) <= TOL, f"{tot:,.1f} MWh, {REF_NAME} 대비 {diff * 100:+.3f}%"))
    peak = h.idxmax().to_dict()
    res.append((f"4) 묶음별 최댓값 시각 ts {PEAK_HOURS[0]}~{PEAK_HOURS[-1]}시", all(v in PEAK_HOURS for v in peak.values()), f"{peak}"))
    night = float(h.reindex(NIGHT_HOURS).fillna(0).sum().sum())
    res.append(("5) ts 21~5시 예측 합계 0", night == 0.0, f"{night:.6f} kWh"))

    print(f"[FX-SUB] {d}")
    print("  묶음별 연간 합계 (MWh): " + ", ".join(f"{g} {v / 1000:,.1f}" for g, v in h.sum().items()))
    for name, ok, detail in res:
        print(f"  {'통과' if ok else '실패'} | {name} | {detail}")
    ok = all(x[1] for x in res)
    print("결과: " + ("모두 통과" if ok else "실패 있음 → 제출하지 않고 원인을 찾는다"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
