"""[FX-SUB]·[GFS-SUB]·[G2-SUB]·[H-SUB]·[G3-SUB] 제출 조건 검사 (읽기 전용, 파일을 쓰지 않는다). 규칙: CLAUDE.md [FX-SUB] (2026-11-02 19:53 고정), [GFS-SUB] (2026-11-03 13:55 고정), [G2-SUB] (2026-11-03 19:34 고정), [H-SUB] (2026-11-04 05:32 고정), [G3-SUB] (2026-11-04 20:47 고정), [G4-SUB] (2026-11-05 01:13 고정), [P2-SUB] (2026-11-05 04:06 고정).

    python src/check_fx_sub.py e4csfx5_mirror_dg                  # outputs/submissions/<이름>, F1 조건
    python src/check_fx_sub.py e4csfxg5_mirror_dg --preset G1     # G1 조건
    python src/check_fx_sub.py e4csfxgr5_mirror_dg --preset G2    # G2 조건
    python src/check_fx_sub.py e4csfxgrh5_mirror_dg --preset H    # H 조건
    python src/check_fx_sub.py e4csfxgv5_mirror_dg --preset G3    # G3 조건
    python src/check_fx_sub.py e4csfxgs5_mirror_dg --preset G4    # G4 조건
    python src/check_fx_sub.py e4csfxgrb5_mirror_dg --preset P2   # P2 조건
    python src/check_fx_sub.py <폴더 경로> [--preset G1]           # 시험용

조건 (모두 만족해야 제출한다. 하나라도 어긋나면 제출하지 않고 원인을 찾는다):
  1) check_submission 종료 코드 0
  2) official_validator 종료 코드 0
  3) 연간 예측 합계가 비교 대상 대비 ±3% 이내 (F1: e4cs5_mirror_dg 60,578.6 MWh, G1: e4csfx5_mirror_dg 60,540.4 MWh, G2: e4csfxg5_mirror_dg 60,245.9 MWh, H·G3·G4: e4csfxgr5_mirror_dg 60,133.6 MWh)
  4) 묶음별 시간대(ts의 시) 합계의 최댓값 시각이 ts 11~14시
  5) ts 21~5시 예측 합계 0
  6) (G1·G2·H·G3·G4) 차이 크기 점검 통과: src/diag_fx_gap.py --preset <G1|G2|H|G3|G4> 종료 코드 0 (평가 구간 ÷ fold3 = 0.5~2배)
  7) (G2·H·G3·G4) REPRODUCE 커밋: HEAD의 docs/REPRODUCE.md에 이 forecast.csv의 SHA256과 새 열 이름(G2 권역 열, H lowdemand_kt, G3 gfs_tcdc_yeongnam, G4 gefs_tcdc_spr)이 있다. G3·G4는 새 manifest.csv SHA256도 있어야 한다 (git show로 읽음, 작업 트리 파일은 보지 않음)
종료 코드: 0 = 모두 통과, 1 = 하나라도 실패, 2 = 입력 오류.
"""
from __future__ import annotations
import argparse, hashlib, os, subprocess, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUB = os.path.join(ROOT, "outputs", "submissions")
PRESETS = {"F1": ("[FX-SUB]", "e4cs5_mirror_dg", 60578.6, False), "G1": ("[GFS-SUB]", "e4csfx5_mirror_dg", 60540.4, True),
           "G2": ("[G2-SUB]", "e4csfxg5_mirror_dg", 60245.9, True), "H": ("[H-SUB]", "e4csfxgr5_mirror_dg", 60133.6, True),
           "G3": ("[G3-SUB]", "e4csfxgr5_mirror_dg", 60133.6, True), "G4": ("[G4-SUB]", "e4csfxgr5_mirror_dg", 60133.6, True),
           "P2": ("[P2-SUB]", "e4csfxgr5_mirror_dg", 60133.6, True)}
REPRO_KEY = {"G2": ("gfs_kt_yeongnam", "권역 열 이름"), "H": ("lowdemand_kt", "저수요일 열 이름"), "G3": ("gfs_tcdc_yeongnam", "권역 전운량 열 이름"), "G4": ("gefs_tcdc_spr", "퍼짐 열 이름"),
             "P2": ("make_p2_submission", "P2 절차")}     # 7번: HEAD의 REPRODUCE에 있어야 하는 문자열
REPRO_MANIFEST = {"G3": os.path.join(ROOT, "data", "external", "gfs_vars", "manifest.csv"), "G4": os.path.join(ROOT, "data", "external", "gefs_spr", "manifest.csv")}     # 7번: 이 파일의 SHA256도 HEAD의 REPRODUCE에 있어야 한다
TOL = 0.03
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
    ap = argparse.ArgumentParser(description="[FX-SUB]·[GFS-SUB] 제출 조건 검사 (읽기 전용)")
    ap.add_argument("target", help="제출 폴더 이름 또는 경로")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="F1")
    a = ap.parse_args()
    label, ref_name, ref_val, with_gap = PRESETS[a.preset]
    arg = a.target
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

    ref_mwh = hour_table(os.path.join(SUB, ref_name, "forecast.csv")).sum().sum() / 1000
    if round(ref_mwh, 1) != ref_val:
        print(f"[입력 오류] {ref_name} 합계 {ref_mwh:,.1f} MWh ≠ 규칙 값 {ref_val:,.1f} MWh")
        return 2
    h = hour_table(files["forecast"])
    tot = h.sum().sum() / 1000
    diff = tot / ref_val - 1
    res.append((f"3) 연간 합계 ±{TOL:.0%} 이내", abs(diff) <= TOL, f"{tot:,.1f} MWh, {ref_name} 대비 {diff * 100:+.3f}%"))
    peak = h.idxmax().to_dict()
    res.append((f"4) 묶음별 최댓값 시각 ts {PEAK_HOURS[0]}~{PEAK_HOURS[-1]}시", all(v in PEAK_HOURS for v in peak.values()), f"{peak}"))
    night = float(h.reindex(NIGHT_HOURS).fillna(0).sum().sum())
    res.append(("5) ts 21~5시 예측 합계 0", night == 0.0, f"{night:.6f} kWh"))
    if with_gap:
        r6 = subprocess.run([sys.executable, os.path.join(ROOT, "src", "diag_fx_gap.py"), "--preset", a.preset, "--cand-sub", d], cwd=ROOT, env=env,
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
        line = [x for x in r6.stdout.splitlines() if x.startswith("판정:")]
        res.append(("6) 차이 크기 점검 0.5~2배", r6.returncode == 0 and bool(line), line[-1] if line else f"종료 코드 {r6.returncode}"))
    if a.preset in REPRO_KEY:
        key, what = REPRO_KEY[a.preset]
        with open(files["forecast"], "rb") as fh:
            sha = hashlib.sha256(fh.read()).hexdigest().upper()
        r7 = subprocess.run(["git", "-C", ROOT, "show", "HEAD:docs/REPRODUCE.md"], capture_output=True)
        doc = r7.stdout.decode("utf-8", errors="replace") if r7.returncode == 0 else ""
        extra_ok, extra_txt = True, ""
        if a.preset in REPRO_MANIFEST:
            mp = REPRO_MANIFEST[a.preset]
            msha = hashlib.sha256(open(mp, "rb").read()).hexdigest().upper() if os.path.exists(mp) else None
            extra_ok = msha is not None and msha in doc
            extra_txt = f", 새 manifest 해시 {'있음' if extra_ok else '없음'}"
        res.append((f"7) REPRODUCE 커밋 (HEAD에 forecast 해시·{what})", sha in doc and key in doc and extra_ok,
                    f"forecast {sha[:16]}, 해시 {'있음' if sha in doc else '없음'}, {what} {'있음' if key in doc else '없음'}{extra_txt}"))

    print(f"{label} {d}")
    print("  묶음별 연간 합계 (MWh): " + ", ".join(f"{g} {v / 1000:,.1f}" for g, v in h.sum().items()))
    for name, ok, detail in res:
        print(f"  {'통과' if ok else '실패'} | {name} | {detail}")
    ok = all(x[1] for x in res)
    print("결과: " + ("모두 통과" if ok else "실패 있음 → 제출하지 않고 원인을 찾는다"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
