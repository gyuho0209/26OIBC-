"""[FX-SUB]·[GFS-SUB]·[G2-SUB]·[H-SUB]·[G3-SUB] 제출 조건 검사 (읽기 전용, 파일을 쓰지 않는다). 규칙: CLAUDE.md [FX-SUB] (2026-11-02 19:53 고정), [GFS-SUB] (2026-11-03 13:55 고정), [G2-SUB] (2026-11-03 19:34 고정), [H-SUB] (2026-11-04 05:32 고정), [G3-SUB] (2026-11-04 20:47 고정), [G4-SUB] (2026-11-05 01:13 고정), [P2-SUB] (2026-11-05 04:06 고정), [P1-SUB] (2026-11-05 09:10 고정).

    python src/check_fx_sub.py e4csfx5_mirror_dg                  # outputs/submissions/<이름>, F1 조건
    python src/check_fx_sub.py e4csfxg5_mirror_dg --preset G1     # G1 조건
    python src/check_fx_sub.py e4csfxgr5_mirror_dg --preset G2    # G2 조건
    python src/check_fx_sub.py e4csfxgrh5_mirror_dg --preset H    # H 조건
    python src/check_fx_sub.py e4csfxgv5_mirror_dg --preset G3    # G3 조건
    python src/check_fx_sub.py e4csfxgs5_mirror_dg --preset G4    # G4 조건
    python src/check_fx_sub.py e4csfxgm5_mirror_dg --preset G5    # G5 조건 ([G5-SUB], 생성 기준 포함)
    python src/check_fx_sub.py e4csfxgrb5_mirror_dg --preset P2   # P2 조건
    python src/check_fx_sub.py e4csfxgra5_mirror_dg --preset P1   # P1 조건
    python src/check_fx_sub.py e4csfxgrc5_mirror_dg --preset P3   # P3 조건 ([P3-SUB], 생성 기준·입력 해시 포함)
    python src/check_fx_sub.py <폴더 경로> [--preset G1]           # 시험용

조건 (모두 만족해야 제출한다. 하나라도 어긋나면 제출하지 않고 원인을 찾는다):
  1) check_submission 종료 코드 0
  2) official_validator 종료 코드 0
  3) 연간 예측 합계가 비교 대상 대비 ±3% 이내 (F1: e4cs5_mirror_dg 60,578.6 MWh, G1: e4csfx5_mirror_dg 60,540.4 MWh, G2: e4csfxg5_mirror_dg 60,245.9 MWh, H·G3·G4·G5: e4csfxgr5_mirror_dg 60,133.6 MWh)
  4) 묶음별 시간대(ts의 시) 합계의 최댓값 시각이 ts 11~14시
  5) ts 21~5시 예측 합계 0
  6) (G1·G2·H·G3·G4·G5·P2·P1·P3) 차이 크기 점검 통과: src/diag_fx_gap.py --preset <이름> 종료 코드 0 (평가 구간 ÷ fold3 = 0.5~2배)
  7) (G2·H·G3·G4·G5) REPRODUCE 커밋: HEAD의 docs/REPRODUCE.md에 이 forecast.csv의 SHA256과 새 열 이름(G2 권역 열, H lowdemand_kt, G3 gfs_tcdc_yeongnam, G4 gefs_tcdc_spr, G5 gefs_kt)이 있다. G3·G4·G5는 새 manifest.csv SHA256도 있어야 한다 (git show로 읽음, 작업 트리 파일은 보지 않음)
     (P1) 위 문자열을 문서 본문("## 부록: 제출하지 않은 실험" 앞)에서만 찾는다. forecast 해시, make_p1_submission, G3·G4·H 열 이름, 새 manifest 해시 2개, 입력 4개 해시가 모두 있어야 한다
     (P3) 문서 본문에서 찾는다. forecast 해시, make_p3_submission, CatBoost 설정 문구, 패키지 11개의 버전·휠 해시, 입력 G2 해시, DG 전 파일 해시가 모두 있어야 한다
  8) (G5·P1·P3) experiment_log의 판정이 [G5-SUB]·[P1-SUB]·[P3-SUB] 생성 기준(리더보드 후보 + A ≤ −1.2M)을 넘음
  9) (P1) 입력 e4csfxgr5_mirror/forecast.csv 해시가 기록과 같고, 입력 4개의 구성과 (group, ts) 행이 같음
     (P3) 입력 e4csfxgr5_mirror/forecast.csv 해시가 기록과 같고, G2·결합·DG 뒤 파일의 구성과 (group, ts) 행이 같음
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
           "G5": ("[G5-SUB]", "e4csfxgr5_mirror_dg", 60133.6, True),
           "P2": ("[P2-SUB]", "e4csfxgr5_mirror_dg", 60133.6, True), "P1": ("[P1-SUB]", "e4csfxgr5_mirror_dg", 60133.6, True),
           "P3": ("[P3-SUB]", "e4csfxgr5_mirror_dg", 60133.6, True)}
REPRO_KEY = {"G2": ("gfs_kt_yeongnam", "권역 열 이름"), "H": ("lowdemand_kt", "저수요일 열 이름"), "G3": ("gfs_tcdc_yeongnam", "권역 전운량 열 이름"), "G4": ("gefs_tcdc_spr", "퍼짐 열 이름"),
             "G5": ("gefs_kt", "평균 일사 비율 열 이름"), "P2": ("make_p2_submission", "P2 절차"), "P1": ("make_p1_submission", "P1 절차"), "P3": ("make_p3_submission", "P3 절차")}     # 7번: HEAD의 REPRODUCE에 있어야 하는 문자열
P3_SRC = "e4csfxgr5_mirror"                                       # 7·9번 (P3): G2 입력
P3_SRC_SHA256 = "6D58DBACF8D0F6D907FE8A18158678E783D20377539BF79368259B999CFACC0D"     # 9번 (P3)
P3_MADE = "e4csfxgrc5_mirror"                                     # 7·9번 (P3): DG 전 파일
P3_WHEELS = os.path.join(ROOT, "outputs", "p3_licenses.json")     # 7번 (P3): 설치 때 기록한 패키지 11개의 휠 해시
REPRO_MANIFEST = {"G3": os.path.join(ROOT, "data", "external", "gfs_vars", "manifest.csv"), "G4": os.path.join(ROOT, "data", "external", "gefs_spr", "manifest.csv"),
                  "G5": os.path.join(ROOT, "data", "external", "gefs_avg", "manifest.csv")}     # 7번: 이 파일의 SHA256도 HEAD의 REPRODUCE에 있어야 한다
P1_APPENDIX = "## 부록: 제출하지 않은 실험"                    # 7번 (P1): 이 제목 앞의 본문에서만 찾는다
P1_BODY_KEYS = ("gfs_tcdc_yeongnam", "gefs_tcdc_spr", "lowdemand_kt")     # 7번 (P1): G3·G4·H 정의가 본문에 있는지
P1_INPUTS = ("e4csfxgr5_mirror", "e4csfxgv5_mirror", "e4csfxgs5_mirror", "e4csfxgrh5_mirror")     # 7·9번 (P1)
P1_SRC_SHA256 = "6D58DBACF8D0F6D907FE8A18158678E783D20377539BF79368259B999CFACC0D"     # 9번 (P1)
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


def p3_doc_missing(doc: str, need: dict) -> list[str]:
    """[P3-SUB] 7번: 문서 본문(부록 앞)에 없는 항목 이름. need = {항목 이름: 문서에 있어야 하는 문자열}. 값이 None이면(파일 없음 등) 없는 것으로 본다."""
    body = doc.split(P1_APPENDIX)[0]
    return [k for k, v in need.items() if v is None or v not in body]


def p3_doc_needs(file_sha) -> dict:
    """[P3-SUB]가 REPRODUCE 본문에 요구하는 문자열: CatBoost와 의존 패키지 11개의 버전·휠 해시, 설정 문구, 입력 해시, DG 전 파일 해시."""
    import json
    from cv3_p3 import rule_text                                  # 이 preset에서만 필요한 무거운 import
    with open(P3_WHEELS, encoding="utf-8") as fh:
        w = json.load(fh)
    need = {f"휠 {k}": v["sha256"] for k, v in w.items()}
    need.update({f"버전 {k}": f"{k}=={v['version']}" for k, v in w.items()})
    need.update({"CatBoost 설정 문구": rule_text(), "입력 G2 해시": P3_SRC_SHA256, f"{P3_MADE} 해시": file_sha(os.path.join(SUB, P3_MADE, "forecast.csv"))})
    return need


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
        if a.preset == "P3":
            file_sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest().upper() if os.path.exists(p) else None
            miss = p3_doc_missing(doc, p3_doc_needs(file_sha))
            doc = doc.split(P1_APPENDIX)[0]
            extra_ok = not miss
            extra_txt = f", 본문에 없는 항목 {miss if miss else '없음'}"
        elif a.preset == "P1":
            doc = doc.split(P1_APPENDIX)[0]
            file_sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest().upper() if os.path.exists(p) else None
            need = {**{k: k for k in P1_BODY_KEYS},
                    **{f"manifest {x}": file_sha(REPRO_MANIFEST[x]) for x in ("G3", "G4")},
                    **{n: file_sha(os.path.join(SUB, n, "forecast.csv")) for n in P1_INPUTS}}
            miss = [k for k, v in need.items() if v is None or v not in doc]
            extra_ok = not miss
            extra_txt = f", 본문에 없는 항목 {miss if miss else '없음'}"
        elif a.preset in REPRO_MANIFEST:
            mp = REPRO_MANIFEST[a.preset]
            msha = hashlib.sha256(open(mp, "rb").read()).hexdigest().upper() if os.path.exists(mp) else None
            extra_ok = msha is not None and msha in doc
            extra_txt = f", 새 manifest 해시 {'있음' if extra_ok else '없음'}"
        res.append((f"7) REPRODUCE 커밋 (HEAD에 forecast 해시·{what})", sha in doc and key in doc and extra_ok,
                    f"forecast {sha[:16]}, 해시 {'있음' if sha in doc else '없음'}, {what} {'있음' if key in doc else '없음'}{extra_txt}"))
    if a.preset == "G5":
        from cv3_g5 import gate_from_log as g5_gate             # 이 preset에서만 필요한 무거운 import
        gate_ok, gate_txt = g5_gate(pd.read_csv(os.path.join(ROOT, "outputs", "experiment_log.csv")))
        res.append(("8) [G5-SUB] 생성 기준 (리더보드 후보 + A ≤ −1.2M)", gate_ok, gate_txt))
    if a.preset == "P3":
        from cv3_p3 import gate_from_log as p3_gate             # 이 preset에서만 필요한 무거운 import
        gate_ok, gate_txt = p3_gate(pd.read_csv(os.path.join(ROOT, "outputs", "experiment_log.csv")))
        res.append(("8) [P3-SUB] 생성 기준 (리더보드 후보 + A ≤ −1.2M)", gate_ok, gate_txt))
        paths = {n: os.path.join(SUB, n) for n in (P3_SRC, P3_MADE)}
        have = all(os.path.exists(os.path.join(p, f"{k}.csv")) for p in paths.values() for k in ("forecast", "composition"))
        same, src_ok, dg_same = False, False, False
        if have:
            fr = [pd.read_csv(os.path.join(p, "forecast.csv"), dtype={"ts": str})[["group", "ts"]] for p in paths.values()]
            cp = [pd.read_csv(os.path.join(p, "composition.csv")) for p in paths.values()]
            same = fr[0].equals(fr[1]) and cp[0].equals(cp[1])
            with open(os.path.join(paths[P3_SRC], "forecast.csv"), "rb") as fh:
                src_ok = hashlib.sha256(fh.read()).hexdigest().upper() == P3_SRC_SHA256
            dg_same = pd.read_csv(files["composition"]).equals(cp[0]) and pd.read_csv(files["forecast"], dtype={"ts": str})[["group", "ts"]].equals(fr[0])
        res.append(("9) 입력 G2 해시 일치, G2·결합·DG 뒤 구성과 (group, ts) 행 같음", same and src_ok and dg_same,
                    f"입력 파일 {'있음' if have else '없음'}, G2 해시 {'일치' if src_ok else '다름'}, G2·결합 {'같음' if same else '다름'}, DG 뒤 {'같음' if dg_same else '다름'}"))
    if a.preset == "P1":
        from cv3_p1 import gate_from_log, MODELS                # 이 preset에서만 필요한 무거운 import
        gate_ok, gate_txt = gate_from_log(pd.read_csv(os.path.join(ROOT, "outputs", "experiment_log.csv")))
        res.append(("8) [P1-SUB] 생성 기준 (리더보드 후보 + A ≤ −1.2M)", gate_ok, gate_txt))
        paths = {n: os.path.join(SUB, n) for n in P1_INPUTS}
        have = all(os.path.exists(os.path.join(p, f"{k}.csv")) for p in paths.values() for k in ("forecast", "composition"))
        same, src_ok = False, False
        if have and len(MODELS) == len(P1_INPUTS):
            fr = [pd.read_csv(os.path.join(p, "forecast.csv"), dtype={"ts": str})[["group", "ts"]] for p in paths.values()]
            cp = [pd.read_csv(os.path.join(p, "composition.csv")) for p in paths.values()]
            same = all(fr[0].equals(x) for x in fr) and all(cp[0].equals(x) for x in cp)
            with open(os.path.join(paths[P1_INPUTS[0]], "forecast.csv"), "rb") as fh:
                src_ok = hashlib.sha256(fh.read()).hexdigest().upper() == P1_SRC_SHA256
        res.append(("9) 입력 4개 구성·행 같음, G2 입력 해시 일치", same and src_ok, f"입력 파일 {'있음' if have else '없음'}, 구성·행 {'같음' if same else '다름'}, G2 해시 {'일치' if src_ok else '다름'}"))

    print(f"{label} {d}")
    print("  묶음별 연간 합계 (MWh): " + ", ".join(f"{g} {v / 1000:,.1f}" for g, v in h.sum().items()))
    for name, ok, detail in res:
        print(f"  {'통과' if ok else '실패'} | {name} | {detail}")
    ok = all(x[1] for x in res)
    print("결과: " + ("모두 통과" if ok else "실패 있음 → 제출하지 않고 원인을 찾는다"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
