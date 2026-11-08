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
    python src/check_fx_sub.py e4csfxgrdc5_mirror_dg --preset P8  # P8 조건 ([P8-SUB], 기준 e4csfxgrc5_mirror_dg 60,094.2 MWh, 차이 크기는 P8+DG vs P3+DG,
                                                                  #   REPRODUCE 본문에 교사 정의·실측 열·정리 규칙·블록·OOF 절차·파일 해시, 생성 조건, 학생 메타)
    python src/check_fx_sub.py e4csfxgrdcm5_mirror_dg --preset P13 # P13 조건 ([P13-SUB], 기준 e4csfxgrdc5_mirror_dg 60,072.5 MWh, 차이 크기는 P13+DG vs P8+DG,
                                                                  #   REPRODUCE 본문에 라운드·반복 수·절단 시점·교사 OOF·구성·DG 전 파일 해시, 생성 조건, 시드 메타 10개)
    python src/check_fx_sub.py e4csfxgrdcmt5_mirror_dg --preset P15 # P15 조건 ([P15-SUB], 기준 e4csfxgrdcm5_mirror_dg 60,042.9 MWh, 차이 크기는 P15+DG vs P13+DG,
                                                                  #   REPRODUCE 본문에 site_ratio 정의·블록 규칙·원천 등록·교사 OOF·구성·DG 전 파일 해시, 생성 조건, 시드 메타 10개(164열 해시))
    python src/check_fx_sub.py e4csfxgrdcmm5_mirror_dg --preset P14 # P14 조건 ([P14-SUB], 기준 e4csfxgrdcm5_mirror_dg 60,042.9 MWh, 차이 크기는 P14+DG vs P13+DG,
                                                                  #   REPRODUCE 본문에 학습률·라운드·반복 수·교사 OOF·구성·DG 전 파일 해시, 생성 조건, 시드 메타 10개(모델 설정 확인))
    python src/check_fx_sub.py e4csfxgrdcmh5_mirror_dg --preset P16 # P16 조건 ([P16-SUB], 기준 e4csfxgrdcm5_mirror_dg 60,042.9 MWh, 차이 크기는 P16+DG vs P13+DG,
                                                                  #   REPRODUCE 본문에 α·섞은 정답·CatBoostm 재사용 해시·교사 OOF·구성·DG 전 파일 해시, 생성 조건, 학생h 시드 메타 5개·CatBoostm 재사용)
    python src/check_fx_sub.py e4csfxgrdcmr5_mirror_dg --preset P17 # P17 조건 ([P17-SUB], 기준 e4csfxgrdcm5_mirror_dg 60,042.9 MWh, 차이 크기는 P17+DG vs P13+DG,
                                                                  #   REPRODUCE 본문에 연도 계수·D_end·교사 OOF·구성·DG 전 파일 해시, 생성 조건, 시드 메타 10개(가중치·모델 설정 확인))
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
  (P8) 3)의 기준은 e4csfxgrc5_mirror_dg(60,094.2 MWh), 6)은 P8+DG vs P3+DG. 7) 본문에 forecast 해시, make_p8_submission, 실측 13열 문구, 블록 4개·교사 시드 7·
       B 실측 정리 구간·OOF 절차("블록 밖")·teacher_obs, 입력 G2·CatBoost 해시, DG 전 파일·교사 OOF 파일 해시. 8) [P8-SUB]·[SUB-1106] 생성 조건(cv3_p8.gate_from_log).
       9) 입력 G2(6D58…)·CatBoost(e4csfxgrc5_mirror, 1C29…) 해시, 입력·결합·DG 뒤 구성과 (group, ts) 행. 10) 학생 시드 5개 메타: 피처 해시 = G2, 가용성 통과, 같은 교사 OOF(시드 7)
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
           "P3": ("[P3-SUB]", "e4csfxgr5_mirror_dg", 60133.6, True), "P8": ("[P8-SUB]", "e4csfxgrc5_mirror_dg", 60094.2, True),
           "P13": ("[P13-SUB]", "e4csfxgrdc5_mirror_dg", 60072.5, True), "P14": ("[P14-SUB]", "e4csfxgrdcm5_mirror_dg", 60042.9, True),
           "P15": ("[P15-SUB]", "e4csfxgrdcm5_mirror_dg", 60042.9, True), "P16": ("[P16-SUB]", "e4csfxgrdcm5_mirror_dg", 60042.9, True),
           "P17": ("[P17-SUB]", "e4csfxgrdcm5_mirror_dg", 60042.9, True)}
REPRO_KEY = {"G2": ("gfs_kt_yeongnam", "권역 열 이름"), "H": ("lowdemand_kt", "저수요일 열 이름"), "G3": ("gfs_tcdc_yeongnam", "권역 전운량 열 이름"), "G4": ("gefs_tcdc_spr", "퍼짐 열 이름"),
             "G5": ("gefs_kt", "평균 일사 비율 열 이름"), "P2": ("make_p2_submission", "P2 절차"), "P1": ("make_p1_submission", "P1 절차"), "P3": ("make_p3_submission", "P3 절차"),
             "P8": ("make_p8_submission", "P8 절차"), "P13": ("make_p13_submission", "P13 절차"), "P14": ("make_p14_submission", "P14 절차"),
             "P15": ("make_p15_submission", "P15 절차"), "P16": ("make_p16_submission", "P16 절차"),
             "P17": ("make_p17_submission", "P17 절차")}     # 7번: HEAD의 REPRODUCE에 있어야 하는 문자열
P17_MADE = "e4csfxgrdcmr5_mirror"                                 # 7·9·10번 (P17): DG 전 파일
P17_DOC_KEYS = {"연도 계수": "0.8^n", "연도 길이": "365.25일", "D_end": "2025-05-31", "가중치 확인": "가중치 확인"}     # 7번 (P17)
P16_MADE = "e4csfxgrdcmh5_mirror"                                 # 7·9·10번 (P16): DG 전 파일
P16_DOC_KEYS = {"α": "α = 0.5", "섞은 정답": "float32(0.5 × ŷ_T + 0.5 × y)", "CatBoostm 재사용": "test_pred_cbm_e4csfxgrdcm5_mirror",
                "10회차 발전소별 예측 해시": "E430298622BFB5FA1E7DFEB29B517DE9A4DB9113D73EF807E3F51289D6CBE709"}     # 7번 (P16). CatBoostm 시드 파일 해시 5개는 아래에서 더한다
P14_MADE = "e4csfxgrdcmm5_mirror"                                 # 7·9번 (P14): DG 전 파일
P15_MADE = "e4csfxgrdcmt5_mirror"                                 # 7·9번 (P15): DG 전 파일
P15_DOC_KEYS = {"새 열 이름": "site_ratio", "블록 규칙": "블록 밖", "원천 등록": "train_stat", "164열 해시": "b657efa22d56c0cea1478bda4c589c818b4987390803078da1cce6d424e4a54f"}     # 7번 (P15)
P14_DOC_KEYS = {"학생 학습률·라운드": "학습률 0.03·3600라운드", "CatBoost 학습률·반복 수": "학습률 0.03·4800회", "모델 설정 확인": "모델 설정 확인"}     # 7번 (P14)
P13_MADE = "e4csfxgrdcm5_mirror"                                  # 7·9번 (P13): DG 전 파일
P13_TEACHER = os.path.join(ROOT, "data", "processed", "p8_teacher_oof_final_e4csfxgrdc5_mirror.parquet")
P13_TEACHER_SHA256 = "90AA9C07C8B01807972BC56A47E46EC3389771CB0BBFBDE8A93A2E23EF34F283"
P13_TEACHER_Y_SHA = "990b5f00c5a7fb44e09bd48ed982700a8b70b5d1d81fff6c6966d3b2bc3b67f4"
P13_COMP_SHA256 = "CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE"
P13_DOC_KEYS = {"학생 라운드": "1800라운드", "CatBoost 반복 수": "2400회", "절단 시점 대조": "절단 시점"}     # 7번 (P13)
P8_CB, P8_MADE = "e4csfxgrc5_mirror", "e4csfxgrdc5_mirror"        # 7·9번 (P8): CatBoost 몫을 만든 P3 파일, DG 전 파일
P8_CB_SHA256 = "1C29DD94E19D5A382E26B4241854152EFA9F92B72A7E91586875D27CA0BEB554"     # 9번 (P8)
P8_SEEDS = (7, 42, 123, 2024, 31337)
P8_DOC_KEYS = {"블록 수": "블록 4개", "교사 시드": "교사 시드 7", "B 실측 정리 구간": "2021-11-01 01:00", "OOF 절차": "블록 밖", "교사 예외 플래그": "teacher_obs"}     # 7번 (P8)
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
        if a.preset == "P8":
            file_sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest().upper() if os.path.exists(p) else None
            from cv3_p8 import OBS_TEXT                               # 이 preset에서만 필요한 무거운 import
            need = {**P8_DOC_KEYS, "실측 열 13개": OBS_TEXT, "입력 G2 해시": P3_SRC_SHA256, "CatBoost 입력 해시": P8_CB_SHA256,
                    f"{P8_MADE} 해시": file_sha(os.path.join(SUB, P8_MADE, "forecast.csv")),
                    "교사 OOF 파일 해시": file_sha(os.path.join(ROOT, "data", "processed", f"p8_teacher_oof_final_{P8_MADE}.parquet"))}
            miss = p3_doc_missing(doc, need)
            doc = doc.split(P1_APPENDIX)[0]
            extra_ok = not miss
            extra_txt = f", 본문에 없는 항목 {miss if miss else '없음'}"
        elif a.preset == "P13":
            file_sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest().upper() if os.path.exists(p) else None
            need = {**P13_DOC_KEYS, "교사 OOF 파일 해시": P13_TEACHER_SHA256, "구성 해시": P13_COMP_SHA256,
                    f"{P13_MADE} 해시": file_sha(os.path.join(SUB, P13_MADE, "forecast.csv"))}
            miss = p3_doc_missing(doc, need)
            doc = doc.split(P1_APPENDIX)[0]
            extra_ok = not miss
            extra_txt = f", 본문에 없는 항목 {miss if miss else '없음'}"
        elif a.preset == "P15":
            file_sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest().upper() if os.path.exists(p) else None
            need = {**P15_DOC_KEYS, "교사 OOF 파일 해시": P13_TEACHER_SHA256, "구성 해시": P13_COMP_SHA256,
                    f"{P15_MADE} 해시": file_sha(os.path.join(SUB, P15_MADE, "forecast.csv"))}
            miss = p3_doc_missing(doc, need)
            doc = doc.split(P1_APPENDIX)[0]
            extra_ok = not miss
            extra_txt = f", 본문에 없는 항목 {miss if miss else '없음'}"
        elif a.preset == "P17":
            file_sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest().upper() if os.path.exists(p) else None
            need = {**P17_DOC_KEYS, "교사 OOF 파일 해시": P13_TEACHER_SHA256, "구성 해시": P13_COMP_SHA256,
                    f"{P17_MADE} 해시": file_sha(os.path.join(SUB, P17_MADE, "forecast.csv"))}
            miss = p3_doc_missing(doc, need)
            doc = doc.split(P1_APPENDIX)[0]
            extra_ok = not miss
            extra_txt = f", 본문에 없는 항목 {miss if miss else '없음'}"
        elif a.preset == "P16":
            file_sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest().upper() if os.path.exists(p) else None
            from cv3_p16 import CBM10_SHA256                          # 이 preset에서만 필요한 import
            need = {**P16_DOC_KEYS, **{f"CatBoostm 시드 {sd} 해시": v for sd, v in CBM10_SHA256.items()}, "교사 OOF 파일 해시": P13_TEACHER_SHA256,
                    "구성 해시": P13_COMP_SHA256, f"{P16_MADE} 해시": file_sha(os.path.join(SUB, P16_MADE, "forecast.csv"))}
            miss = p3_doc_missing(doc, need)
            doc = doc.split(P1_APPENDIX)[0]
            extra_ok = not miss
            extra_txt = f", 본문에 없는 항목 {miss if miss else '없음'}"
        elif a.preset == "P14":
            file_sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest().upper() if os.path.exists(p) else None
            need = {**P14_DOC_KEYS, "교사 OOF 파일 해시": P13_TEACHER_SHA256, "구성 해시": P13_COMP_SHA256,
                    f"{P14_MADE} 해시": file_sha(os.path.join(SUB, P14_MADE, "forecast.csv"))}
            miss = p3_doc_missing(doc, need)
            doc = doc.split(P1_APPENDIX)[0]
            extra_ok = not miss
            extra_txt = f", 본문에 없는 항목 {miss if miss else '없음'}"
        elif a.preset == "P3":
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
    if a.preset == "P8":
        import json
        from cv3_p8 import gate_from_log as p8_gate             # 이 preset에서만 필요한 무거운 import
        from cv3_p3 import FEATS_SHA
        gate_ok, gate_txt = p8_gate(pd.read_csv(os.path.join(ROOT, "outputs", "experiment_log.csv")))
        res.append(("8) [P8-SUB]·[SUB-1106] 생성 조건 (가드 위반 없음 + A ≤ 남은 횟수별 기준)", gate_ok, gate_txt))
        paths = {n: os.path.join(SUB, n) for n in (P3_SRC, P8_CB, P8_MADE)}
        have = all(os.path.exists(os.path.join(p, f"{k}.csv")) for p in paths.values() for k in ("forecast", "composition"))
        same, hash_ok, dg_same = False, False, False
        if have:
            fr = [pd.read_csv(os.path.join(p, "forecast.csv"), dtype={"ts": str})[["group", "ts"]] for p in paths.values()]
            cp = [pd.read_csv(os.path.join(p, "composition.csv")) for p in paths.values()]
            same = all(fr[0].equals(x) for x in fr) and all(cp[0].equals(x) for x in cp)
            sh = {n: hashlib.sha256(open(os.path.join(p, "forecast.csv"), "rb").read()).hexdigest().upper() for n, p in paths.items()}
            hash_ok = sh[P3_SRC] == P3_SRC_SHA256 and sh[P8_CB] == P8_CB_SHA256
            dg_same = pd.read_csv(files["composition"]).equals(cp[0]) and pd.read_csv(files["forecast"], dtype={"ts": str})[["group", "ts"]].equals(fr[0])
        res.append(("9) 입력 G2·CatBoost(P3) 해시 일치, 입력·결합·DG 뒤 구성과 (group, ts) 행 같음", have and same and hash_ok and dg_same,
                    f"입력 파일 {'있음' if have else '없음'}, 해시 {'일치' if hash_ok else '다름'}, 입력·결합 {'같음' if same else '다름'}, DG 뒤 {'같음' if dg_same else '다름'}"))
        metas = []
        for sd in P8_SEEDS:
            mp = os.path.join(ROOT, "data", "processed", f"test_pred_ds_{P8_MADE}_seed{sd}.json")
            metas.append(json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else None)
        tp = os.path.join(ROOT, "data", "processed", f"p8_teacher_oof_final_{P8_MADE}.json")
        tm = json.load(open(tp, encoding="utf-8")) if os.path.exists(tp) else {}
        m_ok = (all(m is not None and m.get("feats_sha") == FEATS_SHA and m.get("availability_ok") is True and m.get("teacher_y_sha") == tm.get("y_teacher_sha")
                    and m.get("teacher_seed") == 7 for m in metas) and tm.get("seed") == 7)
        res.append(("10) 학생 시드 5개: 피처 해시 = G2(실측 열 없음), 가용성 검사 통과, 같은 교사 OOF(시드 7)", m_ok,
                    f"시드 메타 {sum(m is not None for m in metas)}/5, 교사 메타 {'있음' if tm else '없음'}"))
    if a.preset == "P13":
        import json
        from cv3_p13 import gate_from_log as p13_gate, LGB_ROUNDS, CB_ITERS     # 이 preset에서만 필요한 무거운 import
        from cv3_p3 import FEATS_SHA
        gate_ok, gate_txt = p13_gate(pd.read_csv(os.path.join(ROOT, "outputs", "experiment_log.csv")))
        res.append(("8) [P13-SUB]·[SUB-1106] 생성 조건 (가드 위반 없음 + A ≤ 남은 횟수별 기준)", gate_ok, gate_txt))
        file_sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest().upper() if os.path.exists(p) else None
        tp = P13_TEACHER[:-len(".parquet")] + ".json"
        tm = json.load(open(tp, encoding="utf-8")) if os.path.exists(tp) else {}
        made = os.path.join(SUB, P13_MADE)
        have = all(os.path.exists(os.path.join(made, f"{k}.csv")) for k in ("forecast", "composition"))
        t_ok = file_sha(P13_TEACHER) == P13_TEACHER_SHA256 and tm.get("y_teacher_sha") == P13_TEACHER_Y_SHA and tm.get("seed") == 7
        c_ok = file_sha(files["composition"]) == P13_COMP_SHA256
        dg_same = have and (pd.read_csv(files["composition"]).equals(pd.read_csv(os.path.join(made, "composition.csv")))
                            and pd.read_csv(files["forecast"], dtype={"ts": str})[["group", "ts"]].equals(pd.read_csv(os.path.join(made, "forecast.csv"), dtype={"ts": str})[["group", "ts"]]))
        res.append(("9) 교사 OOF 해시 2개·구성 해시 일치, DG 전·뒤 구성과 (group, ts) 행 같음", t_ok and c_ok and dg_same,
                    f"교사 OOF {'일치' if t_ok else '다름'}, 구성 {'일치' if c_ok else '다름'}, DG 전 파일 {'있음' if have else '없음'}, DG 전·뒤 {'같음' if dg_same else '다름'}"))
        metas = {}
        for kind in ("dsm", "cbm"):
            for sd in P8_SEEDS:
                mp = os.path.join(ROOT, "data", "processed", f"test_pred_{kind}_{P13_MADE}_seed{sd}.json")
                metas[(kind, sd)] = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else None
        ok_st = all(m is not None and m.get("feats_sha") == FEATS_SHA and m.get("availability_ok") is True and m.get("trunc_ok") is True
                    and m.get("n_rounds") == LGB_ROUNDS and m.get("teacher_y_sha") == P13_TEACHER_Y_SHA for (k, _), m in metas.items() if k == "dsm")
        ok_cb = all(m is not None and m.get("feats_sha") == FEATS_SHA and m.get("availability_ok") is True and m.get("trunc_ok") is True
                    and (m.get("params") or {}).get("iterations") == CB_ITERS for (k, _), m in metas.items() if k == "cbm")
        mx = max((m.get("trunc_diff_kwh", float("inf")) for m in metas.values() if m is not None), default=float("inf"))
        res.append(("10) 학생m·CatBoostm 시드 5개씩: 피처 해시 = G2, 가용성 통과, 절단 시점 대조 통과, 라운드·반복 수·교사 OOF", ok_st and ok_cb,
                    f"시드 메타 {sum(m is not None for m in metas.values())}/10, 학생m {'통과' if ok_st else '실패'}, CatBoostm {'통과' if ok_cb else '실패'}, 절단 최대 차이 {mx:.1e} kWh"))
    if a.preset == "P14":
        import json
        from cv3_p14 import gate_from_log as p14_gate, LGB_LR, LGB_ROUNDS as LGB_ROUNDS14, CB_LR, CB_ITERS as CB_ITERS14     # 이 preset에서만 필요한 무거운 import
        from cv3_p3 import FEATS_SHA
        gate_ok, gate_txt = p14_gate(pd.read_csv(os.path.join(ROOT, "outputs", "experiment_log.csv")))
        res.append(("8) [P14-SUB]·[SUB-1106] 생성 조건 (가드 위반 없음 + A ≤ 남은 횟수별 기준)", gate_ok, gate_txt))
        file_sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest().upper() if os.path.exists(p) else None
        tp = P13_TEACHER[:-len(".parquet")] + ".json"
        tm = json.load(open(tp, encoding="utf-8")) if os.path.exists(tp) else {}
        made = os.path.join(SUB, P14_MADE)
        have = all(os.path.exists(os.path.join(made, f"{k}.csv")) for k in ("forecast", "composition"))
        t_ok = file_sha(P13_TEACHER) == P13_TEACHER_SHA256 and tm.get("y_teacher_sha") == P13_TEACHER_Y_SHA and tm.get("seed") == 7
        c_ok = file_sha(files["composition"]) == P13_COMP_SHA256
        dg_same = have and (pd.read_csv(files["composition"]).equals(pd.read_csv(os.path.join(made, "composition.csv")))
                            and pd.read_csv(files["forecast"], dtype={"ts": str})[["group", "ts"]].equals(pd.read_csv(os.path.join(made, "forecast.csv"), dtype={"ts": str})[["group", "ts"]]))
        res.append(("9) 교사 OOF 해시 2개·구성 해시 일치, DG 전·뒤 구성과 (group, ts) 행 같음", t_ok and c_ok and dg_same,
                    f"교사 OOF {'일치' if t_ok else '다름'}, 구성 {'일치' if c_ok else '다름'}, DG 전 파일 {'있음' if have else '없음'}, DG 전·뒤 {'같음' if dg_same else '다름'}"))
        metas = {}
        for kind in ("dsmm", "cbmm"):
            for sd in P8_SEEDS:
                mp = os.path.join(ROOT, "data", "processed", f"test_pred_{kind}_{P14_MADE}_seed{sd}.json")
                metas[(kind, sd)] = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else None
        ok_st = all(m is not None and m.get("feats_sha") == FEATS_SHA and m.get("availability_ok") is True and m.get("settings_ok") is True
                    and m.get("learning_rate") == LGB_LR and m.get("n_rounds") == LGB_ROUNDS14 and m.get("teacher_y_sha") == P13_TEACHER_Y_SHA
                    for (k, _), m in metas.items() if k == "dsmm")
        ok_cb = all(m is not None and m.get("feats_sha") == FEATS_SHA and m.get("availability_ok") is True and m.get("settings_ok") is True
                    and (m.get("params") or {}).get("iterations") == CB_ITERS14 and (m.get("params") or {}).get("learning_rate") == CB_LR
                    for (k, _), m in metas.items() if k == "cbmm")
        res.append(("10) 학생mm·CatBoostmm 시드 5개씩: 피처 해시 = G2, 가용성 통과, 모델 설정 확인 통과, 학습률·라운드·반복 수·교사 OOF", ok_st and ok_cb,
                    f"시드 메타 {sum(m is not None for m in metas.values())}/10, 학생mm {'통과' if ok_st else '실패'}, CatBoostmm {'통과' if ok_cb else '실패'}"))
    if a.preset == "P15":
        import json
        from cv3_p15 import gate_from_log as p15_gate, LGB_ROUNDS as LGB_ROUNDS15, CB_ITERS as CB_ITERS15, FEATS_SHA_T     # 이 preset에서만 필요한 무거운 import
        gate_ok, gate_txt = p15_gate(pd.read_csv(os.path.join(ROOT, "outputs", "experiment_log.csv")))
        res.append(("8) [P15-SUB]·[SUB-1106] 생성 조건 (가드 위반 없음 + A ≤ 남은 횟수별 기준)", gate_ok, gate_txt))
        file_sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest().upper() if os.path.exists(p) else None
        tp = P13_TEACHER[:-len(".parquet")] + ".json"
        tm = json.load(open(tp, encoding="utf-8")) if os.path.exists(tp) else {}
        made = os.path.join(SUB, P15_MADE)
        have = all(os.path.exists(os.path.join(made, f"{k}.csv")) for k in ("forecast", "composition"))
        t_ok = file_sha(P13_TEACHER) == P13_TEACHER_SHA256 and tm.get("y_teacher_sha") == P13_TEACHER_Y_SHA and tm.get("seed") == 7
        c_ok = file_sha(files["composition"]) == P13_COMP_SHA256
        dg_same = have and (pd.read_csv(files["composition"]).equals(pd.read_csv(os.path.join(made, "composition.csv")))
                            and pd.read_csv(files["forecast"], dtype={"ts": str})[["group", "ts"]].equals(pd.read_csv(os.path.join(made, "forecast.csv"), dtype={"ts": str})[["group", "ts"]]))
        res.append(("9) 교사 OOF 해시 2개·구성 해시 일치, DG 전·뒤 구성과 (group, ts) 행 같음", t_ok and c_ok and dg_same,
                    f"교사 OOF {'일치' if t_ok else '다름'}, 구성 {'일치' if c_ok else '다름'}, DG 전 파일 {'있음' if have else '없음'}, DG 전·뒤 {'같음' if dg_same else '다름'}"))
        metas = {}
        for kind in ("dst", "cbt"):
            for sd in P8_SEEDS:
                mp = os.path.join(ROOT, "data", "processed", f"test_pred_{kind}_{P15_MADE}_seed{sd}.json")
                metas[(kind, sd)] = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else None
        sr = {(m.get("site_ratio_sha"), m.get("site_ratio_eval_sha"), tuple(m.get("site_ratio_bounds") or ())) for m in metas.values() if m is not None}
        sr_ok = len(sr) == 1 and list(next(iter(sr))[2]) == list(tm.get("bounds") or [])
        ok_st = all(m is not None and m.get("feats_sha") == FEATS_SHA_T and m.get("n_feats") == 164 and m.get("availability_ok") is True and m.get("settings_ok") is True
                    and m.get("n_rounds") == LGB_ROUNDS15 and m.get("teacher_y_sha") == P13_TEACHER_Y_SHA for (k, _), m in metas.items() if k == "dst")
        ok_cb = all(m is not None and m.get("feats_sha") == FEATS_SHA_T and m.get("n_feats") == 164 and m.get("availability_ok") is True and m.get("settings_ok") is True
                    and (m.get("params") or {}).get("iterations") == CB_ITERS15 for (k, _), m in metas.items() if k == "cbt")
        res.append(("10) 학생t·CatBoostt 시드 5개씩: 164열 피처 해시 = 규칙 값, 가용성 통과(site_ratio 결측 0), 라운드·반복 수·교사 OOF, site_ratio 값 해시·블록 경계 같음",
                    ok_st and ok_cb and sr_ok,
                    f"시드 메타 {sum(m is not None for m in metas.values())}/10, 학생t {'통과' if ok_st else '실패'}, CatBoostt {'통과' if ok_cb else '실패'}, "
                    f"site_ratio {'같음' if sr_ok else '다름'}"))
    if a.preset == "P16":
        import json
        import numpy as np
        from cv3_p16 import gate_from_log as p16_gate, LGB_ROUNDS as LGB_ROUNDS16, ALPHA, CBM10_SHA256, CBM10_NAME, SITES10_SHA256     # 이 preset에서만 필요한 무거운 import
        from cv3_p3 import FEATS_SHA
        gate_ok, gate_txt = p16_gate(pd.read_csv(os.path.join(ROOT, "outputs", "experiment_log.csv")))
        res.append(("8) [P16-SUB]·[SUB-1106] 생성 조건 (가드 위반 없음 + A ≤ 남은 횟수별 기준)", gate_ok, gate_txt))
        file_sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest().upper() if os.path.exists(p) else None
        tp = P13_TEACHER[:-len(".parquet")] + ".json"
        tm = json.load(open(tp, encoding="utf-8")) if os.path.exists(tp) else {}
        made = os.path.join(SUB, P16_MADE)
        have = all(os.path.exists(os.path.join(made, f"{k}.csv")) for k in ("forecast", "composition"))
        t_ok = file_sha(P13_TEACHER) == P13_TEACHER_SHA256 and tm.get("y_teacher_sha") == P13_TEACHER_Y_SHA and tm.get("seed") == 7
        c_ok = file_sha(files["composition"]) == P13_COMP_SHA256
        dg_same = have and (pd.read_csv(files["composition"]).equals(pd.read_csv(os.path.join(made, "composition.csv")))
                            and pd.read_csv(files["forecast"], dtype={"ts": str})[["group", "ts"]].equals(pd.read_csv(os.path.join(made, "forecast.csv"), dtype={"ts": str})[["group", "ts"]]))
        res.append(("9) 교사 OOF 해시 2개·구성 해시 일치, DG 전·뒤 구성과 (group, ts) 행 같음", t_ok and c_ok and dg_same,
                    f"교사 OOF {'일치' if t_ok else '다름'}, 구성 {'일치' if c_ok else '다름'}, DG 전 파일 {'있음' if have else '없음'}, DG 전·뒤 {'같음' if dg_same else '다름'}"))
        proc = os.path.join(ROOT, "data", "processed")
        metas = {}
        for sd in P8_SEEDS:
            mp = os.path.join(proc, f"test_pred_dsh_{P16_MADE}_seed{sd}.json")
            metas[sd] = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else None
        mix = {m.get("mix_y_sha") for m in metas.values() if m is not None}
        ok_st = (all(m is not None and m.get("feats_sha") == FEATS_SHA and m.get("n_feats") == 163 and m.get("availability_ok") is True
                     and m.get("settings_ok") is True and m.get("label_ok") is True and m.get("n_rounds") == LGB_ROUNDS16 and m.get("alpha") == ALPHA
                     and m.get("teacher_y_sha") == P13_TEACHER_Y_SHA for m in metas.values()) and len(mix) == 1 and None not in mix)
        cb_ok = all(file_sha(os.path.join(proc, f"test_pred_cbm_{CBM10_NAME}_seed{sd}.parquet")) == CBM10_SHA256[sd] for sd in P8_SEEDS)
        s10, s16 = os.path.join(proc, f"test_pred_sites_{CBM10_NAME}.parquet"), os.path.join(proc, f"test_pred_sites_{P16_MADE}.parquet")
        cb_same = (file_sha(s10) == SITES10_SHA256 and os.path.exists(s16)
                   and np.array_equal(pd.read_parquet(s10).kwh_cb.to_numpy(dtype="float64"), pd.read_parquet(s16).kwh_cb.to_numpy(dtype="float64")))
        res.append(("10) 학생h 시드 5개: 피처 해시 = G2, 가용성 통과, 정답 도달·모델 설정 확인 통과, 라운드·α·교사 OOF, 섞은 정답 해시 같음 | CatBoostm 10회차 시드 5개 재사용(파일 해시, 중앙값 = 10회차 kwh_cb)",
                    ok_st and cb_ok and cb_same,
                    f"시드 메타 {sum(m is not None for m in metas.values())}/5, 학생h {'통과' if ok_st else '실패'}, CatBoostm 파일 해시 {'일치' if cb_ok else '다름'}, "
                    f"CatBoostm 몫 {'= 10회차' if cb_same else '≠ 10회차'}"))
    if a.preset == "P17":
        import json
        from cv3_p17 import gate_from_log as p17_gate, LGB_ROUNDS as LGB_ROUNDS17, CB_ITERS as CB_ITERS17, RATE, YEAR_DAYS, D_END_WANT     # 이 preset에서만 필요한 무거운 import
        from cv3_p3 import FEATS_SHA
        gate_ok, gate_txt = p17_gate(pd.read_csv(os.path.join(ROOT, "outputs", "experiment_log.csv")))
        res.append(("8) [P17-SUB]·[SUB-1106] 생성 조건 (가드 위반 없음 + A ≤ 남은 횟수별 기준)", gate_ok, gate_txt))
        file_sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest().upper() if os.path.exists(p) else None
        tp = P13_TEACHER[:-len(".parquet")] + ".json"
        tm = json.load(open(tp, encoding="utf-8")) if os.path.exists(tp) else {}
        made = os.path.join(SUB, P17_MADE)
        have = all(os.path.exists(os.path.join(made, f"{k}.csv")) for k in ("forecast", "composition"))
        t_ok = file_sha(P13_TEACHER) == P13_TEACHER_SHA256 and tm.get("y_teacher_sha") == P13_TEACHER_Y_SHA and tm.get("seed") == 7
        c_ok = file_sha(files["composition"]) == P13_COMP_SHA256
        dg_same = have and (pd.read_csv(files["composition"]).equals(pd.read_csv(os.path.join(made, "composition.csv")))
                            and pd.read_csv(files["forecast"], dtype={"ts": str})[["group", "ts"]].equals(pd.read_csv(os.path.join(made, "forecast.csv"), dtype={"ts": str})[["group", "ts"]]))
        res.append(("9) 교사 OOF 해시 2개·구성 해시 일치, DG 전·뒤 구성과 (group, ts) 행 같음", t_ok and c_ok and dg_same,
                    f"교사 OOF {'일치' if t_ok else '다름'}, 구성 {'일치' if c_ok else '다름'}, DG 전 파일 {'있음' if have else '없음'}, DG 전·뒤 {'같음' if dg_same else '다름'}"))
        metas = {}
        for kind in ("dsr", "cbr"):
            for sd in P8_SEEDS:
                mp = os.path.join(ROOT, "data", "processed", f"test_pred_{kind}_{P17_MADE}_seed{sd}.json")
                metas[(kind, sd)] = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else None
        common = {(m.get("d_end"), m.get("coef_sha"), m.get("rate"), m.get("year_days")) for m in metas.values() if m is not None}
        w_ok = len(common) == 1 and list(common)[0][0] == D_END_WANT["final"] and list(common)[0][2:] == (RATE, YEAR_DAYS) and list(common)[0][1]
        ok_st = all(m is not None and m.get("feats_sha") == FEATS_SHA and m.get("availability_ok") is True and m.get("settings_ok") is True and m.get("weights_ok") is True
                    and m.get("n_rounds") == LGB_ROUNDS17 and m.get("teacher_y_sha") == P13_TEACHER_Y_SHA for (k, _), m in metas.items() if k == "dsr")
        ok_cb = all(m is not None and m.get("feats_sha") == FEATS_SHA and m.get("availability_ok") is True and m.get("settings_ok") is True and m.get("weights_ok") is True
                    and (m.get("params") or {}).get("iterations") == CB_ITERS17 for (k, _), m in metas.items() if k == "cbr")
        res.append(("10) 학생r·CatBoostr 시드 5개씩: 피처 해시 = G2, 가용성 통과, 모델 설정·가중치 확인 통과, 라운드·반복 수·교사 OOF, D_end·계수 해시 같음", ok_st and ok_cb and bool(w_ok),
                    f"시드 메타 {sum(m is not None for m in metas.values())}/10, 학생r {'통과' if ok_st else '실패'}, CatBoostr {'통과' if ok_cb else '실패'}, "
                    f"D_end·계수 {'같음' if w_ok else '다름'}"))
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
