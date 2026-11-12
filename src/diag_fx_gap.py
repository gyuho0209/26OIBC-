"""제출 전 차이 크기 점검 (학습 없음, 읽기 전용. --log일 때만 experiment_log에 memo 한 줄 추가).
규칙: F1 = 사용자 지시 (2026-11-03 00:00 고정, 결과 보기 전). G1 = CLAUDE.md [GFS-SUB] (2026-11-03 13:55 고정). G2 = CLAUDE.md [G2-SUB] (2026-11-03 19:34 고정). H = CLAUDE.md [H-SUB] (2026-11-04 05:32 고정). G3 = CLAUDE.md [G3-SUB] (2026-11-04 20:47 고정). G4 = CLAUDE.md [G4-SUB] (2026-11-05 01:13 고정). P2 = CLAUDE.md [P2-SUB] (2026-11-05 04:06 고정). P1 = CLAUDE.md [P1-SUB] (2026-11-05 09:10 고정).

    python src/diag_fx_gap.py                    # F1+DG vs cs+DG, 표 출력만
    python src/diag_fx_gap.py --log              # 표 출력 + experiment_log memo (이미 있으면 추가 안 함)
    python src/diag_fx_gap.py --preset G1 [--log] [--cand-sub <폴더>]   # G1+DG vs F1+DG
    python src/diag_fx_gap.py --preset G2 [--log] [--cand-sub <폴더>]   # G2+DG vs G1+DG
    python src/diag_fx_gap.py --preset H [--log] [--cand-sub <폴더>]    # H+DG vs G2+DG. 참고로 평가 구간 봄 저수요일 11~15시 예측 합계 변화도 낸다
    python src/diag_fx_gap.py --preset G3 [--log] [--cand-sub <폴더>]   # G3+DG vs G2+DG
    python src/diag_fx_gap.py --preset G4 [--log] [--cand-sub <폴더>]   # G4+DG vs G2+DG
    python src/diag_fx_gap.py --preset G5 [--log] [--cand-sub <폴더>]   # G5+DG vs G2+DG. [G5-SUB] 생성 기준을 기록에서 확인하고 못 넘으면 멈춘다
    python src/diag_fx_gap.py --preset P2 [--log] [--cand-sub <폴더>]   # P2+DG vs G2+DG. fold3 후보는 cv3_p2.bundle_w_p2로 계산한다
    python src/diag_fx_gap.py --preset P1 [--log] [--cand-sub <폴더>]   # P1+DG vs G2+DG. fold3 후보는 cv3_p1.bundle_w_p1로 계산한다
    python src/diag_fx_gap.py --preset P3 [--log] [--cand-sub <폴더>]   # P3+DG vs G2+DG. fold3 후보는 cv3_p3.bundle_w_p3로 계산한다
    python src/diag_fx_gap.py --preset P8 [--log] [--cand-sub <폴더>]   # P8+DG vs P3+DG ([P8-SUB]). fold3 후보는 cv3_p8.bundle_w_p8, 기준은 cv3_p3.bundle_w_p3
    python src/diag_fx_gap.py --preset P13 [--log] [--cand-sub <폴더>]  # P13+DG vs P8+DG ([P13-SUB]). fold3 후보는 cv3_p13.bundle_w_p13, 기준은 cv3_p8.bundle_w_p8
    python src/diag_fx_gap.py --preset P14 [--log] [--cand-sub <폴더>]  # P14+DG vs P13+DG ([P14-SUB]). fold3 후보는 cv3_p14.bundle_w_p14, 기준은 cv3_p13.bundle_w_p13
    python src/diag_fx_gap.py --preset P15 [--log] [--cand-sub <폴더>]  # P15+DG vs P13+DG ([P15-SUB]). fold3 후보는 cv3_p15.bundle_w_p15, 기준은 cv3_p13.bundle_w_p13
    python src/diag_fx_gap.py --preset P16 [--log] [--cand-sub <폴더>]  # P16+DG vs P13+DG ([P16-SUB]). fold3 후보는 cv3_p16.bundle_w_p16, 기준은 cv3_p13.bundle_w_p13
    python src/diag_fx_gap.py --preset P17 [--log] [--cand-sub <폴더>]  # P17+DG vs P13+DG ([P17-SUB]). fold3 후보는 cv3_p17.bundle_w_p17, 기준은 cv3_p13.bundle_w_p13
    python src/diag_fx_gap.py --preset P22 [--log] [--cand-sub <폴더>]  # P22+DG vs P13+DG ([P22-SUB]). fold3 후보는 cv3_p22.bundle_w_p22, 기준은 cv3_p13.bundle_w_p13 (둘 다 P21 없음),
                                                                         #   평가 구간 기준은 12회차 e4csfxgrdcmw5_mirror_dg (둘 다 P21 적용)

값 = 묶음·시각별 |후보 예측 − 기준 예측|의 평균 ÷ 예측 평균.
  (1) fold3 검증 예측, 시드 세트 S1·S2 (세트 안 시드 3개의 발전소별 중앙값, mirror, fold3 학습 구간의 s·t̄)
  (2) 평가 구간 제출 파일 (시드 5개, [DG-final]). F1: e4csfx5_mirror_dg vs e4cs5_mirror_dg, G1: e4csfxg5_mirror_dg vs e4csfx5_mirror_dg
판정: (2)가 (1)의 0.5~2배이면 통과. 아니면 제출을 멈추고 원인을 찾는다. 종료 코드: 0 = 통과, 1 = 실패.

규칙 문구에 없는 세부 해석 (F1 때 결과를 보기 전 이 문서에 고정, G1도 같게 쓴다):
  - 묶음·시각별 = (묶음, ts) 행마다 절대 차이를 내고 모든 행을 평균한 값 하나.
  - 분모 = 기준 예측 평균. 분자와 같은 행으로 계산한다.
  - (1) = S1 값과 S2 값의 평균. 두 세트 예측을 먼저 평균하지 않는다 (앙상블이 커져 차이가 줄어든다).
  - 밤 행은 양쪽 모두 0이어서 값에 영향이 없다. 행을 따로 거르지 않는다.
참고 (판정에 안 씀): S1·S2 각각, 분모 후보, 묶음별, 시간대별, fold3 대상일 2025-01-01~2025-05-31.

입력 생성 시각: 저장된 예측과 제출 파일의 예측값만 쓴다 (전날 17시 이전 발행 예보, G1은 GFS 전날 00 UTC 실행(공개 전날 12:55 KST 무렵)으로 만든 값).
fold3 재현 확인에는 학습 구간 train/smp.csv만 쓴다. 평가 구간 실적·실측·SMP는 읽지 않는다.
"""
from __future__ import annotations
import argparse, hashlib, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from validate import OUTD, log_experiment
from cv3_fx import TAG, CS_TAG, RUN_SETS, BANDS, REF_FROM, REF_TO, dg_params, bundle_w
from rejudge_tiers import check_log

FOLD = "fold3"
F1_SHA_PREFIX = "58A23BEA9ED8D01D"                # 커밋 52b0167 기록
G1_SHA_PREFIX = "BAC0FFF0EC5FA962"                # 커밋 fe5ef87 기록, 리더보드 6회차
G2_SHA_PREFIX = "36810B43013421C4"                # 커밋 864a7c8 기록, 리더보드 7회차
LO, HI = 0.5, 2.0
SUB = os.path.join(P.ROOT, "outputs", "submissions")
PRESETS = {
    "F1": {"cand_tag": TAG, "base_tag": CS_TAG, "cand_sub": "e4csfx5_mirror_dg", "base_sub": "e4cs5_mirror_dg",
           "cand_log": "cv3fx:F1:{}:" + FOLD, "base_log": "cv3csdg:{}:" + FOLD, "cand_label": "F1+DG", "base_label": "cs+DG",
           "memo": "memo:F1 제출 전 점검", "rule": "규칙: 사용자 지시, 2026-11-03 00:00 고정, 결과 확인 전", "next": "5회차"},
    "G1": {"cand_tag": "E4csF1G1", "base_tag": TAG, "cand_sub": "e4csfxg5_mirror_dg", "base_sub": "e4csfx5_mirror_dg",
           "cand_log": "cv3gfs:G1:{}:" + FOLD, "base_log": "cv3fx:F1:{}:" + FOLD, "cand_label": "G1+DG", "base_label": "F1+DG",
           "memo": "memo:G1 제출 전 점검", "rule": "규칙: [GFS-SUB] 2026-11-03 13:55 고정, 결과 확인 전", "next": "G1"},
    "G2": {"cand_tag": "E4csF1G2", "base_tag": "E4csF1G1", "cand_sub": "e4csfxgr5_mirror_dg", "base_sub": "e4csfxg5_mirror_dg",
           "cand_log": "cv3g2:G2:{}:" + FOLD, "base_log": "cv3gfs:G1:{}:" + FOLD, "cand_label": "G2+DG", "base_label": "G1+DG",
           "memo": "memo:G2 제출 전 점검", "rule": "규칙: [G2-SUB] 2026-11-03 19:34 고정, 결과 확인 전", "next": "G2"},
    "H": {"cand_tag": "E4csF1G2H", "base_tag": "E4csF1G2", "cand_sub": "e4csfxgrh5_mirror_dg", "base_sub": "e4csfxgr5_mirror_dg",
          "cand_log": "cv3h:H:{}:" + FOLD, "base_log": "cv3g2:G2:{}:" + FOLD, "cand_label": "H+DG", "base_label": "G2+DG",
          "memo": "memo:H 제출 전 점검", "rule": "규칙: [H-SUB] 2026-11-04 05:32 고정, 결과 확인 전", "next": "H"},
    "G3": {"cand_tag": "E4csF1G3", "base_tag": "E4csF1G2", "cand_sub": "e4csfxgv5_mirror_dg", "base_sub": "e4csfxgr5_mirror_dg",
           "cand_log": "cv3g3:G3:{}:" + FOLD, "base_log": "cv3g2:G2:{}:" + FOLD, "cand_label": "G3+DG", "base_label": "G2+DG",
           "memo": "memo:G3 제출 전 점검", "rule": "규칙: [G3-SUB] 2026-11-04 20:47 고정, 결과 확인 전", "next": "G3"},
    "G4": {"cand_tag": "E4csF1G4", "base_tag": "E4csF1G2", "cand_sub": "e4csfxgs5_mirror_dg", "base_sub": "e4csfxgr5_mirror_dg",
           "cand_log": "cv3g4:G4:{}:" + FOLD, "base_log": "cv3g2:G2:{}:" + FOLD, "cand_label": "G4+DG", "base_label": "G2+DG",
           "memo": "memo:G4 제출 전 점검", "rule": "규칙: [G4-SUB] 2026-11-05 01:13 고정, 결과 확인 전", "next": "G4"},
    "G5": {"cand_tag": "E4csF1G5", "base_tag": "E4csF1G2", "cand_sub": "e4csfxgm5_mirror_dg", "base_sub": "e4csfxgr5_mirror_dg",
           "cand_log": "cv3g5:G5:{}:" + FOLD, "base_log": "cv3g2:G2:{}:" + FOLD, "cand_label": "G5+DG", "base_label": "G2+DG",
           "memo": "memo:G5 제출 전 점검", "rule": "규칙: [G5-SUB] 2026-11-05 15:48 고정, 결과 확인 전", "next": "G5", "gate": True},
    "P2": {"cand_tag": "E4csF1G2", "base_tag": "E4csF1G2", "cand_sub": "e4csfxgrb5_mirror_dg", "base_sub": "e4csfxgr5_mirror_dg", "blend": True,
           "cand_log": "cv3p2:P2:{}:" + FOLD, "base_log": "cv3g2:G2:{}:" + FOLD, "cand_label": "P2+DG", "base_label": "G2+DG",
           "memo": "memo:P2 제출 전 점검", "rule": "규칙: [P2-SUB] 2026-11-05 04:06 고정, 결과 확인 전", "next": "P2"},
    "P1": {"cand_tag": "E4csF1G2", "base_tag": "E4csF1G2", "cand_sub": "e4csfxgra5_mirror_dg", "base_sub": "e4csfxgr5_mirror_dg", "ensemble": True,
           "cand_log": "cv3p1:P1:{}:" + FOLD, "base_log": "cv3g2:G2:{}:" + FOLD, "cand_label": "P1+DG", "base_label": "G2+DG",
           "memo": "memo:P1 제출 전 점검", "rule": "규칙: [P1-SUB] 2026-11-05 09:10 고정, 결과 확인 전", "next": "P1"},
    "P3": {"cand_tag": "E4csF1G2cb", "base_tag": "E4csF1G2", "cand_sub": "e4csfxgrc5_mirror_dg", "base_sub": "e4csfxgr5_mirror_dg", "blend_cb": True,
           "cand_log": "cv3p3:P3:{}:" + FOLD, "base_log": "cv3g2:G2:{}:" + FOLD, "cand_label": "P3+DG", "base_label": "G2+DG",
           "memo": "memo:P3 제출 전 점검", "rule": "규칙: [P3-SUB] 2026-11-05 19:56 고정", "next": "P3"},
    "P8": {"cand_tag": "E4csF1G2ds", "base_tag": "E4csF1G2", "cand_sub": "e4csfxgrdc5_mirror_dg", "base_sub": "e4csfxgrc5_mirror_dg", "p8": True,
           "cand_log": "cv3p8:P8:{}:" + FOLD, "base_log": "cv3p3:P3:{}:" + FOLD, "cand_label": "P8+DG", "base_label": "P3+DG",
           "memo": "memo:P8 제출 전 점검", "rule": "규칙: [P8-SUB] 2026-11-06 19:40 고정", "next": "P8"},
    "P13": {"cand_tag": "E4csF1G2dsm", "base_tag": "E4csF1G2ds", "cand_sub": "e4csfxgrdcm5_mirror_dg", "base_sub": "e4csfxgrdc5_mirror_dg", "p13": True,
            "cand_log": "cv3p13:P13:{}:" + FOLD, "base_log": "cv3p8:P8:{}:" + FOLD, "cand_label": "P13+DG", "base_label": "P8+DG",
            "memo": "memo:P13 제출 전 점검", "rule": "규칙: [P13-SUB] 2026-11-07 17:15 고정", "next": "P13"},
    "P14": {"cand_tag": "E4csF1G2dsmm", "base_tag": "E4csF1G2dsm", "cand_sub": "e4csfxgrdcmm5_mirror_dg", "base_sub": "e4csfxgrdcm5_mirror_dg", "p14": True,
            "cand_log": "cv3p14:P14:{}:" + FOLD, "base_log": "cv3p13:P13:{}:" + FOLD, "cand_label": "P14+DG", "base_label": "P13+DG",
            "memo": "memo:P14 제출 전 점검", "rule": "규칙: [P14-SUB] 2026-11-08 00:47 고정", "next": "P14"},
    "P15": {"cand_tag": "E4csF1G2dst", "base_tag": "E4csF1G2dsm", "cand_sub": "e4csfxgrdcmt5_mirror_dg", "base_sub": "e4csfxgrdcm5_mirror_dg", "p15": True,
            "cand_log": "cv3p15:P15:{}:" + FOLD, "base_log": "cv3p13:P13:{}:" + FOLD, "cand_label": "P15+DG", "base_label": "P13+DG",
            "memo": "memo:P15 제출 전 점검", "rule": "규칙: [P15-SUB] 2026-11-08 11:45 고정", "next": "P15"},
    "P16": {"cand_tag": "E4csF1G2dsh", "base_tag": "E4csF1G2dsm", "cand_sub": "e4csfxgrdcmh5_mirror_dg", "base_sub": "e4csfxgrdcm5_mirror_dg", "p16": True,
            "cand_log": "cv3p16:P16:{}:" + FOLD, "base_log": "cv3p13:P13:{}:" + FOLD, "cand_label": "P16+DG", "base_label": "P13+DG",
            "memo": "memo:P16 제출 전 점검", "rule": "규칙: [P16-SUB] 2026-11-08 21:46 고정", "next": "P16"},
    "P17": {"cand_tag": "E4csF1G2dsr", "base_tag": "E4csF1G2dsm", "cand_sub": "e4csfxgrdcmr5_mirror_dg", "base_sub": "e4csfxgrdcm5_mirror_dg", "p17": True,
            "cand_log": "cv3p17:P17:{}:" + FOLD, "base_log": "cv3p13:P13:{}:" + FOLD, "cand_label": "P17+DG", "base_label": "P13+DG",
            "memo": "memo:P17 제출 전 점검", "rule": "규칙: [P17-SUB] 2026-11-09 00:21 고정", "next": "P17"},
    # [P22-SUB] (PLAN_p22 8장): (1) fold3 검증 P22+DG vs P13+DG (둘 다 P21 없음), (2) 평가 구간 e4csfxgrdcmew5_mirror_dg vs e4csfxgrdcmw5_mirror_dg (둘 다 P21 적용)
    "P22": {"cand_tag": "E4csF1G2dse", "base_tag": "E4csF1G2dsm", "cand_sub": "e4csfxgrdcmew5_mirror_dg", "base_sub": "e4csfxgrdcmw5_mirror_dg", "p22": True,
            "cand_log": "cv3p22:P22:{}:" + FOLD, "base_log": "cv3p13:P13:{}:" + FOLD, "cand_label": "P22+DG", "base_label": "P13+DG",
            "memo": "memo:P22 제출 전 점검", "rule": "규칙: [P22-SUB] 2026-11-11 16:25 고정", "next": "P22"},
}
P21DG_SHA = "A578EB21FFFB6DAD3C17F7EED5F693980B9765BDD222FFF8308C9B203A7188B2"   # e4csfxgrdcmw5_mirror_dg, 리더보드 12회차 ([P22-SUB] 기준)
P3DG_SHA_PREFIX = "7D26B6B13153EAC7"              # e4csfxgrc5_mirror_dg, 리더보드 8회차 (REPRODUCE 5절)
P8DG_SHA_PREFIX = "B41A651FB8248335"              # e4csfxgrdc5_mirror_dg, 리더보드 9회차 ([P13-SUB] 기준)
P13DG_SHA_PREFIX = "24B90D986432B353"             # e4csfxgrdcm5_mirror_dg, 리더보드 10회차 ([P14-SUB] 기준)


def gap(cand: np.ndarray, base: np.ndarray, denom: np.ndarray | None = None) -> float:
    """|후보 − 기준| 평균 ÷ 예측 평균 (기본 분모 = 기준)."""
    return float(np.abs(cand - base).mean() / (base if denom is None else denom).mean())


def table(cand: np.ndarray, base: np.ndarray, group: np.ndarray, hour: np.ndarray, cand_label: str) -> dict:
    """참고 항목별 값. 합계가 0인 구간(밤)은 NaN."""
    out = {"전체": gap(cand, base), f"전체(분모 {cand_label})": gap(cand, base, cand)}
    for g in sorted(set(group)):
        m = group == g
        out[f"묶음 {g}"] = gap(cand[m], base[m])
    for name, hours in BANDS:
        m = np.isin(hour, hours)
        out[name] = gap(cand[m], base[m]) if m.any() and base[m].sum() > 0 else float("nan")
    return out


def load_sub(name: str) -> pd.DataFrame:
    f = pd.read_csv(os.path.join(SUB, name, "forecast.csv"), dtype={"ts": str})
    if list(f.columns) != ["group", "ts", "forecast_kwh"]:
        sys.exit(f"[중단] {name} 열이 다름: {list(f.columns)}")
    return f


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", action="store_true", help="experiment_log에 memo 한 줄 추가")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="F1")
    ap.add_argument("--cand-sub", help="후보 제출 폴더 (기본은 preset의 이름, 시험용)")
    a = ap.parse_args()
    c = PRESETS[a.preset]
    cand_sub, base_sub = a.cand_sub or c["cand_sub"], c["base_sub"]
    cl, bl = c["cand_label"], c["base_label"]
    if c.get("gate"):                                 # [G5-SUB] 제출 파일 생성 기준(리더보드 후보 + A ≤ −1.2M)을 기록에서 확인하고, 어긋나면 멈춘다
        from cv3_g5 import gate_from_log
        ok, why = gate_from_log(pd.read_csv(f"{OUTD}/experiment_log.csv"))
        print(f"[G5-SUB] 생성 기준: {why}")
        if not ok:
            sys.exit("[중단] [G5-SUB] 생성 기준을 못 넘음 → 차이 크기 점검을 하지 않음")

    # ---- (2) 평가 구간 제출 파일
    sha = {n: hashlib.sha256(open(os.path.join(SUB, n, "forecast.csv"), "rb").read()).hexdigest().upper() for n in (cand_sub, base_sub)}
    f1_name = "e4csfx5_mirror_dg"                     # 생성 기록이 있는 F1 파일. 양쪽 preset에 다 들어간다
    if f1_name in sha and not sha[f1_name].startswith(F1_SHA_PREFIX):
        sys.exit(f"[중단] {f1_name} 해시가 생성 기록과 다름: {sha[f1_name][:16]}")
    if a.preset == "G2" and not sha[base_sub].startswith(G1_SHA_PREFIX):
        sys.exit(f"[중단] {base_sub} 해시가 생성 기록과 다름: {sha[base_sub][:16]}")
    if a.preset in ("H", "G3", "G4", "G5", "P2", "P1", "P3") and not sha[base_sub].startswith(G2_SHA_PREFIX):
        sys.exit(f"[중단] {base_sub} 해시가 생성 기록과 다름: {sha[base_sub][:16]}")
    if a.preset == "P8" and not sha[base_sub].startswith(P3DG_SHA_PREFIX):
        sys.exit(f"[중단] {base_sub} 해시가 생성 기록과 다름: {sha[base_sub][:16]}")
    if a.preset == "P13" and not sha[base_sub].startswith(P8DG_SHA_PREFIX):
        sys.exit(f"[중단] {base_sub} 해시가 생성 기록과 다름: {sha[base_sub][:16]}")
    if a.preset in ("P14", "P15", "P16", "P17") and not sha[base_sub].startswith(P13DG_SHA_PREFIX):
        sys.exit(f"[중단] {base_sub} 해시가 생성 기록과 다름: {sha[base_sub][:16]}")
    if a.preset == "P22" and sha[base_sub] != P21DG_SHA:
        sys.exit(f"[중단] {base_sub} 해시가 생성 기록과 다름: {sha[base_sub][:16]}")
    c1, c2 = (pd.read_csv(os.path.join(SUB, n, "composition.csv")) for n in (cand_sub, base_sub))
    if not c1.equals(c2):
        sys.exit("[중단] 두 제출 파일의 구성이 다름")
    a1, a2 = load_sub(cand_sub), load_sub(base_sub)
    if not a1[["group", "ts"]].equals(a2[["group", "ts"]]):
        sys.exit("[중단] 두 제출 파일의 행(묶음, ts)이 다름")
    f_e, b_e = a1.forecast_kwh.to_numpy(float), a2.forecast_kwh.to_numpy(float)
    g_e, h_e = a1.group.astype(str).to_numpy(), a1.ts.str.slice(11, 13).astype(int).to_numpy()
    T2 = table(f_e, b_e, g_e, h_e, cl)
    print(f"(2) 평가 구간: {len(a1):,}행, {cl} {f_e.sum() / 1000:,.1f} MWh, {bl} {b_e.sum() / 1000:,.1f} MWh, "
          f"후보 해시 {sha[cand_sub][:16]}, 기준 해시 {sha[base_sub][:16]}")
    if a.preset == "H":                               # [H-SUB] 참고 출력 (판정에 안 씀). 평가 구간 예측값과 달력만 쓴다
        from lowdemand_features import low_flag
        ts_e = pd.to_datetime(a1.ts)
        day_e = ts_e - pd.Timedelta(hours=1)
        m_e = (low_flag(ts_e) == 1) & day_e.dt.month.isin([3, 4, 5]).to_numpy() & ts_e.dt.hour.isin(range(11, 16)).to_numpy()
        print(f"(참고) 평가 구간 봄 저수요일 11~15시 예측 합계: {cl} {f_e[m_e].sum() / 1000:,.1f} MWh, {bl} {b_e[m_e].sum() / 1000:,.1f} MWh, "
              f"변화 {(f_e[m_e].sum() / b_e[m_e].sum() - 1) * 100:+.2f}% ({int(day_e[m_e].dt.date.nunique())}일)")

    # ---- (1) fold3 검증 예측 (후보·기준 W가 로그와 1원 이내인지 확인)
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    par = dg_params(sites, cap)
    T1, REF, W_c, W_b = {}, {}, {}, {}
    for st in RUN_SETS:
        if c.get("p8") or c.get("p13") or c.get("p14") or c.get("p15") or c.get("p16") or c.get("p17") or c.get("p22"):   # [P8] 증류 학생 + CatBoost vs P3+DG. [P13] 학생m·CatBoostm vs P8+DG. [P14]~[P17]·[P22] vs P13+DG
            from cv3_p8 import bundle_w_p8
            from cv3_p3 import bundle_w_p3
            if c.get("p22"):
                from cv3_p13 import bundle_w_p13
                from cv3_p22 import bundle_w_p22
                gf, ff, rf = bundle_w_p22(st, FOLD, par, mirror, cap, smp, smp_df)[:3]
                gb, fb, rb = bundle_w_p13(st, FOLD, par, mirror, cap, smp, smp_df)[:3]
            elif c.get("p17"):
                from cv3_p13 import bundle_w_p13
                from cv3_p17 import bundle_w_p17
                gf, ff, rf = bundle_w_p17(st, FOLD, par, mirror, cap, smp, smp_df)[:3]
                gb, fb, rb = bundle_w_p13(st, FOLD, par, mirror, cap, smp, smp_df)[:3]
            elif c.get("p16"):
                from cv3_p13 import bundle_w_p13
                from cv3_p16 import bundle_w_p16
                gf, ff, rf = bundle_w_p16(st, FOLD, par, mirror, cap, smp, smp_df)[:3]
                gb, fb, rb = bundle_w_p13(st, FOLD, par, mirror, cap, smp, smp_df)[:3]
            elif c.get("p15"):
                from cv3_p13 import bundle_w_p13
                from cv3_p15 import bundle_w_p15
                gf, ff, rf = bundle_w_p15(st, FOLD, par, mirror, cap, smp, smp_df)[:3]
                gb, fb, rb = bundle_w_p13(st, FOLD, par, mirror, cap, smp, smp_df)[:3]
            elif c.get("p14"):
                from cv3_p13 import bundle_w_p13
                from cv3_p14 import bundle_w_p14
                gf, ff, rf = bundle_w_p14(st, FOLD, par, mirror, cap, smp, smp_df)[:3]
                gb, fb, rb = bundle_w_p13(st, FOLD, par, mirror, cap, smp, smp_df)[:3]
            elif c.get("p13"):
                from cv3_p13 import bundle_w_p13
                gf, ff, rf = bundle_w_p13(st, FOLD, par, mirror, cap, smp, smp_df)[:3]
                gb, fb, rb = bundle_w_p8(st, FOLD, par, mirror, cap, smp, smp_df)[:3]
            else:
                gf, ff, rf = bundle_w_p8(st, FOLD, par, mirror, cap, smp, smp_df)[:3]
                gb, fb, rb = bundle_w_p3(st, FOLD, par, mirror, cap, smp, smp_df)[:3]
            if not gf[["group", "ts"]].equals(gb[["group", "ts"]]):
                sys.exit(f"[중단] {st} fold3 묶음 행이 다름")
            W_c[(st, FOLD)], W_b[(st, FOLD)] = rf["W"], rb["W"]
            T1[st] = table(ff, fb, gf.group.astype(str).to_numpy(), gf.hour.to_numpy(), cl)
            d = pd.to_datetime(pd.Series(gf.d.to_numpy())).dt.date.to_numpy()
            m = (d >= REF_FROM) & (d <= REF_TO)
            REF[st] = gap(ff[m], fb[m])
            print(f"(1) {st}: {len(gf):,}행, {cl} {ff.sum() / 1000:,.1f} MWh, {bl} {fb.sum() / 1000:,.1f} MWh, ts 시간대 {gf.ts.dt.tz}")
            continue
        if c.get("blend_cb"):                         # [P3] 후보는 G2 저장 예측과 CatBoost 저장 예측의 결합이다
            from cv3_p3 import bundle_w_p3
            gf, ff, rf, _, _ = bundle_w_p3(st, FOLD, par, mirror, cap, smp, smp_df)
        elif c.get("ensemble"):                       # [P1] 후보는 저장 예측 4개의 평균이다
            from cv3_p1 import bundle_w_p1
            gf, ff, rf, _ = bundle_w_p1(st, FOLD, par, mirror, cap, smp, smp_df)
        elif c.get("blend"):                          # [P2] 후보는 저장 예측에 묶음 모델을 결합한 값이다
            from cv3_p2 import bundle_w_p2
            gf, ff, rf, _ = bundle_w_p2(st, FOLD, c["cand_tag"], par, mirror, cap, smp, smp_df)
        else:
            gf, ff, rf, _ = bundle_w(st, FOLD, c["cand_tag"], par, mirror, cap, smp, smp_df)
        gb, fb, rb, _ = bundle_w(st, FOLD, c["base_tag"], par, mirror, cap, smp, smp_df)
        if not gf[["group", "ts"]].equals(gb[["group", "ts"]]):
            sys.exit(f"[중단] {st} fold3 묶음 행이 다름")
        W_c[(st, FOLD)], W_b[(st, FOLD)] = rf["W"], rb["W"]
        T1[st] = table(ff, fb, gf.group.astype(str).to_numpy(), gf.hour.to_numpy(), cl)
        d = pd.to_datetime(pd.Series(gf.d.to_numpy())).dt.date.to_numpy()
        m = (d >= REF_FROM) & (d <= REF_TO)
        REF[st] = gap(ff[m], fb[m])
        print(f"(1) {st}: {len(gf):,}행, {cl} {ff.sum() / 1000:,.1f} MWh, {bl} {fb.sum() / 1000:,.1f} MWh, ts 시간대 {gf.ts.dt.tz}")
    check_log(W_c, {k: c["cand_log"].format(k[0]) for k in W_c}, log, cl)
    check_log(W_b, {k: c["base_log"].format(k[0]) for k in W_b}, log, bl)
    print(f"저장 예측의 fold3 W = 로그 {c['cand_log'].split(':')[0]}·{c['base_log'].split(':')[0]} (1원 이내) 확인")

    # ---- 판정
    v1 = float(np.mean([T1[s]["전체"] for s in RUN_SETS]))
    v2 = T2["전체"]
    ratio = v2 / v1
    ok = LO <= ratio <= HI
    verdict = "통과" if ok else f"실패 → {c['next']} 제출 중단, 원인 조사"

    rows = []
    for k in T2:
        o1 = float(np.mean([T1[s][k] for s in RUN_SETS])) if all(k in T1[s] for s in RUN_SETS) else float("nan")
        rows.append({"항목": k, "S1 %": T1["S1"].get(k, float("nan")) * 100, "S2 %": T1["S2"].get(k, float("nan")) * 100,
                     "(1) %": o1 * 100, "(2) %": T2[k] * 100, "(2)÷(1)": T2[k] / o1 if o1 else float("nan")})
    print("\n" + pd.DataFrame(rows).set_index("항목").round(3).to_string())
    ref_avg = float(np.mean(list(REF.values())))
    print(f"\n참고: fold3 대상일 {REF_FROM}~{REF_TO} S1 {REF['S1'] * 100:.3f}%, S2 {REF['S2'] * 100:.3f}%, "
          f"평균 {ref_avg * 100:.3f}% → (2)÷이 값 = {v2 / ref_avg:.3f}배")
    print(f"참고: (2)÷S1 = {v2 / T1['S1']['전체']:.3f}배, (2)÷S2 = {v2 / T1['S2']['전체']:.3f}배")
    print(f"\n판정: (1) {v1 * 100:.3f}%, (2) {v2 * 100:.3f}%, (2)÷(1) = {ratio:.3f}배, 기준 {LO}~{HI}배 → {verdict}")

    if not a.log:
        return 0 if ok else 1
    if (log.experiment == c["memo"]).any():
        print(f"experiment_log에 '{c['memo']}' 행이 이미 있음 → 추가 안 함")
        return 0 if ok else 1
    next_step = f"{c['next']} 제출 조건 중 이 점검은 충족." if ok else f"{c['next']} 제출을 멈추고 원인을 찾는다."
    text = (f"{cl.split('+')[0]} 제출 전 점검 ({c['rule']}. src/diag_fx_gap.py, 세부 해석은 결과 확인 전 코드 문서에 고정): "
            f"값 = (묶음, ts) 행 |{cl} − {bl}| 평균 ÷ {bl} 평균. (1) fold3 S1 {T1['S1']['전체'] * 100:.3f}%, S2 {T1['S2']['전체'] * 100:.3f}%, "
            f"평균 {v1 * 100:.3f}%. (2) 평가 구간 {cand_sub} vs {base_sub} {v2 * 100:.3f}%. (2)÷(1) = {ratio:.3f}배, 기준 {LO}~{HI}배 → {'통과' if ok else '실패'}. "
            f"{next_step} 참고(판정에 안 씀): fold3 대상일 {REF_FROM}~{REF_TO} 평균 {ref_avg * 100:.3f}%, 한낮(11~15) (1) "
            f"{np.mean([T1[s]['한낮(11~15)'] for s in RUN_SETS]) * 100:.3f}%, (2) {T2['한낮(11~15)'] * 100:.3f}%. "
            f"후보 해시 {sha[cand_sub][:16]}, 기준 해시 {sha[base_sub][:16]}. 평가 구간 실적·SMP 미사용.")
    log_experiment([(c["memo"], text, "NA", "NA", "NA", "NA")])
    print(f"experiment_log에 '{c['memo']}' 행 추가")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
