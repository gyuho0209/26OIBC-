"""[P16] 학생 정답 섞기: 학생 LightGBM 정답 = float32(0.5 × 교사 OOF ŷ_T + 0.5 × 실적 y). P16 = 0.5 × 학생h + 0.5 × CatBoostm(P13 저장) + DG, 기준 P13+DG.
규칙: CLAUDE.md [P16]·[P16-SUB]·[P16-LB] (2026-11-08 21:46 실행 전 고정, 커밋 ed95188). 설계·계산 순서: 그 커밋의 docs/PLAN_p16_20261108.md.
P15 결과와 리더보드 11회차([P15-LB] 악화)를 본 뒤의 설계다. site_ratio 열은 쓰지 않는다.

    python src/cv3_p16.py --run --no-other-training           # 사전 확인 → 4칸 학습(학생h 12회 + 결정성 확인 1회) → 판정 v2 보고 (기록 없음)
    python src/cv3_p16.py --run --no-other-training --resume  # 저장된 시드는 읽어서 쓰고 남은 것만 학습 (사전 확인은 다시 함)
    python src/cv3_p16.py --report-only [--log]               # 저장본으로 판정 v2 보고 (--log: cv3p16:P16:<세트>:<fold>, memo:학생 정답 섞기 P16 판정)
    python src/cv3_p16.py --check-only                        # 규칙 문구·고정값·버전만 확인 (학습 없음)

피처 생성 시각·원천 종류: G2 163열 그대로다(예보 열 D-1 10·17시 발행, 태양 계산 수식, 달력 ts, G1·G2 열 −665분, F1 열은 src/cv3_fx.py 머리말).
  새 피처·외부 자료·패키지·다운로드는 없다. 평가 구간 실적·SMP·실측은 읽지 않는다.
학습 정답 (학습 구간 값만, 학습 정답에만 쓰임):
  ŷ_T = 교사 OOF 저장본(cv3_p8.run_teacher 저장본, 교사는 다시 학습하지 않는다)의 y_teacher. 교사 kWh 예측 ÷ 설비용량을 0~1.2로 자른 float32(이용률).
  y   = pipeline.train_frames의 y. 처리된 실적 ÷ 설비용량, 음수 0·0~1.2로 자른 float32(이용률). 정답을 바꾸기 전 값.
  y_h = float32(0.5 × ŷ_T + 0.5 × y) (float64로 계산). P13이 ŷ_T를 넣던 행(교사 행 중 exclude 아닌 행)의 y 자리에 넣는다.
  그 뒤 cs 변환(y ÷ cs 분모, 0~3)·가중치·학습 행·클립은 pipeline.train_predict 같은 코드다.
학습: pipeline.train_predict 안의 fit만 hook으로 바꾼다(pipeline.py는 고치지 않는다).
  학생h: P13 학생m 경로(pipeline.LGB_PARAMS, cfg "params"에 시드만, cfg "n_rounds" 1800, G2 163열)이고 정답만 y_h다.
  CatBoost: 학습하지 않는다. P13 CatBoostm 저장 예측(cv3_seedpred_E4csF1G2cbm_<세트>_<fold>)을 그대로 쓴다.
정답 확인 (칸마다): 교사 OOF 저장본의 y 열 = 학습 프레임 교사 행의 실적, 학습 행 y = y_h(값 해시), y_h 유한·0~1.2, 학습 뒤 원래 실적으로 돌아옴.
학습마다 확인: LightGBM에 들어간 정답 = clip(y_h ÷ cs 분모, 0, 3)(X.index 기준, 값이 정확히 같음), 피처 = G2 163열 해시, Booster 설정 = LGB_PARAMS(seed만)·나무 1800개.
결정성 확인: fold2·S1 시드 2024를 2회 학습해 예측 값 배열 바이트 해시와 저장 파일 SHA256이 같아야 한다(두 번째 예측은 _rep 파일, 판정에 안 씀).
α·섞는 방식·라운드·비율·시드를 바꾸는 명령줄 인자는 없다. 제출 파일은 이 스크립트가 만들지 않는다(src/make_p16_submission.py).
--no-other-training: 다른 세션의 학습이 없음을 세션 목록과 실행 중인 python 프로세스로 확인했다는 표시. 없으면 학습하지 않는다.
학습 중: 15초마다 전원을 확인하고, 끊기면 종료 코드 3으로 끝낸다. 끝난 시드 저장본은 남는다 (--resume).
저장 (덮어쓰지 않음): data/processed/cv3_seedpred_E4csF1G2dsh_<세트>_<fold>[_seed<시드>[_rep]].parquet·.json,
  outputs/p16_fold_times.csv, p16_determinism.csv, p16_mix.json, p16_report.txt, p16_status.txt, p16_run.log, p16_availability_report.csv.
"""
from __future__ import annotations
import argparse, datetime, gc, hashlib, json, os, re, subprocess, sys, time, traceback
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import leakcheck as LC
from scoring import k_of, PENALTY_RATE, settle
from validate import OUTD, aggregate, log_experiment
from cv3 import FOLDS, E4, model_fold
from cv3_seedsets import SETS, fmt, load_saved, pred_path, run_fold
from cv3_blend_seedsets import on_ac_power, power_str
from cv3_bc import bundles, day_w
from cv3_dg import years
from cv3_fx import (FX_FEATS, RUN_SETS, JUDGE, CAP_TIER, BANDS, REF_FROM, REF_TO, REPRO_LOG, REPRO_REF_M, EXIT_WARN, TRAIN_END,
                    Tee, append_csv, attach_fx, dg_params, make_cfg as fx_make_cfg, start_watchdog)
from cv3_g2 import plan_regions
from cv3_p2 import dg_apply
import cv3_p3 as C3
from cv3_p3 import FEATS_SHA, N_G2, feats_sha, meta_path, rho_mid
import cv3_p5 as Q5
from cv3_p6 import sub_threshold, sub_gate, remaining_submissions
import cv3_p8 as Q8
import cv3_p13 as N13
import cv3_p14 as N14
from rejudge_tiers import v2_stats, tier_v2, check_log
from validators import print_result
from gfs_features import G2_REGIONS, G2_FEATS, MANIFEST_SHA256, add_g2_to_cfg, add_to_cfg, check_regions, manifest_sha

M_ = 1e6
STM_TAG, CBM_TAG = N13.STM_TAG, N13.CBM_TAG           # P13 저장 예측 "E4csF1G2dsm"(기준·참고)·"E4csF1G2cbm"(후보의 CatBoost 몫 그대로)
STH_TAG = "E4csF1G2dsh"                               # h = 섞은 정답
LGB_ROUNDS = 1800                                     # P13과 같음
LR = 0.06                                             # pipeline.LGB_PARAMS 학습률 그대로
ALPHA = 0.5                                           # y_h = ALPHA × ŷ_T + (1 − ALPHA) × y. 하나만, 결과 뒤 바꾸지 않는다
Y_MAX = 1.2
DET_CELL, DET_SEED = ("S1", "fold2"), 2024
RULE_KEY = "[P16] 학생 정답 섞기 결합 판정 (2026-11-08 21:46 실행 전 고정"
RULE_COMMIT = "ed95188"
CHANGE_TEXT = "변경은 하나다: 학생 LightGBM의 학습 정답을 교사 OOF ŷ_T에서 0.5 × ŷ_T + 0.5 × 실적으로 바꾼다(α = 0.5 하나, 결과를 본 뒤 바꾸지 않는다)"
MIX_TEXT = "섞은 정답 y_h = float32(0.5 × ŷ_T + 0.5 × y)(float64로 계산)"
PLACE_TEXT = "학습 프레임 round 17의 y 자리 중 P13이 ŷ_T를 넣던 행(교사 행 중 exclude 아닌 행)에 넣는다"
CB_TEXT = "CatBoost는 새로 학습하지 않고 P13 CatBoostm 저장 예측(cv3_seedpred_E4csF1G2cbm_<세트>_<fold>)을 그대로 쓴다"
BLEND_TEXT = "P16 = 0.5 × 학생h + 0.5 × CatBoostm(P13 저장), 그 뒤 DG"
LABEL_TEXT = "LightGBM에 들어간 학습 정답 = clip(y_h ÷ cs 분모, 0, 3)(학습 행 위치 기준, 값이 정확히 같음)"
DET_TEXT = "fold2·S1 시드 2024를 학생h 2회 학습해 예측 값 배열 바이트 해시와 저장 파일 SHA256이 같아야 한다"
SUB_APPROVAL = "(사용자 사전 승인 2026-11-08, 결과 전: 판정이 생성 조건을 충족하면 승인 없이 제출 파일을 만들고 [P16-SUB] 점검까지 한다"
# [P16-SUB] CatBoostm 재사용: 10회차 생성 때 저장된 시드별 예측 (2026-11-08 규칙 고정 전에 존재·SHA256 확인)
CBM10_NAME = "e4csfxgrdcm5_mirror"
CBM10_SHA256 = {7: "C2E26D5F2E8524B72DA2975B3FDE9DC73A3C5D6890C75C4DE45677B468026D9D",
                42: "0E9A62AA50417BA267C45DBEEE67CFFDD551FBD34CBD9AE817122C9F9DC07595",
                123: "B4FC3D27B006B23285F77F868296B1715430BCBF6CFC22FC17C255BD972CD815",
                2024: "677B0CB944ED965BF78805C13A50B14EF7426CB097EA09E12405D5D4F7220BD7",
                31337: "C2A5A18ED3C2BEC80086C172B629A92A6248A31BB421D496863753EDA38A0F80"}
SITES10_SHA256 = "E430298622BFB5FA1E7DFEB29B517DE9A4DB9113D73EF807E3F51289D6CBE709"     # 10회차 test_pred_sites_e4csfxgrdcm5_mirror.parquet
RULE_TEXTS = (RULE_KEY, CHANGE_TEXT, MIX_TEXT, PLACE_TEXT, CB_TEXT, BLEND_TEXT, LABEL_TEXT, DET_TEXT, SUB_APPROVAL, SITES10_SHA256, *CBM10_SHA256.values())
CELLS = [("S1", "fold2"), ("S2", "fold2"), ("S1", "fold3"), ("S2", "fold3")]
P13_MEAN_M = 128.834
G2_CHECK_SEED = 2024
MEMO = "memo:학생 정답 섞기 P16 판정"
MODEL_NAME = "학생h"
FINAL_TEACHER = f"{P.PROC}/p8_teacher_oof_final_e4csfxgrdc5_mirror.parquet"
BEFORE = TRAIN_END + pd.Timedelta(hours=1)            # 제출 경로의 학습 구간 끝 (= 평가 구간 첫 시각)

TIMES = f"{OUTD}/p16_fold_times.csv"
DET_CSV = f"{OUTD}/p16_determinism.csv"
MIX_JSON = f"{OUTD}/p16_mix.json"
REPORT_OUT = f"{OUTD}/p16_report.txt"
STATUS = f"{OUTD}/p16_status.txt"
AV_REPORT = f"{OUTD}/p16_availability_report.csv"
RUNLOG = f"{OUTD}/p16_run.log"
LAST = ["시작 전"]
Y0_SHA = [None]                       # 학습 프레임 원래 정답 y(실적)의 해시
YH_SHA = [None]                       # 지금 칸의 섞은 정답을 넣은 y 전체의 해시


def done(stage: str) -> None:
    LAST[0] = stage
    print(f"[단계 완료] {stage}", flush=True)


def status(msg: str) -> None:
    with open(STATUS, "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} | {msg} | 마지막으로 끝난 단계: {LAST[0]}\n")


def power_ok() -> bool:
    ok = on_ac_power() is True
    if not ok:
        status(f"중단: 학습 중 전원 끊김 ({power_str()})")
        print(f"\n[중단] 학습 중 전원 끊김 ({power_str()}) → 종료. 끝난 시드 저장본은 남음, --resume으로 이어서 가능", flush=True)
    return ok


def fold_of(name: str) -> tuple:
    return next(x for x in FOLDS if x[0] == name)


def seed_path(s: str, fold: str, seed: int, rep: bool = False) -> str:
    return f"{P.PROC}/cv3_seedpred_{STH_TAG}_{s}_{fold}_seed{seed}{'_rep' if rep else ''}.parquet"


def arr_sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def file_sha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest().upper()


# ---------------------------------------------------------------- 섞은 정답
def mix_y(yT: np.ndarray, y: np.ndarray) -> np.ndarray:
    """y_h = float32(ALPHA × ŷ_T + (1 − ALPHA) × y), float64로 계산. 두 입력은 같은 행 순서의 이용률. 결측·범위 밖이면 ValueError."""
    a, b = np.asarray(yT), np.asarray(y)
    if a.shape != b.shape or a.dtype != np.float32 or b.dtype != np.float32:
        raise ValueError(f"섞을 두 정답의 모양·dtype이 다름: {a.shape} {a.dtype} / {b.shape} {b.dtype}")
    for nm, v in (("ŷ_T", a), ("y", b)):
        if not np.isfinite(v).all() or (v < 0).any() or (v > Y_MAX).any():
            raise ValueError(f"{nm}가 0~{Y_MAX} 이용률이 아님 (결측 또는 범위 밖)")
    out = (ALPHA * a.astype("float64") + (1.0 - ALPHA) * b.astype("float64")).astype("float32")
    if not np.isfinite(out).all() or (out < 0).any() or (out > Y_MAX).any():
        raise ValueError("섞은 정답이 0~1.2 밖")
    return out


def set_mix_y(F: dict, m: np.ndarray, yT: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """F[17].y의 교사 행(m) 중 exclude 아닌 행을 y_h로 바꾼다(cv3_p8.set_student_y와 같은 행). 반환 (원래 y, 바꾼 y 전체)."""
    y0 = F[17].y.to_numpy(dtype="float32").copy()
    idx = np.flatnonzero(m)
    if len(idx) != len(yT):
        raise ValueError(f"교사 행 {len(idx):,} ≠ ŷ_T {len(yT):,}")
    tr = ~F[17].exclude.to_numpy()[idx]
    yh = mix_y(np.asarray(yT, dtype="float32")[tr], y0[idx[tr]])     # 넣는 행(교사 행 중 exclude 아닌 행)만 섞는다
    y1 = y0.copy()
    y1[idx[tr]] = yh
    F[17]["y"] = y1
    return y0, y1


def mix_stats(yT: np.ndarray, y: np.ndarray, yh: np.ndarray) -> dict:
    """학습 행 정답 통계 (이용률): |ŷ_T − y| 평균, y_h − y 평균, y_h − ŷ_T 평균, y_h 범위."""
    a, b, h = (np.asarray(v, dtype="float64") for v in (yT, y, yh))
    return {"rows": int(len(a)), "abs_teacher_minus_y": round(float(np.abs(a - b).mean()), 6), "yh_minus_y": round(float((h - b).mean()), 6),
            "yh_minus_teacher": round(float((h - a).mean()), 6), "yh_min": round(float(h.min()), 6), "yh_max": round(float(h.max()), 6),
            "teacher_mean": round(float(a.mean()), 6), "y_mean": round(float(b.mean()), 6), "yh_mean": round(float(h.mean()), 6)}


def teacher_actual_check(path: str, d17: pd.DataFrame) -> int:
    """교사 OOF 저장본의 (site_id, ts, y) = d17(학습 프레임 교사 행의 site_id, ts, 실적 y)이어야 한다. 반환 행 수. 아니면 ValueError."""
    x = pd.read_parquet(path, columns=["site_id", "ts", "y"])
    x["ts"] = x.ts.dt.as_unit("us")
    if len(x) != len(d17) or not (x.site_id.equals(d17.site_id.reset_index(drop=True)) and x.ts.equals(d17.ts.reset_index(drop=True))):
        raise ValueError(f"교사 OOF 저장본 행(site_id, ts)이 학습 프레임과 다름: {os.path.basename(path)}")
    if not np.array_equal(x.y.to_numpy(dtype="float32"), d17.y.to_numpy(dtype="float32"), equal_nan=True):
        raise ValueError(f"교사 OOF 저장본의 y 열이 학습 프레임 실적과 다름: {os.path.basename(path)}")
    return int(len(x))


# ---------------------------------------------------------------- 학습 (P13 학생m 경로, 정답만 y_h, 모델 설정·정답 도달 확인)
def train_one(cfg: dict, TR: dict, PR: dict, tr_mask: np.ndarray, smp: pd.Series, seed: int, y_expect: np.ndarray, total: int | None = None) -> tuple:
    """pipeline.train_predict 안의 fit만 바꿔 한 번 학습·예측하고 정답 도달·모델 설정을 확인한다(어긋나면 ValueError).
    y_expect = TR[17] 행 순서의 섞은 정답 전체(이용률). 반환 (예측, 모델, 피처, 학습 초). total은 selftest 전용이다 (기본 = 규칙 값)."""
    total = LGB_ROUNDS if total is None else total
    if cfg.get("n_rounds") != total:
        raise ValueError(f"학생h cfg의 n_rounds {cfg.get('n_rounds')} ≠ {total}")
    if cfg.get("target") != "cs":
        raise ValueError(f"학생h 목표가 cs가 아님: {cfg.get('target')}")
    want = {"seed": seed}
    cache = {}
    orig = P.fit
    ghi = TR[17].ghi_cs.to_numpy()

    def hook(X, y, w=None, objective="l1", params=None, n_rounds=None):
        if objective != "l1" or params != want:
            raise ValueError(f"설정이 P13 경로와 다름: objective={objective}, params={params}")
        if "m" in cache:
            raise ValueError("fit이 두 번 불림 (mode both는 한 번)")
        if n_rounds != total:
            raise ValueError(f"LightGBM 라운드 {n_rounds} ≠ {total}")
        idx = X.index.to_numpy()
        if not np.array_equal(idx, np.flatnonzero(tr_mask)):
            raise ValueError("X.index ≠ 학습 행 위치 (행 순서가 바뀜)")
        d = P.cs_denom(pd.DataFrame({"ghi_cs": ghi[idx]}))
        expect = np.clip(np.asarray(y_expect)[idx] / d, 0.0, P.CS_RATIO_MAX)
        if not np.array_equal(np.asarray(y, dtype="float64"), expect):
            raise ValueError("LightGBM에 들어간 학습 정답 ≠ clip(y_h ÷ cs 분모, 0, 3)")
        t0 = time.time()
        m = orig(X, y, w, objective=objective, params=params, n_rounds=n_rounds)
        bad = N14.lgb_problems(m, seed, P.LGB_PARAMS["learning_rate"], total)
        if bad:
            raise ValueError(f"모델 설정이 규칙과 다름: {bad}")
        cache.update(m=m, t=time.time() - t0, label_rows=int(len(idx)))
        return m

    P.fit = hook
    try:
        p, _, feats = P.train_predict({**cfg, "params": want}, TR, PR, tr_mask, smp, return_models=True)
    finally:
        P.fit = orig
    return np.asarray(p, dtype="float64"), cache["m"], feats, cache["t"]


# ---------------------------------------------------------------- 사전 확인
def check_rule() -> None:
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        text = fh.read()
    for key in RULE_TEXTS:
        if key not in text:
            sys.exit(f"[사전 확인 실패] CLAUDE.md 문구가 코드와 다름: {key}")
    plan = plan_regions()
    if plan != G2_REGIONS or list(plan) != G2_FEATS:
        sys.exit(f"[사전 확인 실패] 권역 표가 G2 규칙 커밋과 다름: {plan} vs {G2_REGIONS}")
    done(f"권역 표: {check_regions()}")
    g2 = C3.g2_cfg_plan()
    f = P.feats_for(g2)
    if (len(f) != N_G2 or feats_sha(f) != FEATS_SHA or g2.get("target") != "cs" or SETS["S1"] != [2024, 31337, 1234] or SETS["S2"] != [11, 99, 777]
            or C3.BLEND_WEIGHT != 0.5 or ALPHA != 0.5 or LGB_ROUNDS != 1800 or N13.LGB_ROUNDS != LGB_ROUNDS or P.N_ROUNDS != 600
            or P.LGB_PARAMS["learning_rate"] != LR or Q8.YT_MAX != Y_MAX or P.CS_RATIO_MAX != 3.0):
        sys.exit(f"[사전 확인 실패] 구성이 규칙과 다름: 피처 {len(f)}개, 목표 {g2.get('target')}, 시드 {SETS}, α {ALPHA}, 라운드 {LGB_ROUNDS}, "
                 f"학습률 {P.LGB_PARAMS['learning_rate']}")
    done(f"규칙 확인: 피처 {len(f)}개(G2 해시), 목표 cs, 학생h 정답 = float32({ALPHA} × ŷ_T + {1 - ALPHA} × y), 학습률 {LR}, {LGB_ROUNDS}라운드, "
         f"CatBoost = P13 CatBoostm 저장 예측, 비율 0.5·0.5")
    done(f"버전: {Q5.check_versions()}")
    m = Q5.make_fit("p3", iterations=2)(pd.DataFrame(np.random.default_rng(0).normal(size=(200, 3)), columns=list("abc")).astype("float32"),
                                        np.random.default_rng(1).normal(size=200), None, 1)
    bad = C3.resolved_problems(C3.model_params(m), {**Q5.resolved_want("p3"), "iterations": 2, "random_seed": 1})
    if bad:
        sys.exit(f"[사전 확인 실패] P3 CatBoost 설정이 규칙과 다름: {bad}")
    done("P3 CatBoost 설정 확인 (기본값 포함, 저장 예측을 만든 설정)")


def teacher_checks(F: dict) -> None:
    """교사 OOF 저장본 4칸과 제출용 저장본의 y 열 = 학습 프레임 교사 행의 실적 (섞을 실적이 교사 OOF를 만들 때의 실적과 같다는 확인)."""
    d = F[17]
    for s, f in CELLS:
        _, start, _ = fold_of(f)
        m = (d.ts < start).to_numpy()
        try:
            n = teacher_actual_check(Q8.teacher_path(s, f), d.loc[m, ["site_id", "ts", "y"]])
        except ValueError as e:
            sys.exit(f"[사전 확인 실패] {s} {f}: {e}")
        done(f"교사 OOF {s} {f}: 저장본 y 열 = 학습 프레임 실적 ({n:,}행)")
    m = (d.ts < BEFORE).to_numpy()
    try:
        n = teacher_actual_check(FINAL_TEACHER, d.loc[m, ["site_id", "ts", "y"]])
    except ValueError as e:
        sys.exit(f"[사전 확인 실패] 제출용 교사 OOF: {e}")
    done(f"제출용 교사 OOF: 저장본 y 열 = TRAIN_END 이전 학습 프레임 실적 ({n:,}행)")


def precheck(sites, cap, mirror, smp, smp_df, log, par):
    """사전 확인 전체. 통과하면 (학습 프레임, 실적, G2 cfg)."""
    check_rule()
    if on_ac_power() is not True:
        sys.exit(f"[사전 확인 실패] 전원 상태: {power_str()}")
    done(f"전원: {power_str()}")
    print("  자체 테스트 실행 (src/selftest.py)", flush=True)
    r = subprocess.run([sys.executable, os.path.join(P.ROOT, "src", "selftest.py")], cwd=P.ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    last = [x for x in r.stdout.splitlines() if x.strip()][-1] if r.stdout.strip() else "(출력 없음)"
    if r.returncode != 0:
        sys.exit(f"[사전 확인 실패] selftest 종료 코드 {r.returncode}: {last}")
    done(f"selftest: {last}")
    N14.check_p13_base(par, mirror, cap, smp, smp_df, log)      # P13+DG 4칸 = 로그 cv3p13(1원 이내), 4칸 평균 128.834M, 세트 파일 8개 설정, 교사 OOF 저장본 4칸
    done("기준 P13+DG 확인 (cv3_p14.check_p13_base와 같은 함수, CatBoostm 세트 파일 4칸 설정 포함)")
    if manifest_sha() != MANIFEST_SHA256:
        sys.exit(f"[사전 확인 실패] GFS manifest.csv SHA256이 다름: {manifest_sha()}")
    done("저장본: GFS manifest SHA256 일치")
    t0 = time.time()
    gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
    gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
    done(f"학습 프레임 준비 {fmt(time.time() - t0)}")
    name, start, end = FOLDS[0]
    tf = time.time()
    va = model_fold(E4, F, gen_raw, start, end, smp)
    W = settle(aggregate(va, mirror), smp_df)["W"]
    ref = float(log.loc[log.experiment == REPRO_LOG, "val_W"].iloc[-1])
    if abs(W - ref) >= 0.5 or round(ref / M_, 6) != REPRO_REF_M:
        sys.exit(f"[사전 확인 실패] E4 시드 42 fold1 재현 실패 (차이 {W - ref:+,.3f}원)")
    done(f"E4 시드 42 fold1 재현: {W / M_:.6f}M, 로그와 차이 {W - ref:+.3f}원 ({fmt(time.time() - tf)})")
    del va
    import train_final as TF
    from check_availability import availability
    t1 = time.time()
    src_tr = attach_fx(F, "train", sites)
    _, PR = TF.test_frames(sites)
    src_te = attach_fx(PR, "test", sites)
    cfg = fx_make_cfg({k: LC.mx(src_tr[k], src_te[k]) for k in FX_FEATS})
    cfg = add_to_cfg(cfg, F, PR)
    cfg = add_g2_to_cfg(cfg, F, PR)
    feats = P.feats_for(cfg)
    if (len(feats) != N_G2 or feats_sha(feats) != FEATS_SHA or "teacher_obs" in cfg or "n_rounds" in cfg or "params" in cfg
            or cfg.get("target") != "cs"):
        sys.exit("[사전 확인 실패] G2 피처 이름·순서·목표가 다르거나 교사 플래그·라운드·params 키가 있음")
    Q8.student_cfg(cfg)
    Q8.frames_clean(F)
    done(f"G2 열 생성·결측 위치 확인 (학습·평가 프레임) {fmt(time.time() - t1)}, 피처 해시 = G2, 목표 cs, 실측 열 없음")
    P.check_no_leak(feats, cfg, F, PR, where="P16 사전 확인")
    done(f"누출 검사 통과: 입력 {len(feats)}개")
    mask = ((F[17].ts <= TRAIN_END) & ~F[17].exclude).to_numpy()
    res = availability(cfg, F, PR, mask, out=AV_REPORT)
    print_result(res, "평가 구간 동적 검사 (G2 설정)")
    if not res.ok:
        sys.exit("[사전 확인 실패] 평가 구간 동적 검사 실패 항목 있음 → 학습하지 않음")
    if res.warnings:
        print("\n[멈춤] 평가 구간 동적 검사 경고가 있어 학습하지 않음:", flush=True)
        for w in res.warnings:
            print("  - " + w, flush=True)
        status("멈춤: 동적 검사 경고")
        sys.exit(EXIT_WARN)
    done("평가 구간 동적 검사 통과 (G2 163열): 실패 없음, 경고 없음")
    del PR
    gc.collect()
    Y0_SHA[0] = arr_sha(F[17].y.to_numpy(dtype="float32"))
    teacher_checks(F)
    t3 = time.time()
    _, s2, e2 = fold_of("fold2")
    va = run_fold(cfg, [G2_CHECK_SEED], F, gen_raw, s2, e2, smp)
    d = Q5.compare_g2(va, load_saved("E4csF1G2", "S1", "fold2"), G2_CHECK_SEED, "S1 fold2")
    if P.fit.__name__ != "fit":
        sys.exit("[사전 확인 실패] pipeline.fit이 원래 함수가 아님")
    done(f"G2 경로 확인: S1 fold2 시드 {G2_CHECK_SEED} G2 재학습 = cv3g2 저장본 (최대 차이 {d:.1e} kWh, {fmt(time.time() - t3)})")
    if arr_sha(F[17].y.to_numpy(dtype="float32")) != Y0_SHA[0]:
        sys.exit("[사전 확인 실패] 사전 확인 중 정답 y가 바뀜")
    return F, gen_raw, cfg


# ---------------------------------------------------------------- 칸 학습
def now_meta(extra: dict | None = None) -> dict:
    base = {"model": MODEL_NAME, "n_feats": N_G2, "feats_sha": FEATS_SHA, "rule_commit": RULE_COMMIT, "lightgbm": "pipeline.LGB_PARAMS",
            "n_rounds": LGB_ROUNDS, "alpha": ALPHA, "target_mix": "float32(0.5 × ŷ_T + 0.5 × y)"}
    return {**base, **(extra or {})}


def make_seed_meta(now: dict, info: dict) -> dict:
    clash = sorted(set(now) & set(info))
    if clash:
        raise AssertionError(f"시드 메타의 학습 정보가 설정 키를 덮어씀: {clash}")
    return {**now, **info}


def check_y(F: dict, state: str) -> None:
    """state "orig" = 원래 실적, "mix" = 지금 칸의 섞은 정답. 해시가 아니면 멈춘다."""
    got = arr_sha(F[17].y.to_numpy(dtype="float32"))
    want = Y0_SHA[0] if state == "orig" else YH_SHA[0]
    if want is None or got != want:
        sys.exit("[중단] 학습 프레임 정답 y가 예상과 다름 (" + ("원래 실적이어야 함" if state == "orig" else "섞은 정답이어야 함") + ")")


def train_seed(cfg, F, gen_raw, smp, s: str, fold: str, seed: int, path: str, now: dict, y_mix: np.ndarray, rep: bool = False) -> None:
    if on_ac_power() is not True:
        sys.exit(f"[중단] 전원 상태: {power_str()} → 학습 시작 안 함")
    if os.path.exists(path):
        sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음): {path}")
    check_y(F, "mix")
    _, start, end = fold_of(fold)
    ts = F[17].ts
    tr_mask = ((ts < start) & ~F[17].exclude).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    c = {**cfg, "n_rounds": LGB_ROUNDS}
    tw, p0 = time.time(), power_str()
    lab = " (결정성 확인 2회차)" if rep else ""
    print(f"  학습 시작: {MODEL_NAME} {s} {fold} 시드 {seed}{lab} | {datetime.datetime.now():%H:%M:%S} | {p0}", flush=True)
    try:
        p, m, feats, t_fit = train_one(c, F, PR, tr_mask, smp, seed, y_mix)
    except ValueError as e:
        sys.exit(f"[중단] {MODEL_NAME} {s} {fold} 시드 {seed}: {e}")
    if len(feats) != N_G2 or feats_sha(feats) != FEATS_SHA:
        sys.exit("[중단] 학습 피처가 G2 163열과 다름")
    del m
    col = f"kwh_{seed}"
    day = PR[17][["site_id", "ts"]].copy()
    vg = gen_raw[(gen_raw.ts >= start) & (gen_raw.ts <= end)].reset_index(drop=True)
    va = vg.merge(day.assign(**{col: p}), on=["site_id", "ts"], how="left")
    va[[col]] = va[[col]].fillna(0.0)
    va = va[["site_id", "ts", "energy", col]]
    saved = load_saved(STM_TAG, s, fold)
    if not (va.site_id.equals(saved.site_id) and va.ts.equals(saved.ts)):
        sys.exit("[중단] P13 저장본과 행(site_id, ts)이 다름")
    t = time.time() - tw
    meta = make_seed_meta(now, {"seed": seed, "t_sec": round(t, 1), "fit_sec": round(t_fit, 1), "train_rows": int(tr_mask.sum()),
                                "settings_ok": True, "label_ok": True, "rep": rep, "value_sha": arr_sha(va[col].to_numpy(dtype="float64")),
                                "power": f"{p0} → {power_str()}"})
    va.to_parquet(path, index=False)
    with open(meta_path(path), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "model": MODEL_NAME, "set": s, "fold": fold, "seed": seed,
                       "rep": rep, "train_rows": int(tr_mask.sum()), "fit_sec": round(t_fit, 1), "t_sec": round(t, 1),
                       "power_start": p0, "power_end": power_str()})
    done(f"{MODEL_NAME} {s} {fold} 시드 {seed}{lab} 저장: 학습+예측 {fmt(t)} (학습 {fmt(t_fit)}), 학습 {int(tr_mask.sum()):,}행, "
         f"정답 도달 확인·모델 설정 확인 통과")
    del va, PR
    gc.collect()


def check_det(s: str, f: str, seed: int) -> None:
    """결정성 확인: 같은 시드 2회 학습의 예측 값 배열 바이트 해시와 저장 파일 SHA256이 같아야 한다. 어긋나면 멈춘다."""
    a, b = seed_path(s, f, seed), seed_path(s, f, seed, rep=True)
    col = f"kwh_{seed}"
    va, vb = (arr_sha(pd.read_parquet(p)[col].to_numpy(dtype="float64")) for p in (a, b))
    fa, fb = file_sha(a), file_sha(b)
    append_csv(DET_CSV, {"checked_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "model": MODEL_NAME, "set": s, "fold": f, "seed": seed,
                         "value_sha_1": va, "value_sha_2": vb, "file_sha_1": fa, "file_sha_2": fb, "value_same": va == vb, "file_same": fa == fb})
    if va != vb or fa != fb:
        status(f"중단: 결정성 확인 실패 {MODEL_NAME}")
        sys.exit(f"[중단] 결정성 확인 실패: {MODEL_NAME} {s} {f} 시드 {seed} 값 해시 {'같음' if va == vb else '다름'}, 파일 해시 {'같음' if fa == fb else '다름'}")
    done(f"결정성 확인: {MODEL_NAME} {s} {f} 시드 {seed} 2회 학습 → 값 해시 {va[:16]}… 같음, 파일 SHA256 {fa[:16]}… 같음")


def assemble(s: str, f: str, paths: dict, now: dict) -> None:
    keys = ["site_id", "ts", "energy"]
    out = None
    for sd in SETS[s]:
        x = pd.read_parquet(paths[sd])
        with open(meta_path(paths[sd]), encoding="utf-8") as fh:
            m = json.load(fh)
        if (list(x.columns) != keys + [f"kwh_{sd}"] or {k: m.get(k) for k in now} != now or m.get("settings_ok") is not True
                or m.get("label_ok") is not True or m.get("rep") is not False):
            sys.exit(f"[중단] 시드 저장본 열·설정이 예상과 다름: {paths[sd]}")
        if out is None:
            out = x
        else:
            if not out[keys].equals(x[keys]):
                sys.exit(f"[중단] 시드 저장본 행이 서로 다름: {paths[sd]}")
            out[f"kwh_{sd}"] = x[f"kwh_{sd}"].to_numpy()
    p = pred_path(STH_TAG, s, f)
    if os.path.exists(p):
        sys.exit(f"[중단] 이미 있는 세트 파일 (덮어쓰지 않음): {p}")
    out.to_parquet(p, index=False)
    with open(meta_path(p), "w", encoding="utf-8") as fh:
        json.dump({**now, "seeds": SETS[s]}, fh, ensure_ascii=False, indent=1)
    done(f"{MODEL_NAME} {s} {f} 세트 파일 저장: 시드 {SETS[s]}")


def set_meta_ok(s: str, f: str) -> dict:
    p = pred_path(STH_TAG, s, f)
    if not os.path.exists(p):
        sys.exit(f"[중단] 세트 파일 없음: {p}")
    with open(meta_path(p), encoding="utf-8") as fh:
        saved = json.load(fh)
    want = now_meta()
    if {k: saved.get(k) for k in want} != want or saved.get("seeds") != SETS[s]:
        sys.exit(f"[중단] 세트 파일 설정이 현재와 다름: {p}")
    with open(meta_path(Q8.teacher_path(s, f)), encoding="utf-8") as fh:
        tm = json.load(fh)
    if saved.get("teacher_y_sha") != tm.get("y_teacher_sha") or saved.get("teacher_seed") != Q8.teacher_seed(s) or not saved.get("mix_y_sha"):
        sys.exit(f"[중단] 학생h 세트 파일의 교사 OOF·섞은 정답 기록이 저장본과 다름: {p}")
    return saved


def save_mix(key: str, body: dict) -> None:
    allm = {}
    if os.path.exists(MIX_JSON):
        with open(MIX_JSON, encoding="utf-8") as fh:
            allm = json.load(fh)
    if key in allm:
        if allm[key].get("mix_y_sha") != body["mix_y_sha"]:
            sys.exit(f"[중단] {key} 섞은 정답 해시가 저장된 기록과 다름")
        return
    allm[key] = body
    with open(MIX_JSON, "w", encoding="utf-8") as fh:
        json.dump(allm, fh, ensure_ascii=False, indent=1)


def train_cell(cfg, F, gen_raw, smp, s: str, f: str, resume: bool, now: dict, y_mix: np.ndarray) -> None:
    if os.path.exists(pred_path(STH_TAG, s, f)):
        if not resume:
            sys.exit(f"[중단] 이미 있는 세트 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {pred_path(STH_TAG, s, f)}")
        saved = set_meta_ok(s, f)
        if saved.get("mix_y_sha") != now["mix_y_sha"]:
            sys.exit(f"[중단] 세트 파일의 섞은 정답 해시가 지금 계산한 값과 다름: {s} {f}")
        print(f"  {MODEL_NAME} {s} {f}: 세트 저장본 사용 (설정 같음)", flush=True)
        return
    paths = {}
    for sd in SETS[s]:
        q = seed_path(s, f, sd)
        paths[sd] = q
        if os.path.exists(q):
            if not resume:
                sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {q}")
            print(f"  {MODEL_NAME} {s} {f} 시드 {sd}: 저장본 사용", flush=True)
        else:
            train_seed(cfg, F, gen_raw, smp, s, f, sd, q, now, y_mix)
        if (s, f) == DET_CELL and sd == DET_SEED:     # 결정성 확인: 같은 시드를 한 번 더 학습
            r = seed_path(s, f, sd, rep=True)
            if os.path.exists(r):
                if not resume:
                    sys.exit(f"[중단] 이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {r}")
                print(f"  {MODEL_NAME} {s} {f} 시드 {sd} 결정성 확인 2회차: 저장본 사용", flush=True)
            else:
                train_seed(cfg, F, gen_raw, smp, s, f, sd, r, now, y_mix, rep=True)
            check_det(s, f, sd)
    assemble(s, f, paths, now)


def train_student_cell(cfg, F, gen_raw, sites, smp, s: str, f: str, resume: bool) -> None:
    """학생h 한 칸: 저장된 교사 OOF(교사는 다시 학습하지 않음)와 실적을 섞은 정답으로 바꾸고 → 시드 3개 → 세트 파일 → 정답을 되돌린다."""
    if not os.path.exists(Q8.teacher_path(s, f)):
        sys.exit(f"[중단] 저장된 교사 OOF 없음 → 교사를 다시 학습하지 않고 멈춤: {Q8.teacher_path(s, f)}")
    check_y(F, "orig")
    m, yT, tmeta = Q8.run_teacher(cfg, F, sites, smp, s, f, resume=True)
    try:
        n = teacher_actual_check(Q8.teacher_path(s, f), F[17].loc[m, ["site_id", "ts", "y"]])
    except ValueError as e:
        sys.exit(f"[중단] {s} {f}: {e}")
    try:
        y0, y1 = set_mix_y(F, m, yT)
    except ValueError as e:
        sys.exit(f"[중단] {s} {f} 섞은 정답: {e}")
    YH_SHA[0] = arr_sha(y1)
    try:
        _, start, _ = fold_of(f)
        tr = ((F[17].ts < start) & ~F[17].exclude).to_numpy()
        idx = np.flatnonzero(m)
        trm = ~F[17].exclude.to_numpy()[idx]
        if arr_sha(y0) != Y0_SHA[0] or not np.array_equal(np.flatnonzero(tr), idx[trm]):
            sys.exit("[중단] 학습 행이 교사 행 중 exclude 아닌 행과 다르거나 원래 정답 해시가 다름")
        yh_tr = F[17].y.to_numpy(dtype="float32")[tr]
        if not np.array_equal(yh_tr, mix_y(yT[trm], y0[tr])):
            sys.exit("[중단] 학생h 학습 행의 y가 float32(0.5 × ŷ_T + 0.5 × y)와 다름")
        st = mix_stats(yT[trm], y0[tr], yh_tr)
        mix_sha = arr_sha(yh_tr)
        save_mix(f"{s}_{f}", {**st, "mix_y_sha": mix_sha, "teacher_y_sha": tmeta["y_teacher_sha"], "teacher_rows": n})
        now = now_meta({"teacher_y_sha": tmeta["y_teacher_sha"], "teacher_seed": tmeta["seed"], "mix_y_sha": mix_sha})
        done(f"학생h 정답 교체: {s} {f} 학습 {int(tr.sum()):,}행의 y ← float32(0.5 × ŷ_T + 0.5 × y) (교사 시드 {tmeta['seed']}, 다시 학습하지 않음, "
             f"교사 OOF y 열 = 실적 {n:,}행) | |ŷ_T − y| 평균 {st['abs_teacher_minus_y']:.4f}, y_h − y 평균 {st['yh_minus_y']:+.4f}, "
             f"y_h 범위 {st['yh_min']:.3f}~{st['yh_max']:.3f}")
        train_cell(cfg, F, gen_raw, smp, s, f, resume, now, y1)
    finally:
        F[17]["y"] = y0
        YH_SHA[0] = None
    check_y(F, "orig")


# ---------------------------------------------------------------- 판정 보고
def bundle_w_p16(st: str, f: str, par: dict, mirror, cap, smp, smp_df) -> tuple:
    """(1) Sh·Cm 묶음 합 → (2) 50:50 → (3) DG. 반환 (묶음 프레임, 예측 배열, settle 결과, 일 단위 W, Sh, Cm)."""
    gs = bundles(st, f, mirror, cap, tag=STH_TAG)
    gc_ = bundles(st, f, mirror, cap, tag=CBM_TAG)
    Q5.same_rows(gs, gc_)
    S, C = gs.forecast.to_numpy(dtype="float64"), gc_.forecast.to_numpy(dtype="float64")
    s_, tb, _ = par[f]
    fc = dg_apply(C3.blend(S, C), s_, years(gs.ts), tb)
    return gs, fc, settle(gs[["group", "ts", "actual"]].assign(forecast=fc), smp_df), day_w(gs, fc, smp), S, C


def gate_from_log(log: pd.DataFrame, remaining: int | None = None) -> tuple[bool, str]:
    """[P16-SUB]·[SUB-1106] 생성 조건을 experiment_log로 확인한다: memo:학생 정답 섞기 P16 판정의 판정 등급·가드 위반 문구 + 로그 4칸으로 다시 계산한 A(P16 − P13).
    반환 (충족 여부, 설명). 기록이 없으면 충족 아님. remaining은 selftest에서만 넘긴다(기본은 submission_log로 센다)."""
    memo = log.loc[log.experiment == MEMO, "change"]
    if memo.empty:
        return False, f"{MEMO} 행 없음"
    W = pd.to_numeric(log.set_index("experiment").val_W, errors="coerce")
    names = [(f"cv3p16:P16:{s}:{f}", f"cv3p13:P13:{s}:{f}") for s in RUN_SETS for f in JUDGE]
    miss = [n for pair in names for n in pair if n not in W.index]
    if miss:
        return False, f"로그 행 없음 {miss}"
    a_m = float(np.mean([W[c] - W[b] for c, b in names])) / M_
    txt = str(memo.iloc[-1])
    m = re.search(r"판정 v2 fold2·3 → ([^,]+?), 최종", txt)
    g = re.search(r"가드 위반 ([^.]+?)\.", txt)
    if not (m and g):
        return False, "판정 문구를 읽지 못함"
    raw, bad = m.group(1), ([] if g.group(1) == "없음" else [g.group(1)])
    rem = remaining_submissions() if remaining is None else remaining
    thr = sub_threshold(rem)
    return sub_gate(raw, bad, a_m, rem), (f"판정 {raw}, 가드 위반 {g.group(1)}, A {a_m:+.3f}M (로그 4칸, P16 − P13), 남은 제출 {rem}회 → 기준 "
                                          + ("새 후보에 쓰지 않음" if thr is None else f"A ≤ {thr}M"))


def report2(par, mirror, cap, smp, smp_df, log, write_log: bool) -> None:
    pd.set_option("display.width", 240)
    lines = []

    def out(x: str = "") -> None:
        print(x, flush=True)
        lines.append(x)
    W, D, RES, BD, SOLO, CORR, SPREAD = ({} for _ in range(7))
    rows = []
    for f in JUDGE:
        for s in RUN_SETS:
            set_meta_ok(s, f)
            N13.set_meta_ok(STM_TAG, s, f)
            N13.set_meta_ok(CBM_TAG, s, f)
            gp, fp, rp, dp, Sm, Cm = N13.bundle_w_p13(s, f, par, mirror, cap, smp, smp_df)
            gh, fc, rc, dc, Sh, Ch = bundle_w_p16(s, f, par, mirror, cap, smp, smp_df)
            Q5.same_rows(gp, gh)
            if not np.array_equal(Ch, Cm):
                sys.exit("[중단] 후보의 CatBoost 몫이 P13 CatBoostm과 다름")
            W[("base", s, f)], W[("cand", s, f)] = rp["W"], rc["W"]
            D[("base", s, f)], D[("cand", s, f)] = dp, dc
            RES[(s, f)] = rc
            wt = PENALTY_RATE * gp.ts.map(smp).to_numpy() * k_of(gp.ts)
            a_ = gp.actual.to_numpy(dtype="float64")
            dw = wt * (np.abs(fc - a_) - np.abs(fp - a_))
            h = gp.ts.dt.hour.to_numpy()
            BD[(s, f)] = {lab: float(dw[np.isin(h, hrs)].sum()) for lab, hrs in BANDS}
            if abs(sum(BD[(s, f)].values()) - (rc["W"] - rp["W"])) >= 1.0 or abs(dc.sum() - rc["W"]) >= 1.0:
                sys.exit("[중단] 시간대·일 단위 합계 ≠ fold ΔW")
            s_, tb, _ = par[f]
            t = years(gp.ts)
            base = gp[["group", "ts", "actual"]]
            fSh, fSm, fCm = (dg_apply(v, s_, t, tb) for v in (Sh, Sm, Cm))
            wSh, wSm, wCm = (settle(base.assign(forecast=v), smp_df)["W"] for v in (fSh, fSm, fCm))
            SOLO[(s, f)] = {"학생h": wSh, "학생m": wSm, "CatBoostm": wCm}
            CORR[(s, f)] = {"학생h·CatBoostm": rho_mid(fSh, fCm, a_, gp.ts), "학생m·CatBoostm(P13)": rho_mid(fSm, fCm, a_, gp.ts),
                            "학생h·학생m": rho_mid(fSh, fSm, a_, gp.ts)}
            SPREAD[(s, f)] = 0.5 * (wSh + wCm) - rc["W"]
            rows.append({"세트": s, "fold": f, "기준 P13+DG W (원)": f"{rp['W']:,.0f}", "P16+DG W (원)": f"{rc['W']:,.0f}",
                         "ΔW (원)": f"{rc['W'] - rp['W']:+,.0f}", "ΔW ÷ 기준 %": f"{(rc['W'] - rp['W']) / rp['W'] * 100:+.3f}"})
    check_log({(s, f): W[("base", s, f)] for s in RUN_SETS for f in JUDGE}, {(s, f): f"cv3p13:P13:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 P13+DG")
    out(f"===== [P16] 판정 v2 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} =====")
    out(f"후보: 0.5 × 학생h {STH_TAG}({LGB_ROUNDS}라운드, 정답 = float32(0.5 × ŷ_T + 0.5 × y)) + 0.5 × CatBoostm {CBM_TAG}(P13 저장 예측 그대로), 그 뒤 DG "
        "| 기준 P13+DG W = 로그 cv3p13 (1원 이내)")
    out("s·t̄: " + ", ".join(f"{f} {v[0] * 100:+.3f}%/년, {v[1]:.3f}년 ({v[2]}곳)" for f, v in par.items()))
    out("\n=== 세트·fold별 W와 ΔW (후보 − 기준) ===\n" + pd.DataFrame(rows).to_string(index=False))
    dws = {s: {f: W[("cand", s, f)] - W[("base", s, f)] for f in JUDGE} for s in RUN_SETS}
    dmean = {f: float(np.mean([dws[s][f] for s in RUN_SETS])) for f in JUDGE}
    for s in RUN_SETS:
        out(f"  {s}: " + " / ".join(f"{dws[s][f] / M_:+.3f}" for f in JUDGE) + f" | 2 fold 평균 {np.mean(list(dws[s].values())) / M_:+.3f} 백만 원")
    out("  두 세트 평균: " + " / ".join(f"{dmean[f] / M_:+.3f}" for f in JUDGE) + f" | A {np.mean(list(dmean.values())) / M_:+.3f} 백만 원")
    st = v2_stats(W, D, folds=JUDGE)
    raw = tier_v2(st)
    final = CAP_TIER if raw == "채택" else raw
    bad = [f for f, v in st["guard_lo"].items() if v > 0]
    ok_set = all(v < 0 for v in st["R_set"].values())
    out("\n=== 판정 v2 (fold2·3, 시드 세트 S1·S2, 기준 P13+DG) ===")
    out(f"A = {st['A']:+.3f} 백만 원")
    out(f"R = {st['R'] * 100:+.3f}% (fold별 r: " + ", ".join(f"{f} {v * 100:+.3f}%" for f, v in st["r"].items()) + ")")
    out(f"R_S1 = {st['R_set']['S1'] * 100:+.3f}%, R_S2 = {st['R_set']['S2'] * 100:+.3f}%")
    out(f"R 80번째 백분위 = {st['R_q80'] * 100:+.3f}%, R 95번째 백분위 = {st['R_q95'] * 100:+.3f}%")
    out("fold 가드 하한 (두 세트 평균 ΔW 부트스트랩 5번째 백분위, 백만 원): " + ", ".join(f"{f} {v:+.3f}" for f, v in st["guard_lo"].items())
        + f" → 위반 {','.join(bad) if bad else '없음'}")
    out(f"[J1 채택] A ≤ −2M: {st['A'] <= -2} | R 95번째 < 0: {st['R_q95'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    out(f"[J2 리더보드 후보] R 80번째 < 0: {st['R_q80'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    out(f"[J3/J4] |A| < 2M: {abs(st['A']) < 2}")
    out(f"판정 v2: {raw} → 최종 (CAP 적용): {final}. 운영 모델은 바꾸지 않음 ([P16-LB]를 따름)")
    rem = remaining_submissions()
    thr = sub_threshold(rem)
    sg = sub_gate(raw, bad, st["A"], rem)
    out(f"[P16-SUB]·[SUB-1106] (A는 로컬 기준 P13+DG) 판정 시점 남은 제출 {rem}회 → A 기준 {('새 후보에 쓰지 않음' if thr is None else f'≤ {thr}M')} | 가드 위반 없음 {not bad}, "
        f"기각 아님 {raw != '기각'}, A {st['A']:+.3f}M → " + ("생성 조건 충족 → 사용자 사전 승인으로 제출 파일 생성·[P16-SUB] 점검 (제출은 안 함)" if sg else "생성 조건 불충족 → 제출 파일을 만들지 않음"))
    ref, ndays = {}, 0
    for s in RUN_SETS:
        x = D[("cand", s, "fold3")] - D[("base", s, "fold3")]
        sel = [REF_FROM <= d <= REF_TO for d in x.index]
        ref[s] = float(x[sel].sum())
        ndays = int(np.sum(sel))
    ref_mean = float(np.mean(list(ref.values())))
    out(f"\n=== (참고) fold3 대상일 {REF_FROM}~{REF_TO} ΔW ({ndays}일) ===")
    out(f"S1 {ref['S1'] / M_:+.3f}, S2 {ref['S2'] / M_:+.3f}, 두 세트 평균 {ref_mean / M_:+.3f} 백만 원")
    brows = []
    for lab, _ in BANDS:
        row = {"시간대(ts 시)": lab}
        for f in JUDGE:
            for s in RUN_SETS:
                row[f"{f} {s}"] = f"{BD[(s, f)][lab] / M_:+.3f}"
        row["4개 평균"] = f"{np.mean([BD[(s, f)][lab] for s in RUN_SETS for f in JUDGE]) / M_:+.3f}"
        brows.append(row)
    out("\n=== (참고) 시간대별 ΔW (백만 원) ===\n" + pd.DataFrame(brows).to_string(index=False))
    orows = [{"세트": s, "fold": f, "학생h − 학생m (M)": f"{(SOLO[(s, f)]['학생h'] - SOLO[(s, f)]['학생m']) / M_:+.3f}",
              **{f"한낮 상관 {k}": f"{v:.4f}" for k, v in CORR[(s, f)].items()}, "분산 효과 (M)": f"{SPREAD[(s, f)] / M_:+.3f}"} for f in JUDGE for s in RUN_SETS]
    out("\n=== (참고) 단독 + DG의 학생m 대비 ΔW, 한낮 오차 상관, 분산 효과 (4칸) ===\n" + pd.DataFrame(orows).to_string(index=False))
    solo_h = float(np.mean([SOLO[c]["학생h"] - SOLO[c]["학생m"] for c in SOLO])) / M_
    out(f"단독+DG ΔW 4칸 평균: 학생h − 학생m {solo_h:+.3f}M")
    corr_m = {k: float(np.mean([CORR[c][k] for c in CORR])) for k in next(iter(CORR.values()))}
    out("한낮 오차 상관 평균: " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items()))
    spread_v = float(np.mean(list(SPREAD.values()))) / M_
    out(f"분산 효과 0.5 × (W_Sh + W_Cm) − W_P16 평균 {spread_v:+.3f}M (P13 +3.127M)")
    mix_txt = ""
    if os.path.exists(MIX_JSON):
        with open(MIX_JSON, encoding="utf-8") as fh:
            mj = json.load(fh)
        mrows = [{"칸": k, "학습 행": v["rows"], "|ŷ_T − y| 평균": v["abs_teacher_minus_y"], "y_h − y 평균": v["yh_minus_y"], "y_h − ŷ_T 평균": v["yh_minus_teacher"],
                  "ŷ_T 평균": v["teacher_mean"], "y 평균": v["y_mean"], "y_h 범위": f"{v['yh_min']:.3f}~{v['yh_max']:.3f}"} for k, v in mj.items()]
        out("\n=== (참고) 학습 정답 통계 (이용률, 학습 행) ===\n" + pd.DataFrame(mrows).to_string(index=False))
        mix_txt = "정답 통계 |ŷ_T − y| 평균 " + "/".join(f"{mj[k]['abs_teacher_minus_y']:.4f}" for k in mj) + f"({'/'.join(mj)})"
    tm_txt, det_txt = "", ""
    if os.path.exists(TIMES):
        tm = pd.read_csv(TIMES, encoding="utf-8-sig")
        out("\n=== (참고) 학습 시간 ===\n" + tm.to_string(index=False))
        main_ = tm[~tm.rep.astype(str).str.lower().eq("true")]
        tm_txt = (f"학습+예측 합(결정성 2회차 제외) {MODEL_NAME} {fmt(main_.t_sec.sum())}, 시드당 fold2 {fmt(main_[main_.fold == 'fold2'].t_sec.min())}~"
                  f"{fmt(main_[main_.fold == 'fold2'].t_sec.max())}·fold3 {fmt(main_[main_.fold == 'fold3'].t_sec.min())}~{fmt(main_[main_.fold == 'fold3'].t_sec.max())}")
        out(tm_txt + f", 전체 합 {fmt(tm.t_sec.sum())}")
    if os.path.exists(DET_CSV):
        dt = pd.read_csv(DET_CSV, encoding="utf-8-sig")
        out("\n=== (참고) 결정성 확인 ===\n" + dt[["model", "set", "fold", "seed", "value_same", "file_same"]].to_string(index=False))
        det_txt = "결정성 확인(fold2·S1 시드 2024 2회) " + ", ".join(f"{r.model} 값·파일 {'같음' if bool(r.value_same) and bool(r.file_same) else '다름'}" for r in dt.itertuples())
    with open(REPORT_OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n\n")
    print(f"\n보고: {REPORT_OUT}", flush=True)
    if not write_log:
        print("(experiment_log 기록 안 함)", flush=True)
        return
    names = [f"cv3p16:P16:{s}:{f}" for s in RUN_SETS for f in JUDGE]
    if log.experiment.isin(names + [MEMO]).any():
        sys.exit("[중단] experiment_log에 cv3p16 또는 memo:학생 정답 섞기 P16 판정 행이 이미 있음 → 추가 안 함")
    text0 = ("[P16] 0.5 × 학생h + 0.5 × CatBoostm(P13 저장 예측 그대로), 결합 뒤 DG. P13에서 학생 LightGBM 정답만 교사 OOF → float32(0.5 × ŷ_T + 0.5 × 실적 y)"
             "(이용률, α = 0.5)로 바꿈(G2 163열, 1800라운드, 세트 시드 3개 중앙값)")
    log_experiment([(f"cv3p16:P16:{s}:{f}", f"3구간 {f} | {text0}, 시드세트 {s} {SETS[s]} × (1 + s(t − t̄)), "
                     f"s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror", RES[(s, f)]["S"], RES[(s, f)]["W"], RES[(s, f)]["R"], RES[(s, f)]["AE"])
                    for s in RUN_SETS for f in JUDGE])
    memo = (f"{text0}, src/cv3_p16.py: 기준 P13+DG(cv3_p13 저장 예측), 판정 v2 fold2·3 → {raw}, 최종 {final}. A {st['A']:+.3f}M, R {st['R'] * 100:+.3f}%, "
            f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, R_S1 {st['R_set']['S1'] * 100:+.3f}%, R_S2 {st['R_set']['S2'] * 100:+.3f}%, "
            f"가드 위반 {','.join(bad) if bad else '없음'}. ΔW(fold2/fold3) S1 " + "/".join(f"{dws['S1'][f] / M_:+.3f}" for f in JUDGE)
            + ", S2 " + "/".join(f"{dws['S2'][f] / M_:+.3f}" for f in JUDGE)
            + f". 참고(판정에 안 씀) fold3 2025-01~05 두 세트 평균 {ref_mean / M_:+.3f}M, 단독+DG 4칸 평균 학생h − 학생m {solo_h:+.3f}M, "
            "한낮 오차 상관 평균 " + ", ".join(f"{k} {v:.3f}" for k, v in corr_m.items()) + f", 분산 효과 평균 {spread_v:+.3f}M"
            + (f", {mix_txt}" if mix_txt else "") + (f", {tm_txt}" if tm_txt else "") + (f", {det_txt}" if det_txt else "")
            + ", 정답 도달·모델 설정 확인 13회 통과. "
            f"[P16-SUB]·[SUB-1106](A는 로컬 기준 P13+DG) 남은 제출 {rem}회 → 기준 {('없음' if thr is None else f'A ≤ {thr}M')}, 생성 조건 {'충족' if sg else '불충족'}"
            + (" → 사용자 사전 승인으로 제출 파일 생성·점검(제출은 안 함)" if sg else ", 제출 파일 없음")
            + f". P15 결과·[P15-LB] 악화를 본 뒤의 설계. 규칙 CLAUDE.md [P16] 2026-11-08 21:46 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO, memo, "NA", "NA", "NA", "NA")])
    print(f"\nexperiment_log에 cv3p16 행 {len(names)}개와 {MEMO} 추가", flush=True)


# ---------------------------------------------------------------- 실행
def run(a) -> None:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    if a.check_only:
        check_rule()
        print(f"남은 제출 {remaining_submissions()}회 → [SUB-1106] A 기준 {sub_threshold(remaining_submissions())}M")
        return
    par = dg_params(sites, cap)
    if a.report_only:
        report2(par, mirror, cap, smp, smp_df, log, a.log)
        return
    if not a.no_other_training:
        sys.exit("[사전 확인 실패] --no-other-training 없음: 다른 세션의 학습이 없음을 먼저 확인한다")
    F, gen_raw, cfg = precheck(sites, cap, mirror, smp, smp_df, log, par)
    stop = start_watchdog(check=power_ok, note=False)
    for s, f in CELLS:
        train_student_cell(cfg, F, gen_raw, sites, smp, s, f, a.resume)
        check_y(F, "orig")
    stop.set()
    del F
    gc.collect()
    done("4칸 학습 (학생h 12회, 결정성 확인 1회)")
    report2(par, mirror, cap, smp, smp_df, log, False)
    done("판정 v2 보고")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="사전 확인 → 4칸 학습 → 판정 v2 보고 (기록 없음)")
    ap.add_argument("--report-only", action="store_true", help="저장본으로 판정 v2 보고")
    ap.add_argument("--log", action="store_true", help="--report-only와 함께: experiment_log 기록")
    ap.add_argument("--no-other-training", action="store_true", help="다른 세션의 학습이 없음을 확인했다는 표시 (학습할 때 필수)")
    ap.add_argument("--resume", action="store_true", help="저장된 시드는 읽어서 쓰고 남은 것만 학습")
    ap.add_argument("--check-only", action="store_true", help="규칙 문구·고정값·버전만 확인 (학습 없음)")
    a = ap.parse_args()
    if sum([a.run, a.report_only, a.check_only]) != 1:
        ap.error("--run, --report-only, --check-only 중 하나만")
    if a.log and not a.report_only:
        ap.error("--log는 --report-only와 함께만")
    if a.check_only:
        run(a)
        print("검사 통과")
        return
    sys.stdout = Tee(sys.__stdout__, open(RUNLOG, "a", encoding="utf-8"))
    print(f"\n===== cv3_p16 시작 {datetime.datetime.now():%Y-%m-%d %H:%M:%S} | 인자 {vars(a)} =====", flush=True)
    status("시작 (" + ("학습" if a.run else "보고") + (", 이어서" if a.resume else "") + (", 기록" if a.log else "") + ")")
    try:
        run(a)
    except SystemExit as e:
        if e.code not in (None, 0):
            status(f"중단: {e.code}")
        print(f"\n종료: {e.code}", flush=True)
        raise
    except BaseException as e:
        status(f"오류: {type(e).__name__}: {e}")
        traceback.print_exc()
        raise
    status("끝")


if __name__ == "__main__":
    main()
