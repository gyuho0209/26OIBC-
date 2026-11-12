"""[P22-SUB] P22 제출 파일(DG 전 e4csfxgrdcmew5_mirror) 생성과 점검. 규칙: CLAUDE.md [P22-SUB] (2026-11-11 16:25 고정, 커밋 9422267),
설계 docs/PLAN_p22_20261111.md 8장. [SUB-1106] 생성 조건 충족 + 사용자 사전 승인(2026-11-11, 결과 전) 뒤 실행. 제출은 하지 않는다.

    python src/make_p22_submission.py --no-other-training                 # e4csfxgrdcmew5_mirror (DG 전) 생성
    python src/make_p22_submission.py --no-other-training --resume        # 저장된 시드는 읽어서 쓰고 남은 것만 학습 (사전 확인은 다시 함)
    python src/make_p22_submission.py --no-other-training --check-only    # 사전 확인까지만 (학습·파일 생성 없음)
    python src/make_dg_submission.py --src e4csfxgrdcmew5_mirror --name e4csfxgrdcmew5_mirror_dg   # 그다음 [DG-final]
    python src/make_p22_submission.py --check e4csfxgrdcmew5_mirror_dg    # [P22-SUB] 점검 (읽기 전용)

계산 (PLAN 8장 1~5, 비율·라운드·반복 수·시드·열 정의·황혼 규칙은 고정이고 인자로 바꿀 수 없다):
  1. 학생e 시드 7·42·123·2024·31337 발전소별 중앙값: make_p13_submission·make_p20_submission의 학생 경로(train_final G2 경로, config/csfxg2_cfg.json,
     train_frames(ts ≤ TRAIN_END), test_frames, fx_cfg, 학습 행 = exclude 아님, pipeline.train_predict, 1800라운드) + 두 열(165열).
     학습 정답 = data/processed/p8_teacher_oof_final_e4csfxgrdc5_mirror.parquet 그대로(파일 SHA256·ŷ_T 바이트 해시 확인, 교사는 다시 학습하지 않는다).
  2. CatBooste 같은 시드 5개 발전소별 중앙값: P13 CatBoostm 경로(cv3_p3.CB_PARAMS에서 iterations 2400) + 두 열. 정답은 실적.
  3. 발전소 예측 = 0.5 × 1 + 0.5 × 2 (cv3_p3.blend).
  4. [P21] 황혼 행 채우기: make_p21_submission과 같은 함수(cv3_p21.stat_rows·stat_table·cond·cell_bin·lookup), 통계 = 원본 생성량 ts ≤ TRAIN_END,
     저녁 + 아침(P21 판정 memo의 아침 포함 여부), 대상 = 고도 조건 + 발전소 예측 0. 통계 표 CSV가 outputs/p21_stats_final.csv와 바이트까지 같아야 한다
     (SHA256 A74900C5…F5FC).
  5. DG 전 묶음 = (학생e 묶음 합, CatBooste 묶음 합의 50:50, make_p3_submission.group_forecast·blend_forecast) + 바꾼 황혼 행 값의 묶음 합.
     구성은 e4csfxgrdc5_mirror_dg composition(SHA256 CE8A2F44…) 그대로(mirror). 그 뒤 make_dg_submission으로 [DG-final]의 s·t̄.
두 열: cv3_p22.attach_ce(= cams_features.add_p22_to_cfg)로 학습(TRAIN_END 이전)·평가 프레임에 붙인다. 안에서 결측 위치 = 설계(학습·평가)를 확인한다.
  받아 둔 저장본 data/external/cams/(manifest SHA256 = cams_features.CAMS_MANIFEST_SHA256, src/fetch_cams.py로 받음)만 읽고 다시 받지 않는다.
  원천 시각 −1020분(D−1 07:00 KST), 원천 종류 external_cams.
학습마다 확인 (cv3_p22.train_one): 끝 두 열 = cams_kt·cams_tcc, 학생e Booster 설정 = LGB_PARAMS(seed만 다름)·나무 1800개, CatBooste 실제 설정 = P3 설정
  (iterations 2400·random_seed만 다름). 시드 메타에 165열 피처 해시·두 열 값 해시(학습·평가)를 기록한다. 결정성은 실험(cv3_p22)의 fold2·S1 시드 2024 2회 학습으로 확인했다.
피처 생성 시각: src/cv3_p22.py·src/cams_features.py·src/cv3_p8.py 머리말과 같다. 학습은 TRAIN_END 이전 실적과 train SMP만 쓴다. 평가 구간 실적·SMP·실측은 읽지 않는다.
--no-other-training: 다른 세션의 학습이 없음을 세션 목록과 실행 중인 python 프로세스로 확인했다는 표시. 없으면 학습하지 않는다.
학습 중: 15초마다 전원을 확인하고, 배터리로 확인되면 종료 코드 3으로 끝낸다. 끝난 저장본은 남는다 (--resume).
출력: outputs/submissions/e4csfxgrdcmew5_mirror/{forecast.csv, composition.csv},
  data/processed/test_pred_{dse,cbe}_e4csfxgrdcme5_mirror_seed<시드>.parquet·.json,
  data/processed/test_pred_sites_e4csfxgrdcme5_mirror.parquet(P21 전: kwh_st·kwh_cb), data/processed/test_pred_sites_e4csfxgrdcmew5_mirror.parquet(kwh_st·kwh_cb·kwh_p22·changed),
  outputs/p22_p21_stats_final.csv, outputs/p22_final_meta.json, outputs/p22_final_times.csv, outputs/availability_report_e4csfxgrdcme5_mirror.csv,
  outputs/submission_log.csv 한 줄 ("생성만(미제출)", cfg에 "blend": "P22").
"""
from __future__ import annotations
import argparse, csv, datetime, json, os, subprocess, sys, tempfile, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import cams_features as CF
from validate import OUTD, aggregate
from scoring import settle
from validators import save_submission, print_result
from check_submission import check
from check_availability import availability
from cv3 import FOLDS, E4, model_fold
from cv3_seedsets import fmt
from cv3_blend_seedsets import on_ac_power, power_str
from cv3_fx import REPRO_LOG, REPRO_REF_M, append_csv, start_watchdog
from make_p3_submission import group_forecast, blend_forecast, file_upper_sha
from make_p2_submission import ts_text
import make_p21_submission as MP21
import cv3_p3 as C3
import cv3_p8 as Q8
import cv3_p21 as N21
import cv3_p22 as N22
import train_final as TF

MODEL_NAME = "e4csfxgrdcme5_mirror"               # 모델 몫(P21 전)의 이름: 시드 파일·발전소별 예측
NAME = "e4csfxgrdcmew5_mirror"                    # [P22-SUB] DG 전 제출 파일 (P21 적용)
DG_NAME = "e4csfxgrdcmew5_mirror_dg"
P8_NAME = "e4csfxgrdc5_mirror"                    # 교사 OOF를 만든 P8 파일
TEACHER_FILE = f"{P.PROC}/p8_teacher_oof_final_{P8_NAME}.parquet"
TEACHER_SHA256 = "90AA9C07C8B01807972BC56A47E46EC3389771CB0BBFBDE8A93A2E23EF34F283"
TEACHER_Y_SHA = "990b5f00c5a7fb44e09bd48ed982700a8b70b5d1d81fff6c6966d3b2bc3b67f4"
COMP_SRC = "e4csfxgrdc5_mirror_dg"
COMP_SHA256 = "CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE"
P21_STATS = os.path.join(P.ROOT, "outputs", "p21_stats_final.csv")
P21_STATS_SHA = "A74900C52D67FB1DD5201E9BF2F2B1D8E5AEE09A5629A9DAE3BFC8429662F5FC"
REF_DG = "e4csfxgrdcmw5_mirror_dg"                # 12회차 (리더보드 최고점, [P22-SUB] 연간 합계·차이 크기 기준)
REF_DG_SHA = "A578EB21FFFB6DAD3C17F7EED5F693980B9765BDD222FFF8308C9B203A7188B2"
REF_MWH = 60091.7
TOL = 0.03
PEAK_HOURS = (11, 12, 13, 14)
NIGHT0 = (22, 23, 0, 1, 2, 3, 4, 5)               # 합계 0이어야 하는 ts 시 (ts 21은 따로 보고)
SEEDS = [7, 42, 123, 2024, 31337]
TEACHER_SEED = 7
BEFORE = TF.TRAIN_END + pd.Timedelta(hours=1)
SUB = os.path.join(P.ROOT, "outputs", "submissions")
LOG = os.path.join(P.ROOT, "outputs", "submission_log.csv")
TIMES = os.path.join(P.ROOT, "outputs", "p22_final_times.csv")
STATS_OUT = os.path.join(P.ROOT, "outputs", "p22_p21_stats_final.csv")
META_OUT = os.path.join(P.ROOT, "outputs", "p22_final_meta.json")
SITES_PRE = f"{P.PROC}/test_pred_sites_{MODEL_NAME}.parquet"
SITES_OUT = f"{P.PROC}/test_pred_sites_{NAME}.parquet"
CFG = os.path.join(P.ROOT, "config", "csfxg2_cfg.json")
CDSAPI_VER = "0.7.7"                               # 받기 단계 전용 패키지 (PLAN 9장, requirements.txt 밖)


def st_seed_file(seed: int) -> str:
    return f"{P.PROC}/test_pred_dse_{MODEL_NAME}_seed{seed}.parquet"


def cb_seed_file(seed: int) -> str:
    return f"{P.PROC}/test_pred_cbe_{MODEL_NAME}_seed{seed}.parquet"


def precheck_files(resume: bool, check_only: bool = False) -> str | None:
    """데이터를 읽기 전에 멈출 이유. --check-only는 파일을 만들지 않으므로 출력이 이미 있어도 사전 확인을 한다."""
    if check_only:
        return None
    for p in (os.path.join(SUB, NAME), os.path.join(SUB, DG_NAME), SITES_PRE, SITES_OUT, META_OUT, STATS_OUT):
        if os.path.exists(p):
            return f"출력이 이미 있음 (덮어쓰지 않음): {p}"
    saved = [p for sd in SEEDS for p in (st_seed_file(sd), cb_seed_file(sd)) if os.path.exists(p)]
    if saved and not resume:
        return f"저장본이 이미 있음 (덮어쓰지 않음, 이어서 하려면 --resume): {saved}"
    return None


def seed_now(kind: str, spec_cfg: dict, feats: list[str], extra: dict | None = None) -> dict:
    base = {"model": "학생e (train_final G2 경로 + cams_kt·cams_tcc, 정답 = 교사 OOF)" if kind == "lgb" else "CatBooste (make_p13_submission 경로 + cams_kt·cams_tcc)",
            "cfg": spec_cfg, "n_feats": len(feats), "feats_sha": C3.feats_sha(feats), "rule_commit": N22.RULE_COMMIT, "availability_ok": True,
            "cams_manifest": CF.CAMS_MANIFEST_SHA256, "cams_src_min": CF.P22_SRC_MIN}
    if kind == "lgb":
        base.update({"n_rounds": N22.LGB_ROUNDS})
    else:
        base.update({"catboost": C3.PINS["catboost"], "params": {**C3.CB_PARAMS, "iterations": N22.CB_ITERS}})
    return {**base, **(extra or {})}


def run_seeds(kind: str, cfg_t: dict, TR: dict, PR: dict, base: pd.DataFrame, mask: np.ndarray, smp: pd.Series, now: dict) -> dict | None:
    """시드 5개 학습(또는 저장본) → {시드: 예측}. 피처·모델 설정이 규칙과 다르거나 저장본 설정이 다르면 None."""
    preds = {}
    lab = "학생e" if kind == "lgb" else "CatBooste"
    for i, sd in enumerate(SEEDS):
        p_ = st_seed_file(sd) if kind == "lgb" else cb_seed_file(sd)
        col = f"kwh_{sd}"
        if os.path.exists(p_):
            with open(C3.meta_path(p_), encoding="utf-8") as fh:
                saved = json.load(fh)
            x = pd.read_parquet(p_)
            if {k: saved.get(k) for k in now} != now or saved.get("settings_ok") is not True or not x[["site_id", "ts"]].equals(base[["site_id", "ts"]]):
                print(f"[중단] {lab} 시드 {sd} 저장본 설정·행이 현재와 다름")
                return None
            preds[sd] = x[col].to_numpy(dtype="float64")
            print(f"  {lab} 시드 {sd}: 저장본 사용", flush=True)
            continue
        N22.check_y(TR, kind == "lgb")               # 학생e는 교사 OOF 정답, CatBooste는 원래 실적이어야 한다 (어긋나면 sys.exit)
        if N22.ck_sha(TR[17]) != now["cams_sha"] or N22.ck_sha(PR[17]) != now["cams_eval_sha"]:
            print("[중단] 학습·평가 프레임의 CAMS 두 열이 사전 확인 값이 아님")
            return None
        tw, p0 = time.time(), power_str()
        print(f"  학습 시작: {lab} 시드 {sd} ({i + 1}/{len(SEEDS)}) | {datetime.datetime.now():%H:%M:%S} | {p0}", flush=True)
        c = {**cfg_t, "n_rounds": N22.LGB_ROUNDS} if kind == "lgb" else cfg_t
        try:
            p_full, m, feats_m, t_fit, imp = N22.train_one(kind, c, TR, PR, mask, smp, sd)
        except ValueError as e:
            print(f"[중단] {lab} 시드 {sd}: {e}")
            return None
        if len(feats_m) != N22.N_T or C3.feats_sha(feats_m) != N22.FEATS_SHA_T:
            print("[중단] 학습 피처가 165열 규칙 값과 다름")
            return None
        del m
        base[["site_id", "ts"]].assign(**{col: p_full}).to_parquet(p_, index=False)
        t = time.time() - tw
        with open(C3.meta_path(p_), "w", encoding="utf-8") as fh:
            json.dump({**now, "seed": sd, "t_sec": round(t, 1), "fit_sec": round(t_fit, 1), "settings_ok": True, "cams_importance": imp},
                      fh, ensure_ascii=False, indent=1, default=str)
        append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "model": lab, "seed": sd,
                           "train_rows": int(mask.sum()), "pred_rows": len(p_full), "fit_sec": round(t_fit, 1), "t_sec": round(t, 1),
                           "kt_share": imp["cams_kt"]["share"], "kt_rank": imp["cams_kt"]["rank"],
                           "tcc_share": imp["cams_tcc"]["share"], "tcc_rank": imp["cams_tcc"]["rank"], "power_start": p0, "power_end": power_str()})
        print(f"[단계 완료] {lab} 시드 {sd} 저장 ({i + 1}/{len(SEEDS)}): 학습+예측 {fmt(t)} (학습 {fmt(t_fit)}), 모델 설정 확인 통과, 165열 해시 기록, "
              f"중요도 cams_kt {imp['cams_kt']['share']:.4f}·{imp['cams_kt']['rank']}/{imp['cams_kt']['n']}, "
              f"cams_tcc {imp['cams_tcc']['share']:.4f}·{imp['cams_tcc']['rank']}/{imp['cams_tcc']['n']}", flush=True)
        preds[sd] = p_full
    return preds


def twilight_fill(base: pd.DataFrame, kst: np.ndarray, kcb: np.ndarray, comp: pd.Series, sites: pd.DataFrame, smp: pd.Series,
                  inc: bool) -> tuple[np.ndarray, np.ndarray, dict]:
    """[P21] 같은 규칙: 발전소 결합값이 0인 저녁·아침 황혼 행을 ts ≤ TRAIN_END 원본 생성량 통계로 채운다. 반환 (새 발전소 값, 바뀐 행, 메타)."""
    cap = sites.set_index("site_id").capacity_kw
    latlon = sites.set_index("site_id")[["lat", "lon"]]
    kinds = ("eve", "morn") if inc else ("eve",)
    gen = Q8.gen_raw_cache()
    site = C3.blend(kst, kcb)
    if (site < 0).any():
        sys.exit("[중단] 발전소 결합값에 음수")
    e0, e1 = N21.elev(base.ts, base.site_id, latlon, 0), N21.elev(base.ts, base.site_id, latlon, 1)
    mon = pd.DatetimeIndex(base.ts).month.to_numpy()
    capr = base.site_id.map(cap).to_numpy(dtype="float64")
    new = site.copy()
    changed = np.zeros(len(site), dtype=bool)
    tabs, meta = [], {"kinds": list(kinds), "train_end": str(TF.TRAIN_END), "kind": {}}
    for k in kinds:
        rows = N21.stat_rows(gen, TF.TRAIN_END, k, latlon, inclusive=True)
        stats, tab = N21.stat_table(rows, smp, cap)
        tabs.append(tab.assign(kind=k, stat_rows_total=len(rows)))
        c = N21.cond(k, e0, e1)
        tg = c & (site == 0)
        if not ((kst[tg] == 0).all() and (kcb[tg] == 0).all()):
            sys.exit(f"[중단] {N21.KIND_KO[k]} 대상 행에서 학생e·CatBooste가 둘 다 0이 아님")
        if (tg & changed).any():
            sys.exit("[중단] 저녁·아침 대상 행이 겹침")
        u = np.full(len(site), np.nan)
        idx = np.flatnonzero(tg)
        u[idx] = N21.lookup(stats, mon[idx], N21.cell_bin(k, e0, e1)[idx])
        okk = tg & np.isfinite(u)
        val = u * capr
        if (val[okk] < 0).any() or not np.isfinite(val[okk]).all():
            sys.exit("[중단] 새 값이 음수이거나 유한하지 않음")
        new[okk] = val[okk]
        changed |= okk
        meta["kind"][k] = {"stat_rows": int(len(rows)), "cells": int(len(stats)), "cond_rows": int(c.sum()), "cond_nonzero_pred": int((c & (site != 0)).sum()),
                           "target_rows": int(tg.sum()), "changed_rows": int(okk.sum()), "no_stat_rows": int((tg & ~okk).sum()),
                           "no_stat_share": float((tg & ~okk).sum() / max(tg.sum(), 1)), "kwh_added": float(val[okk].sum())}
        print(f"[단계 완료] 황혼 {N21.KIND_KO[k]}: 통계 행 {len(rows):,}·칸 {len(stats)}, 평가 대상 {int(tg.sum()):,}행(조건 중 예측이 0이 아닌 행 "
              f"{int((c & (site != 0)).sum()):,}), 바꾼 행 {int(okk.sum()):,}, 통계 없음 {meta['kind'][k]['no_stat_share']:.2%}, 새 값 합 {val[okk].sum():,.1f} kWh", flush=True)
    if not np.array_equal(new[~changed], site[~changed]):
        sys.exit("[중단] 바뀐 행 밖의 발전소 값이 달라짐")
    pd.concat(tabs, ignore_index=True)[["kind", "m", "b", "n_rows", "w_sum", "value", "stat_rows_total"]].to_csv(STATS_OUT, index=False, encoding="utf-8-sig")
    got = N21.file_sha(STATS_OUT)
    if got != P21_STATS_SHA or N21.file_sha(P21_STATS) != P21_STATS_SHA:
        sys.exit(f"[중단] 황혼 통계 표가 P21 제출용 표와 다름: {got}")
    meta["stats_csv_sha"] = got
    print(f"[단계 완료] 황혼 통계 표 = outputs/p21_stats_final.csv (SHA256 {got[:16]}…, 바이트 같음)", flush=True)
    return new, changed, meta


def bundle_with_fill(base: pd.DataFrame, kst: np.ndarray, kcb: np.ndarray, new: np.ndarray, changed: np.ndarray, comp: pd.Series) -> tuple[pd.DataFrame, int, float]:
    """DG 전 묶음 = 50:50 묶음 합(make_p13·make_p21과 같은 함수) + 바꾼 행 값의 (묶음, ts) 합. 발전소 합으로 다시 낸 묶음과 1e-6 kWh 이내."""
    out0 = blend_forecast(group_forecast(base, kst, comp), group_forecast(base, kcb, comp)).reset_index(drop=True)
    ad = pd.DataFrame({"group": base.site_id.map(comp).to_numpy()[changed], "ts": base.ts.to_numpy()[changed], "add": new[changed]})
    ad = ad.groupby(["group", "ts"], as_index=False)["add"].sum()
    ad["ts"] = ts_text(ad.ts)
    m = out0[["group", "ts"]].merge(ad, on=["group", "ts"], how="left", validate="one_to_one")
    if not m[["group", "ts"]].equals(out0[["group", "ts"]]):
        sys.exit("[중단] 묶음 행 순서가 바뀜")
    if m["add"].notna().sum() != len(ad):
        sys.exit("[중단] 더할 값의 묶음·시각을 묶음 예측에서 찾지 못함")
    out = out0.copy()
    has = m["add"].notna().to_numpy()
    fk = out.forecast_kwh.to_numpy(dtype="float64").copy()
    fk[has] = fk[has] + m["add"].to_numpy(dtype="float64")[has]
    out["forecast_kwh"] = fk
    if not np.array_equal(out.forecast_kwh.to_numpy()[~has], out0.forecast_kwh.to_numpy()[~has]):
        sys.exit("[중단] 바꾼 행이 없는 묶음·시각의 값이 달라짐")
    chk = group_forecast(base, new, comp)
    if not chk[["group", "ts"]].reset_index(drop=True).equals(out[["group", "ts"]]):
        sys.exit("[중단] 발전소 합 묶음의 행이 다름")
    d = np.abs(chk.forecast_kwh.to_numpy(dtype="float64") - out.forecast_kwh.to_numpy(dtype="float64"))
    if d.max() > 1e-6:
        sys.exit(f"[중단] 채운 뒤 묶음 ≠ 바꾼 뒤 발전소 값의 묶음 합 (최대 {d.max():.2e} kWh)")
    return out, int(has.sum()), float(d.max())


def build(a) -> int:
    if not a.no_other_training:
        print("[사전 확인 실패] --no-other-training 없음: 다른 세션의 학습이 없음을 먼저 확인한다")
        return 2
    why = precheck_files(a.resume, a.check_only)
    if why:
        print(f"[중단] {why}")
        return 2
    log_df = pd.read_csv(f"{OUTD}/experiment_log.csv")
    ok, txt = N22.gate_from_log(log_df)
    print(f"[P22-SUB] 생성 조건: {txt}", flush=True)
    if not ok and not a.check_only:
        print("[중단] [P22-SUB]·[SUB-1106] 생성 조건 불충족 → 만들지 않음")
        return 1
    ok21, inc, txt21 = MP21.decision(pd.read_csv(f"{OUTD}/experiment_log.csv", encoding="utf-8-sig"))
    if not ok21 or not inc:
        print(f"[중단] P21 판정 기록(생성 조건 충족·아침 포함)을 읽지 못함: {txt21[:120]}")
        return 1
    got_t, got_c = file_upper_sha(TEACHER_FILE), file_upper_sha(os.path.join(SUB, COMP_SRC, "composition.csv"))
    if got_c != COMP_SHA256 or got_t != TEACHER_SHA256 or N21.file_sha(P21_STATS) != P21_STATS_SHA:
        print(f"[중단] 입력 해시가 기록과 다름: 교사 OOF {got_t}, 구성 {got_c}, P21 통계 표 {N21.file_sha(P21_STATS)}")
        return 1
    print(f"[단계 완료] 입력 해시 확인: 교사 OOF {got_t[:16]}…, 구성 {COMP_SHA256[:16]}…, P21 통계 표 {P21_STATS_SHA[:16]}…, P21 아침 포함 예", flush=True)
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    comp_df = pd.read_csv(os.path.join(SUB, COMP_SRC, "composition.csv"))
    comp = comp_df.set_index("site_id").group
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    if not comp.sort_index().equals(mirror.sort_index()):
        print("[사전 확인 실패] 입력 구성이 mirror와 다름")
        return 1
    N22.check_rule(need_store=True)                   # 규칙 문구·고정값·버전·CatBoost 설정·CAMS manifest 해시 기록
    N21.check_rule()
    N21.check_gen()                                   # 원본 생성량 SHA256 (황혼 통계)
    Q8.check_store()                                  # GFS manifest
    table = N22.check_cams_store()                    # CAMS manifest·받기 점검(접속 없음)·표 1,959일
    gate = TF.power_gate(on_ac_power())
    if gate == "멈춤" and not a.check_only:
        print(f"[중단] 전원 상태: {power_str()} → 학습하지 않음")
        return 3
    print(f"[단계 완료] 전원: {power_str()}", flush=True)
    print("  자체 테스트 실행 (src/selftest.py)", flush=True)
    r = subprocess.run([sys.executable, os.path.join(P.ROOT, "src", "selftest.py")], cwd=P.ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    last = [x for x in r.stdout.splitlines() if x.strip()][-1] if r.stdout.strip() else "(출력 없음)"
    if r.returncode != 0:
        print(f"[사전 확인 실패] selftest 종료 코드 {r.returncode}: {last}")
        return 1
    print(f"[단계 완료] selftest: {last}", flush=True)

    with open(CFG, encoding="utf-8") as fh:
        spec = json.load(fh)
    if "params" in spec["cfg"] or "n_rounds" in spec["cfg"] or spec["cfg"].get("gfs") != "G2":
        print("[사전 확인 실패] 제출 cfg에 params·n_rounds가 있거나 G2 cfg가 아님")
        return 1
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    t0 = time.time()
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen[gen.ts <= TF.TRAIN_END]
    TR = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
    mask = ~TR[17].exclude.to_numpy()
    print(f"[단계 완료] 학습 프레임 준비 {fmt(time.time() - t0)}, 학습 {mask.sum():,}행 ({gen.ts.min()} ~ {gen.ts.max()})", flush=True)
    gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
    gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
    fname, start, end = FOLDS[0]
    tf = time.time()
    W = settle(aggregate(model_fold(E4, TR, gen_raw, start, end, smp), mirror), smp_df)["W"]
    ref = float(log_df.loc[log_df.experiment == REPRO_LOG, "val_W"].iloc[-1])
    if abs(W - ref) >= 0.5 or round(ref / 1e6, 6) != REPRO_REF_M:
        print(f"[사전 확인 실패] E4 시드 42 fold1 재현 실패 (차이 {W - ref:+,.3f}원)")
        return 1
    print(f"[단계 완료] E4 시드 42 fold1 재현: {W / 1e6:.6f}M, 로그와 차이 {W - ref:+.3f}원 ({fmt(time.time() - tf)})", flush=True)
    del gen_raw

    t1 = time.time()
    base, PR = TF.test_frames(sites)
    cfg = TF.fx_cfg(spec["cfg"], TR, PR, sites)
    try:
        Q8.student_cfg(cfg)                          # G2 163열 해시, 교사 플래그·실측 열 없음
    except ValueError as e:
        print(f"[사전 확인 실패] cfg: {e}")
        return 1
    Q8.frames_clean(TR)
    Q8.frames_clean(PR)
    print(f"[단계 완료] G2 열 생성·결측 위치 확인 {fmt(time.time() - t1)}, G2 163열 해시 일치, 학습·추론 프레임에 실측 열 없음", flush=True)
    if PR[17].ts.min() < BEFORE or TR[17].ts.max() >= BEFORE:
        print(f"[사전 확인 실패] 학습·평가 시각 경계가 설계와 다름: 학습 최대 {TR[17].ts.max()}, 평가 최소 {PR[17].ts.min()}")
        return 1
    x = pd.read_parquet(TEACHER_FILE)
    x["ts"] = x.ts.dt.as_unit("us")
    with open(C3.meta_path(TEACHER_FILE), encoding="utf-8") as fh:
        tmeta = json.load(fh)
    yT = x.y_teacher.to_numpy(dtype="float32")
    want = {"seed": TEACHER_SEED, "rule_commit": Q8.RULE_COMMIT, "before": str(BEFORE), "n_rows": int(len(TR[17])), "feats_sha_student": C3.FEATS_SHA,
            "y_teacher_sha": TEACHER_Y_SHA}
    if ({k: tmeta.get(k) for k in want} != want or Q8.arr_sha(yT) != TEACHER_Y_SHA
            or not (x.site_id.equals(TR[17].site_id) and x.ts.equals(TR[17].ts))):
        print("[사전 확인 실패] 교사 OOF 저장본의 설정·행·값이 현재 학습 프레임과 다름")
        return 1
    print(f"[단계 완료] 교사 OOF 저장본: 행 {len(yT):,} = 학습 프레임 행, ŷ_T 바이트 해시 {TEACHER_Y_SHA[:16]}… (교사 시드 {TEACHER_SEED}, 다시 학습하지 않음)", flush=True)
    del x

    y_orig_sha = Q8.arr_sha(TR[17].y.to_numpy(dtype="float32"))
    N22.Y0_SHA[0] = y_orig_sha
    t2 = time.time()
    try:
        cfg_t = N22.attach_ce(cfg, TR, PR, table)      # cams_features.add_p22_to_cfg. 안에서 결측 위치 = 설계 (학습·평가 프레임)
        feats_t = N22.check_feats_t(cfg_t, cfg)
    except (AssertionError, ValueError) as e:
        print(f"[사전 확인 실패] CAMS 열: {e}")
        return 1
    ck_tr, ck_te = N22.ck_sha(TR[17]), N22.ck_sha(PR[17])
    nan_tr = {c: round(float(TR[17][c].isna().mean()), 6) for c in N22.COLS}
    nan_te = {c: round(float(PR[17][c].isna().mean()), 6) for c in N22.COLS}
    print(f"[단계 완료] CAMS 두 열: 결측 위치 = 설계(학습·평가, cams_features.expected_nan), 결측률 학습 {nan_tr}·평가 {nan_te}, "
          f"값 해시 학습 {ck_tr[:16]}…·평가 {ck_te[:16]}… ({fmt(time.time() - t2)})", flush=True)
    P.check_no_leak(feats_t, cfg_t, TR, PR, where="P22 제출")
    N22.leak_negative(feats_t, cfg_t, TR, PR)
    print(f"[단계 완료] 누출 검사 통과 (기준 전일 17:00, 165열, CAMS 열 원천 {CF.P22_SRC_MIN}분·external_cams), 원천 −419분 시험 cfg는 열마다 실패", flush=True)
    av_dir = tempfile.gettempdir() if a.check_only else os.path.join(P.ROOT, "outputs")
    av_path = os.path.join(av_dir, f"availability_report_{MODEL_NAME}.csv")
    res = availability(cfg_t, TR, PR, mask, out=av_path)
    print_result(res, "평가 구간 가용성 검사 (165열)")
    if not res.ok or res.warnings:
        print("[중단] 평가 구간 가용성 실패 또는 경고 → 학습하지 않음")
        return 1
    print(f"[단계 완료] 평가 구간 가용성 검사 통과: 실패 없음, 경고 없음 | 시드 {SEEDS}", flush=True)
    if a.check_only:
        print("[--check-only] 사전 확인 통과, 학습하지 않고 끝낸다", flush=True)
        return 0

    def power_ok() -> bool:
        ok_ = TF.power_gate(on_ac_power()) != "멈춤"
        if not ok_:
            print(f"\n[중단] 학습 중 전원 끊김 ({power_str()}) → 종료. 끝난 저장본은 남음, --resume으로 이어서 가능", flush=True)
        return ok_
    stop = start_watchdog(check=power_ok, note=False)
    y0 = Q8.set_student_y(TR, np.ones(len(TR[17]), dtype=bool), yT)
    trm = ~TR[17].exclude.to_numpy()
    if not np.array_equal(TR[17].y.to_numpy(dtype="float32")[trm], yT[trm]):
        print("[중단] 학생 학습 행의 y가 교사 OOF와 다름")
        return 1
    print(f"[단계 완료] 학생e 정답 교체: 학습 {int(trm.sum()):,}행의 y ← 교사 OOF ŷ_T", flush=True)
    common = {"cams_sha": ck_tr, "cams_eval_sha": ck_te, "ce_nan_ok": True, "cams_nan_eval": nan_te}
    try:
        st_preds = run_seeds("lgb", cfg_t, TR, PR, base, mask, smp,
                             seed_now("lgb", spec["cfg"], feats_t, {**common, "teacher_y_sha": TEACHER_Y_SHA, "teacher_seed": TEACHER_SEED}))
    finally:
        TR[17]["y"] = y0
    if st_preds is None:
        return 1
    if Q8.arr_sha(TR[17].y.to_numpy(dtype="float32")) != y_orig_sha:
        print("[중단] 학생e 학습 뒤 원래 정답으로 돌아오지 않음")
        return 1
    cb_preds = run_seeds("cb", cfg_t, TR, PR, base, mask, smp, seed_now("cb", spec["cfg"], feats_t, common))
    if cb_preds is None:
        return 1
    stop.set()
    kst = np.median(np.vstack([st_preds[sd] for sd in SEEDS]), axis=0)
    kcb = np.median(np.vstack([cb_preds[sd] for sd in SEEDS]), axis=0)
    base[["site_id", "ts"]].assign(kwh_st=kst, kwh_cb=kcb).to_parquet(SITES_PRE, index=False)
    print(f"연간 합계 (MWh, P21·DG 전): 학생e {kst.sum() / 1000:,.1f}, CatBooste {kcb.sum() / 1000:,.1f}, 결합 {C3.blend(kst, kcb).sum() / 1000:,.1f}", flush=True)

    new, changed, meta = twilight_fill(base, kst, kcb, comp, sites, smp, inc)
    out, n_bundle, dmax = bundle_with_fill(base, kst, kcb, new, changed, comp)
    base[["site_id", "ts"]].assign(kwh_st=kst, kwh_cb=kcb, kwh_p22=new, changed=changed).to_parquet(SITES_OUT, index=False)
    meta.update({"rule_commit": N22.RULE_COMMIT, "p21_rule_commit": N21.RULE_COMMIT, "changed_rows": int(changed.sum()), "kwh_added": float(new[changed].sum()),
                 "bundle_rows_changed": n_bundle, "max_abs_diff_site_sum_kwh": dmax, "teacher_sha": TEACHER_SHA256, "teacher_y_sha": TEACHER_Y_SHA,
                 "comp_sha": COMP_SHA256, "cams_manifest": CF.CAMS_MANIFEST_SHA256, "gen_sha": N21.GEN_SHA, "feats_sha": N22.FEATS_SHA_T,
                 "cams_sha": ck_tr, "cams_eval_sha": ck_te, "cams_nan_train": nan_tr, "cams_nan_eval": nan_te, "ce_nan_ok": True, "availability_ok": True,
                 "seeds": SEEDS, "sites_pre_sha": N21.file_sha(SITES_PRE), "sites_out_sha": N21.file_sha(SITES_OUT)})
    dst = os.path.join(SUB, NAME)
    r_ = save_submission(dst, out, comp_df, sites)
    rc = 0 if r_.ok and not check(dst) else 1
    meta["forecast_sha"] = N21.file_sha(os.path.join(dst, "forecast.csv")) if r_.ok else None
    with open(META_OUT, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    cfg_log = {**spec["cfg"], "blend": "P22"}
    with open(LOG, "a", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerow([datetime.date.today().isoformat(), f"outputs/submissions/{NAME}/",
                                 f"[P22] {C3.BLEND_WEIGHT} × 학생e(G2 163열 + cams_kt·cams_tcc, {N22.LGB_ROUNDS}라운드, 정답 = 교사 OOF {P8_NAME} 저장본, 시드 {SEEDS} 중앙값) + "
                                 f"{1 - C3.BLEND_WEIGHT} × CatBooste(P3 설정, {N22.CB_ITERS}회, 165열, 시드 {SEEDS} 중앙값) + [P21] 황혼 행 채우기(저녁+아침, 바꾼 행 "
                                 f"{int(changed.sum()):,}·{new[changed].sum():,.1f} kWh) | CAMS = ADS cams-global-atmospheric-composition-forecasts(CC-BY-4.0) D−2 12 UTC, "
                                 f"manifest {CF.CAMS_MANIFEST_SHA256[:16]}…, 원천 −1020분 | cfg={json.dumps(cfg_log, ensure_ascii=False)} | "
                                 f"구성={COMP_SRC} composition 그대로 | 전체기간 재학습 | 생성만(미제출)", "NA", "통과" if rc == 0 else "실패"])
    print(f"{NAME}: 종료 코드 {rc}, forecast SHA256 {meta['forecast_sha']}, 발전소별 {meta['sites_out_sha'][:16]}…, 바꾼 황혼 행 {int(changed.sum()):,}", flush=True)
    return rc


def hour_table(path: str) -> pd.DataFrame:
    f = pd.read_csv(path, dtype={"ts": str})
    if list(f.columns) != ["group", "ts", "forecast_kwh"] or not f.ts.str.endswith("+09:00").all():
        sys.exit(f"[입력 오류] forecast 형식: {path}")
    return f.assign(hour=f.ts.str.slice(11, 13).astype(int))


def check_sub(target: str) -> int:
    """[P22-SUB] 점검 (PLAN 8장). 읽기 전용. 제출하지 않는다."""
    d = target if os.path.isdir(target) else os.path.join(SUB, target)
    pre = os.path.join(SUB, NAME)
    files = {k: os.path.join(d, f"{k}.csv") for k in ("forecast", "composition")}
    if not all(os.path.exists(p) for p in files.values()) or not all(os.path.exists(p) for p in (META_OUT, SITES_OUT, SITES_PRE)):
        print(f"[입력 오류] 제출 파일·메타·발전소별 예측 없음: {d}")
        return 2
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    meta = json.load(open(META_OUT, encoding="utf-8"))
    res = []
    r1 = subprocess.run([sys.executable, os.path.join(P.ROOT, "src", "check_submission.py"), d], cwd=P.ROOT, env=env, capture_output=True)
    res.append(("1) check_submission 종료 코드 0", r1.returncode == 0, f"종료 코드 {r1.returncode}"))
    r2 = subprocess.run([sys.executable, os.path.join(P.ROOT, "tools", "official_validator.py"), "--composition", files["composition"],
                         "--forecast", files["forecast"], "--data", os.path.join(P.ROOT, "data", "raw")], cwd=P.ROOT, env=env, capture_output=True)
    res.append(("2) official_validator 종료 코드 0", r2.returncode == 0, f"종료 코드 {r2.returncode}"))
    t_ok = file_upper_sha(TEACHER_FILE) == TEACHER_SHA256 and meta.get("teacher_y_sha") == TEACHER_Y_SHA
    res.append(("3) 교사 OOF 해시 2개", t_ok, f"파일 {TEACHER_SHA256[:16]}…, ŷ_T {TEACHER_Y_SHA[:16]}…"))
    c_ok = N21.file_sha(files["composition"]) == COMP_SHA256 and N21.file_sha(os.path.join(pre, "composition.csv")) == COMP_SHA256
    res.append(("4) 구성 해시", c_ok, f"{COMP_SHA256[:16]}… (DG 전·DG 뒤)"))
    m_ok = CF.manifest_sha() == CF.CAMS_MANIFEST_SHA256 and meta.get("cams_manifest") == CF.CAMS_MANIFEST_SHA256
    res.append(("5) CAMS manifest 해시", m_ok, f"{CF.CAMS_MANIFEST_SHA256[:16]}…"))
    # 시드 메타 10개: 165열 해시·모델 설정 확인·가용성·두 열 결측 위치·값 해시
    bad, kst_l, kcb_l = [], [], []
    for sd in SEEDS:
        for kind, p_ in (("lgb", st_seed_file(sd)), ("cb", cb_seed_file(sd))):
            if not os.path.exists(p_):
                bad.append(f"{kind} {sd} 없음")
                continue
            sm = json.load(open(C3.meta_path(p_), encoding="utf-8"))
            ok_ = (sm.get("feats_sha") == N22.FEATS_SHA_T and sm.get("n_feats") == N22.N_T and sm.get("settings_ok") is True and sm.get("availability_ok") is True
                   and sm.get("ce_nan_ok") is True and sm.get("rule_commit") == N22.RULE_COMMIT and sm.get("cams_manifest") == CF.CAMS_MANIFEST_SHA256
                   and sm.get("cams_sha") == meta.get("cams_sha") and sm.get("cams_eval_sha") == meta.get("cams_eval_sha")
                   and (sm.get("n_rounds") == N22.LGB_ROUNDS and sm.get("teacher_y_sha") == TEACHER_Y_SHA if kind == "lgb"
                        else sm.get("params", {}).get("iterations") == N22.CB_ITERS))
            if not ok_:
                bad.append(f"{kind} {sd} 메타")
            (kst_l if kind == "lgb" else kcb_l).append(pd.read_parquet(p_)[f"kwh_{sd}"].to_numpy(dtype="float64"))
    x = pd.read_parquet(SITES_OUT)
    med_ok = (not bad and np.array_equal(np.median(np.vstack(kst_l), axis=0), x.kwh_st.to_numpy(dtype="float64"))
              and np.array_equal(np.median(np.vstack(kcb_l), axis=0), x.kwh_cb.to_numpy(dtype="float64")))
    res.append(("6) 시드 메타 10개(165열 해시 = 규칙 값, 모델 설정 확인, 가용성 실패·경고 없음, 평가 구간 두 열 결측 위치 = 설계) + 중앙값 = 발전소별 예측",
                not bad and med_ok, f"문제 {bad}" if bad else f"모두 통과, 평가 구간 결측률 {meta.get('cams_nan_eval')}"))
    site = C3.blend(x.kwh_st.to_numpy(dtype="float64"), x.kwh_cb.to_numpy(dtype="float64"))
    ch = x.changed.to_numpy()
    s_ok = (np.array_equal(x.kwh_p22.to_numpy()[~ch], site[~ch]) and int(ch.sum()) == meta["changed_rows"]
            and N21.file_sha(STATS_OUT) == P21_STATS_SHA and N21.file_sha(pre + "/forecast.csv") == meta.get("forecast_sha"))
    res.append(("7) 황혼 행: 통계 표 = P21 제출용 표, 바뀐 행 밖 발전소 값 = 모델 결합값, DG 전 forecast 해시 = 생성 기록", s_ok,
                f"통계 표 {P21_STATS_SHA[:16]}…, 바꾼 행 {int(ch.sum()):,}"))
    ref_sha = N21.file_sha(os.path.join(SUB, REF_DG, "forecast.csv"))
    h = hour_table(files["forecast"])
    tot = h.forecast_kwh.sum() / 1000
    ref = hour_table(os.path.join(SUB, REF_DG, "forecast.csv")).forecast_kwh.sum() / 1000
    if ref_sha != REF_DG_SHA or round(ref, 1) != REF_MWH:
        print(f"[입력 오류] {REF_DG} 해시 {ref_sha[:16]}… 또는 합계 {ref:,.1f} MWh ≠ 기록")
        return 2
    diff = tot / REF_MWH - 1
    res.append((f"8) 연간 합계 {REF_DG}({REF_MWH:,.1f} MWh) 대비 ±{TOL:.0%} 이내", abs(diff) <= TOL, f"{tot:,.1f} MWh, {diff * 100:+.3f}%"))
    ht = h.groupby(["group", "hour"]).forecast_kwh.sum().unstack("group")
    peak = ht.idxmax().to_dict()
    res.append((f"9) 묶음별 시간대 합계 최댓값 시각 ts {PEAK_HOURS[0]}~{PEAK_HOURS[-1]}시", all(v in PEAK_HOURS for v in peak.values()), f"{peak}"))
    night = float(ht.reindex(NIGHT0).fillna(0).sum().sum())
    h21 = float(ht.reindex([21]).fillna(0).sum().sum())
    res.append(("10) ts 22~5시 예측 합계 0 (ts 21 따로 보고)", night == 0.0, f"ts 22~5 {night:.6f} kWh | ts 21 합계 {h21:,.3f} kWh"))
    res.append(("11) 바꾼 황혼 행 수·kWh (보고)", True, f"{meta['changed_rows']:,}행, {meta['kwh_added']:,.1f} kWh (DG 전), 바뀐 묶음·시각 {meta['bundle_rows_changed']:,}"
                + "".join(f" | {N21.KIND_KO[k]} {v['changed_rows']:,}행·{v['kwh_added']:,.1f} kWh, 통계 없음 {v['no_stat_share']:.3%}" for k, v in meta["kind"].items())))
    r6 = subprocess.run([sys.executable, os.path.join(P.ROOT, "src", "diag_fx_gap.py"), "--preset", "P22", "--cand-sub", d], cwd=P.ROOT, env=env,
                        capture_output=True, text=True, encoding="utf-8", errors="replace")
    verdict = [ln for ln in r6.stdout.splitlines() if ln.startswith("판정:")]
    res.append(("12) 차이 크기 점검 (diag_fx_gap --preset P22, (2)÷(1) 0.5~2배)", r6.returncode == 0, verdict[-1] if verdict else f"종료 코드 {r6.returncode}"))
    sha = N21.file_sha(files["forecast"])
    r9 = subprocess.run(["git", "-C", P.ROOT, "show", "HEAD:docs/REPRODUCE.md"], capture_output=True)
    doc = r9.stdout.decode("utf-8", errors="replace") if r9.returncode == 0 else ""
    need = {"DG 뒤 forecast 해시": sha, "DG 전 forecast 해시": meta.get("forecast_sha"), "절차": "make_p22_submission", "받기 절차": "fetch_cams",
            "CAMS manifest 해시": CF.CAMS_MANIFEST_SHA256, "CC-BY 표기": "CC-BY", "cdsapi 버전": f"cdsapi {CDSAPI_VER}", "열 정의": "cams_kt",
            "발전소별 예측 해시": meta.get("sites_out_sha"), "교사 OOF 해시": TEACHER_SHA256}
    miss = [k for k, v in need.items() if not v or v not in doc]
    res.append(("13) REPRODUCE 커밋 (HEAD의 docs/REPRODUCE.md: 출처·CC-BY·받기 절차·manifest 해시·cdsapi 버전·열 정의·파일 해시)", r9.returncode == 0 and not miss,
                f"빠진 항목 {miss}" if miss else "모두 있음"))
    print(f"===== [P22-SUB] 점검: {d} =====")
    print(f"forecast SHA256 {sha}")
    for lab, ok, det in res:
        print(f"{'통과' if ok else '실패'}  {lab}: {det}")
    bad_ = [lab for lab, ok, _ in res if not ok]
    print("→ " + (f"{len(res)}개 항목 모두 통과 (제출은 사용자가 정한다)" if not bad_ else f"실패 {len(bad_)}개 → 제출하지 않음"))
    return 0 if not bad_ else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="[P22-SUB] P22 제출 파일 생성·점검")
    ap.add_argument("--no-other-training", action="store_true", help="다른 세션의 학습이 없음을 확인했다는 표시 (생성 때 필수)")
    ap.add_argument("--resume", action="store_true", help="저장된 시드는 읽어서 쓰고 남은 것만 학습")
    ap.add_argument("--check-only", action="store_true", help="사전 확인까지만 하고 학습하지 않음. 파일을 만들지 않는다")
    ap.add_argument("--check", metavar="NAME", help="점검만 (DG 뒤 제출 폴더 이름 또는 경로)")
    a = ap.parse_args()
    return check_sub(a.check) if a.check else build(a)


if __name__ == "__main__":
    sys.exit(main())
