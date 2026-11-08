"""[P16] 학생 정답 섞기 결합 제출 파일(DG 전) 생성. 규칙: CLAUDE.md [P16-SUB] (2026-11-08 21:46 고정). [SUB-1106] 생성 조건 충족 + 사용자 사전 승인(2026-11-08, 결과 전) 뒤 실행.

    python src/make_p16_submission.py --no-other-training                 # e4csfxgrdcmh5_mirror 생성
    python src/make_p16_submission.py --no-other-training --resume        # 저장된 시드는 읽어서 쓰고 남은 것만 학습 (사전 확인은 다시 함)
    python src/make_p16_submission.py --no-other-training --check-only    # 사전 확인까지만 (학습·파일 생성 없음)
    python src/make_dg_submission.py --src e4csfxgrdcmh5_mirror --name e4csfxgrdcmh5_mirror_dg   # 그다음 [DG-final]
    python src/check_fx_sub.py e4csfxgrdcmh5_mirror_dg --preset P16       # [P16-SUB] 조건 검사

계산: forecast_kwh = 0.5 × 학생h(시드 7·42·123·2024·31337의 발전소별 중앙값 → 구성 그대로 묶음 합)
                   + 0.5 × CatBoostm(10회차 시드 5개 저장 예측의 발전소별 중앙값 → 묶음 합). 비율·α·라운드·시드는 고정이고 인자로 바꿀 수 없다.
학생h: make_p13_submission의 학생m과 같은 train_final G2 경로(config/csfxg2_cfg.json, train_frames(ts ≤ TRAIN_END), test_frames, fx_cfg, 학습 행 = exclude 아님,
  pipeline.train_predict, 1800라운드, 163열)이고 학습 정답만 y_h = float32(0.5 × ŷ_T + 0.5 × y)다(cv3_p16.mix_y·set_mix_y와 같은 함수).
  ŷ_T = P8 제출용 교사 OOF 저장본 data/processed/p8_teacher_oof_final_e4csfxgrdc5_mirror.parquet의 y_teacher(파일 SHA256·ŷ_T 바이트 해시 확인, 교사는 다시 학습하지 않는다),
  y = 같은 학습 프레임의 실적(교사 OOF 저장본의 y 열과 같아야 한다).
CatBoostm: 다시 학습하지 않는다. 10회차 생성 때 저장된 data/processed/test_pred_cbm_e4csfxgrdcm5_mirror_seed<시드>.parquet 5개를 재사용한다.
  재사용 조건: 파일 SHA256 = cv3_p16.CBM10_SHA256(규칙 고정 전 기록), 시드 메타 = P13 설정(rule_commit 5fd3540, iterations 2400, 피처 해시 G2, 가용성 통과, trunc_ok),
  행 = 평가 프레임, 5개 중앙값 = 10회차 test_pred_sites_e4csfxgrdcm5_mirror.parquet(SHA256 cv3_p16.SITES10_SHA256)의 kwh_cb. 어긋나거나 없으면 다시 학습하지 않고 멈춘다.
학습마다 확인 (cv3_p16.train_one): LightGBM에 들어간 정답 = clip(y_h ÷ cs 분모, 0, 3), Booster 설정 = LGB_PARAMS(seed만 다름)·나무 1800개, 피처 = G2 163열 해시.
  시드 메타에 피처 해시·섞은 정답 값 해시·예측 값 해시를 기록한다. 결정성은 실험(cv3_p16)의 fold2·S1 시드 2024 2회 학습으로 확인했다.
구성: e4csfxgrdc5_mirror_dg의 composition.csv(SHA256 CE8A2F44…)와 같아야 한다(mirror).
피처 생성 시각: src/cv3_p3.py·src/cv3_p8.py 머리말과 같다. 학습은 TRAIN_END 이전 실적과 train SMP만 쓴다. 평가 구간 실적·SMP·실측은 읽지 않는다.
--no-other-training: 다른 세션의 학습이 없음을 세션 목록과 실행 중인 python 프로세스로 확인했다는 표시. 없으면 학습하지 않는다.
사전 확인 (하나라도 실패하면 학습하지 않는다): [P16-SUB] 생성 조건(experiment_log), 입력 해시(교사 OOF 파일·ŷ_T, 구성 파일), CatBoostm 재사용 조건,
  규칙·권역 표·버전·CatBoost 설정, GFS manifest, 전원, selftest 전체 일치, E4 시드 42 fold1 재현, 결측 위치(fx_cfg 안), G2 163열 해시·실측 열 없음,
  누출 검사, 평가 구간 가용성 검사(실패·경고 없음), 교사 OOF 행 = 학습 프레임 행, 교사 OOF y 열 = 학습 프레임 실적.
학습 중: 15초마다 전원을 확인하고, 배터리로 확인되면 종료 코드 3으로 끝낸다. 끝난 저장본은 남는다 (--resume).
출력: outputs/submissions/<이름>/{forecast.csv, composition.csv}, data/processed/test_pred_dsh_<이름>_seed<시드>.parquet·.json,
  data/processed/test_pred_sites_<이름>.parquet(학생h·CatBoostm 발전소별 중앙값), outputs/p16_final_times.csv, outputs/availability_report_<이름>.csv,
  outputs/submission_log.csv 한 줄 ("생성만(미제출)", cfg에 "blend": "P16").
"""
from __future__ import annotations
import argparse, csv, datetime, json, os, subprocess, sys, tempfile, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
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
import cv3_p3 as C3
import cv3_p8 as Q8
import cv3_p13 as N13
import cv3_p16 as N16
import train_final as TF

DST = "e4csfxgrdcmh5_mirror"                      # [P16-SUB] 이름 e4csfxgrdcmh5_mirror_dg의 DG 전 파일
P8_NAME = "e4csfxgrdc5_mirror"                    # 교사 OOF를 만든 P8 파일
TEACHER_FILE = f"{P.PROC}/p8_teacher_oof_final_{P8_NAME}.parquet"
TEACHER_SHA256 = "90AA9C07C8B01807972BC56A47E46EC3389771CB0BBFBDE8A93A2E23EF34F283"
TEACHER_Y_SHA = "990b5f00c5a7fb44e09bd48ed982700a8b70b5d1d81fff6c6966d3b2bc3b67f4"
COMP_SRC = "e4csfxgrdc5_mirror_dg"
COMP_SHA256 = "CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE"
SEEDS = [7, 42, 123, 2024, 31337]
TEACHER_SEED = 7
BEFORE = TF.TRAIN_END + pd.Timedelta(hours=1)
SUB = os.path.join(P.ROOT, "outputs", "submissions")
LOG = os.path.join(P.ROOT, "outputs", "submission_log.csv")
TIMES = os.path.join(P.ROOT, "outputs", "p16_final_times.csv")
CFG = os.path.join(P.ROOT, "config", "csfxg2_cfg.json")


def st_seed_file(name: str, seed: int) -> str:
    return f"{P.PROC}/test_pred_dsh_{name}_seed{seed}.parquet"


def cb10_file(seed: int) -> str:
    return f"{P.PROC}/test_pred_cbm_{N16.CBM10_NAME}_seed{seed}.parquet"


def sites10_file() -> str:
    return f"{P.PROC}/test_pred_sites_{N16.CBM10_NAME}.parquet"


def precheck_files(name: str, resume: bool, check_only: bool = False) -> str | None:
    """데이터를 읽기 전에 멈출 이유. --check-only는 파일을 만들지 않으므로 출력이 이미 있어도 사전 확인을 한다."""
    miss = [p for p in [cb10_file(sd) for sd in SEEDS] + [sites10_file()] if not os.path.exists(p)]
    if miss:
        return f"재사용할 10회차 CatBoostm 저장본 없음 → 다시 학습하지 않고 멈춤: {miss}"
    if check_only:
        return None
    dst = os.path.join(SUB, name)
    if os.path.exists(dst):
        return f"출력 폴더가 이미 있음 (덮어쓰지 않음): {dst}"
    site = f"{P.PROC}/test_pred_sites_{name}.parquet"
    if os.path.exists(site):
        return f"발전소별 예측이 이미 있음 (덮어쓰지 않음): {site}"
    saved = [p for sd in SEEDS for p in (st_seed_file(name, sd),) if os.path.exists(p)]
    if saved and not resume:
        return f"저장본이 이미 있음 (덮어쓰지 않음, 이어서 하려면 --resume): {saved}"
    return None


def load_cbm10(base: pd.DataFrame) -> tuple[dict | None, str]:
    """10회차 CatBoostm 시드 5개 재사용 조건을 확인하고 {시드: 예측}을 돌려준다. 어긋나면 (None, 이유)."""
    preds = {}
    for sd in SEEDS:
        p = cb10_file(sd)
        got = file_upper_sha(p)
        if got != N16.CBM10_SHA256[sd]:
            return None, f"시드 {sd} 파일 SHA256 {got} ≠ 기록 {N16.CBM10_SHA256[sd]}"
        with open(C3.meta_path(p), encoding="utf-8") as fh:
            m = json.load(fh)
        ok = (m.get("rule_commit") == N13.RULE_COMMIT and (m.get("params") or {}).get("iterations") == N13.CB_ITERS and m.get("feats_sha") == C3.FEATS_SHA
              and m.get("n_feats") == C3.N_G2 and m.get("availability_ok") is True and m.get("trunc_ok") is True and m.get("seed") == sd)
        if not ok:
            return None, f"시드 {sd} 메타가 P13 설정과 다름"
        x = pd.read_parquet(p)
        if list(x.columns) != ["site_id", "ts", f"kwh_{sd}"] or not x[["site_id", "ts"]].equals(base[["site_id", "ts"]]):
            return None, f"시드 {sd} 열·행이 평가 프레임과 다름"
        preds[sd] = x[f"kwh_{sd}"].to_numpy(dtype="float64")
    sp = sites10_file()
    if file_upper_sha(sp) != N16.SITES10_SHA256:
        return None, f"10회차 발전소별 예측 파일 SHA256이 기록과 다름: {sp}"
    s10 = pd.read_parquet(sp)
    med = np.median(np.vstack([preds[sd] for sd in SEEDS]), axis=0)
    if not s10[["site_id", "ts"]].equals(base[["site_id", "ts"]]) or not np.array_equal(med, s10.kwh_cb.to_numpy(dtype="float64")):
        return None, "5개 중앙값 ≠ 10회차 kwh_cb (또는 행이 다름)"
    return preds, f"파일 SHA256 5개 = 기록, 메타 = P13 설정(규칙 {N13.RULE_COMMIT}, {N13.CB_ITERS}회), 5개 중앙값 = 10회차 kwh_cb(최대 차이 0)"


def seed_now(spec_cfg: dict, feats: list[str], extra: dict | None = None) -> dict:
    base = {"model": "학생h (train_final G2 경로, 정답 = float32(0.5 × 교사 OOF + 0.5 × 실적))", "cfg": spec_cfg, "n_feats": len(feats),
            "feats_sha": C3.feats_sha(feats), "rule_commit": N16.RULE_COMMIT, "availability_ok": True, "n_rounds": N16.LGB_ROUNDS, "alpha": N16.ALPHA}
    return {**base, **(extra or {})}


def run_student(name: str, cfg: dict, TR: dict, PR: dict, base: pd.DataFrame, mask: np.ndarray, smp: pd.Series, now: dict, y_mix: np.ndarray) -> dict | None:
    """학생h 시드 5개 학습(또는 저장본) → {시드: 예측}. 정답·피처·모델 설정이 규칙과 다르거나 저장본 설정이 다르면 None."""
    preds = {}
    for i, sd in enumerate(SEEDS):
        p_ = st_seed_file(name, sd)
        col = f"kwh_{sd}"
        if os.path.exists(p_):
            with open(C3.meta_path(p_), encoding="utf-8") as fh:
                saved = json.load(fh)
            x = pd.read_parquet(p_)
            if ({k: saved.get(k) for k in now} != now or saved.get("settings_ok") is not True or saved.get("label_ok") is not True
                    or not x[["site_id", "ts"]].equals(base[["site_id", "ts"]])):
                print(f"[중단] 학생h 시드 {sd} 저장본 설정·행이 현재와 다름")
                return None
            preds[sd] = x[col].to_numpy(dtype="float64")
            print(f"  학생h 시드 {sd}: 저장본 사용", flush=True)
            continue
        N16.check_y(TR, "mix")
        tw, p0 = time.time(), power_str()
        print(f"  학습 시작: 학생h 시드 {sd} ({i + 1}/{len(SEEDS)}) | {datetime.datetime.now():%H:%M:%S} | {p0}", flush=True)
        try:
            p_full, m, feats_m, t_fit = N16.train_one({**cfg, "n_rounds": N16.LGB_ROUNDS}, TR, PR, mask, smp, sd, y_mix)
        except ValueError as e:
            print(f"[중단] 학생h 시드 {sd}: {e}")
            return None
        if len(feats_m) != C3.N_G2 or C3.feats_sha(feats_m) != C3.FEATS_SHA:
            print("[중단] 학습 피처가 G2 163열과 다름")
            return None
        del m
        base[["site_id", "ts"]].assign(**{col: p_full}).to_parquet(p_, index=False)
        t = time.time() - tw
        with open(C3.meta_path(p_), "w", encoding="utf-8") as fh:
            json.dump({**now, "seed": sd, "t_sec": round(t, 1), "fit_sec": round(t_fit, 1), "settings_ok": True, "label_ok": True,
                       "value_sha": N16.arr_sha(np.asarray(p_full, dtype="float64"))}, fh, ensure_ascii=False, indent=1, default=str)
        append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "model": "학생h", "seed": sd,
                           "train_rows": int(mask.sum()), "pred_rows": len(p_full), "fit_sec": round(t_fit, 1), "t_sec": round(t, 1),
                           "power_start": p0, "power_end": power_str()})
        print(f"[단계 완료] 학생h 시드 {sd} 저장 ({i + 1}/{len(SEEDS)}): 학습+예측 {fmt(t)} (학습 {fmt(t_fit)}), 정답 도달·모델 설정 확인 통과", flush=True)
        preds[sd] = p_full
    return preds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-other-training", action="store_true", help="다른 세션의 학습이 없음을 확인했다는 표시 (필수)")
    ap.add_argument("--resume", action="store_true", help="저장된 시드는 읽어서 쓰고 남은 것만 학습")
    ap.add_argument("--check-only", action="store_true", help="사전 확인까지만 하고 학습하지 않음. 파일을 만들지 않는다")
    a = ap.parse_args()
    name = DST
    if not a.no_other_training:
        print("[사전 확인 실패] --no-other-training 없음: 다른 세션의 학습이 없음을 먼저 확인한다")
        return 2
    why = precheck_files(name, a.resume, a.check_only)
    if why:
        print(f"[중단] {why}")
        return 2
    log_df = pd.read_csv(f"{OUTD}/experiment_log.csv")
    ok, txt = N16.gate_from_log(log_df)
    print(f"[P16-SUB] 생성 조건: {txt}", flush=True)
    if not ok and not a.check_only:
        print("[중단] [P16-SUB]·[SUB-1106] 생성 조건 불충족 → 만들지 않음")
        return 1
    got_t, got_c = file_upper_sha(TEACHER_FILE), file_upper_sha(os.path.join(SUB, COMP_SRC, "composition.csv"))
    if got_c != COMP_SHA256 or got_t != TEACHER_SHA256:
        print(f"[중단] 입력 해시가 기록과 다름: 교사 OOF {got_t}, 구성 {got_c}")
        return 1
    print(f"[단계 완료] 입력 해시 확인: 교사 OOF {got_t[:16]}…, 구성 {COMP_SHA256[:16]}…", flush=True)
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    comp_df = pd.read_csv(os.path.join(SUB, COMP_SRC, "composition.csv"))
    comp = comp_df.set_index("site_id").group
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    if not comp.sort_index().equals(mirror.sort_index()):
        print("[사전 확인 실패] 입력 구성이 mirror와 다름")
        return 1
    N16.check_rule()
    Q8.check_store()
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
    if "params" in spec["cfg"] or "n_rounds" in spec["cfg"]:
        print("[사전 확인 실패] 제출 cfg에 params·n_rounds가 있음")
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
    if cfg.get("target") != "cs":
        print(f"[사전 확인 실패] 제출 cfg 목표가 cs가 아님: {cfg.get('target')}")
        return 1
    Q8.frames_clean(TR)
    Q8.frames_clean(PR)
    feats = P.feats_for(cfg)
    print(f"[단계 완료] G2 열 생성·결측 위치 확인 {fmt(time.time() - t1)}, 입력 {len(feats)}열 해시 = G2, 목표 cs, 학습·추론 프레임에 실측 열 없음", flush=True)
    P.check_no_leak(feats, cfg, TR, PR, where="P16 제출")
    print("[단계 완료] 누출 검사 통과 (기준 전일 17:00)", flush=True)
    av_dir = tempfile.gettempdir() if a.check_only else os.path.join(P.ROOT, "outputs")
    res = availability(cfg, TR, PR, mask, out=os.path.join(av_dir, f"availability_report_{name}.csv"))
    print_result(res, "평가 구간 가용성 검사")
    if not res.ok or res.warnings:
        print("[중단] 평가 구간 가용성 실패 또는 경고 → 학습하지 않음")
        return 1
    print(f"[단계 완료] 평가 구간 가용성 검사 통과: 실패 없음, 경고 없음 | 시드 {SEEDS}", flush=True)
    if PR[17].ts.min() < BEFORE or TR[17].ts.max() >= BEFORE:
        print(f"[사전 확인 실패] 학습·평가 시각 경계가 설계와 다름: 학습 최대 {TR[17].ts.max()}, 평가 최소 {PR[17].ts.min()}")
        return 1
    cb_preds, cb_txt = load_cbm10(base)
    if cb_preds is None:
        print(f"[중단] 10회차 CatBoostm 재사용 조건 불충족 → 다시 학습하지 않고 멈춤: {cb_txt}")
        return 1
    print(f"[단계 완료] CatBoostm 재사용 (10회차 {N16.CBM10_NAME} 시드 5개): {cb_txt}", flush=True)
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
    del x
    try:
        n_t = N16.teacher_actual_check(TEACHER_FILE, TR[17][["site_id", "ts", "y"]])
    except ValueError as e:
        print(f"[사전 확인 실패] {e}")
        return 1
    print(f"[단계 완료] 교사 OOF 저장본: 행 {len(yT):,} = 학습 프레임 행, ŷ_T 바이트 해시 {TEACHER_Y_SHA[:16]}… (교사 시드 {TEACHER_SEED}, 다시 학습하지 않음), "
          f"y 열 = 학습 프레임 실적 {n_t:,}행", flush=True)
    if a.check_only:
        print("[--check-only] 사전 확인 통과, 학습하지 않고 끝낸다", flush=True)
        return 0

    def power_ok() -> bool:
        ok_ = TF.power_gate(on_ac_power()) != "멈춤"
        if not ok_:
            print(f"\n[중단] 학습 중 전원 끊김 ({power_str()}) → 종료. 끝난 저장본은 남음, --resume으로 이어서 가능", flush=True)
        return ok_
    stop = start_watchdog(check=power_ok, note=False)
    y_orig_sha = N16.arr_sha(TR[17].y.to_numpy(dtype="float32"))
    N16.Y0_SHA[0] = y_orig_sha
    try:
        y0, y1 = N16.set_mix_y(TR, np.ones(len(TR[17]), dtype=bool), yT)
    except ValueError as e:
        print(f"[중단] 섞은 정답: {e}")
        return 1
    N16.YH_SHA[0] = N16.arr_sha(y1)
    try:
        trm = ~TR[17].exclude.to_numpy()
        yh_tr = TR[17].y.to_numpy(dtype="float32")[trm]
        if N16.arr_sha(y0) != y_orig_sha or not np.array_equal(yh_tr, N16.mix_y(yT[trm], y0[trm])) or not np.array_equal(trm, mask):
            print("[중단] 학생h 학습 행의 y가 float32(0.5 × ŷ_T + 0.5 × y)와 다름")
            return 1
        st = N16.mix_stats(yT[trm], y0[trm], yh_tr)
        mix_sha = N16.arr_sha(yh_tr)
        print(f"[단계 완료] 학생h 정답 교체: 학습 {int(trm.sum()):,}행의 y ← float32(0.5 × ŷ_T + 0.5 × y) | |ŷ_T − y| 평균 {st['abs_teacher_minus_y']:.4f}, "
              f"y_h − y 평균 {st['yh_minus_y']:+.4f}, y_h 범위 {st['yh_min']:.3f}~{st['yh_max']:.3f}, 값 해시 {mix_sha[:16]}…", flush=True)
        st_preds = run_student(name, cfg, TR, PR, base, mask, smp,
                               seed_now(spec["cfg"], feats, {"teacher_y_sha": TEACHER_Y_SHA, "teacher_seed": TEACHER_SEED, "mix_y_sha": mix_sha}), y1)
    finally:
        TR[17]["y"] = y0
        N16.YH_SHA[0] = None
        stop.set()
    if st_preds is None:
        return 1
    if N16.arr_sha(TR[17].y.to_numpy(dtype="float32")) != y_orig_sha:
        print("[중단] 학생h 학습 뒤 원래 정답으로 돌아오지 않음")
        return 1
    kst = np.median(np.vstack([st_preds[sd] for sd in SEEDS]), axis=0)
    kcb = np.median(np.vstack([cb_preds[sd] for sd in SEEDS]), axis=0)
    base[["site_id", "ts"]].assign(kwh_st=kst, kwh_cb=kcb).to_parquet(f"{P.PROC}/test_pred_sites_{name}.parquet", index=False)
    st_g = group_forecast(base, kst, comp)
    cb_g = group_forecast(base, kcb, comp)
    out = blend_forecast(st_g, cb_g)                  # 0.5 × 학생h + 0.5 × CatBoostm (cv3_p3.blend, 비율 고정)
    print(f"연간 합계 (MWh): 학생h {st_g.forecast_kwh.sum() / 1000:,.1f}, CatBoostm {cb_g.forecast_kwh.sum() / 1000:,.1f}, 결합 {out.forecast_kwh.sum() / 1000:,.1f} (모두 DG 전)", flush=True)
    dst = os.path.join(SUB, name)
    os.makedirs(dst, exist_ok=True)
    r_ = save_submission(dst, out, comp_df, sites)
    rc = 0 if r_.ok and not check(dst) else 1
    cfg_log = {**spec["cfg"], "blend": "P16"}
    with open(LOG, "a", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerow([datetime.date.today().isoformat(), f"outputs/submissions/{name}/",
                                 f"[P16] {C3.BLEND_WEIGHT} × 학생h(G2 163열, {N16.LGB_ROUNDS}라운드, 정답 = float32(0.5 × 교사 OOF {P8_NAME} 저장본 + 0.5 × 실적), "
                                 f"시드 {SEEDS} 중앙값) + {1 - C3.BLEND_WEIGHT} × CatBoostm(10회차 {N16.CBM10_NAME} 시드 {SEEDS} 저장 예측 재사용, 중앙값) | "
                                 f"cfg={json.dumps(cfg_log, ensure_ascii=False)} | 구성={COMP_SRC} composition 그대로 | 전체기간 재학습 | 생성만(미제출)",
                                 "NA", "통과" if rc == 0 else "실패"])
    print(f"{name}: 종료 코드 {rc}, forecast SHA256 {file_upper_sha(os.path.join(dst, 'forecast.csv'))}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
