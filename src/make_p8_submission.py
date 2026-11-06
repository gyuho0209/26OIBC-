"""[P8] 증류 결합 제출 파일(DG 전) 생성. 규칙: CLAUDE.md [P8-SUB] (2026-11-06 19:40 고정). [SUB-1106] 생성 조건 충족 + 사용자 승인(2026-11-06) 뒤 실행.

    python src/make_p8_submission.py --no-other-training                 # e4csfxgrdc5_mirror 생성
    python src/make_p8_submission.py --no-other-training --resume        # 저장된 교사 OOF·학생 시드는 읽어서 쓰고 남은 것만 학습 (사전 확인은 다시 함)
    python src/make_p8_submission.py --no-other-training --check-only    # 사전 확인까지만 (학습·파일 생성 없음)
    python src/make_dg_submission.py --src e4csfxgrdc5_mirror --name e4csfxgrdc5_mirror_dg   # 그다음 [DG-final]
    python src/check_fx_sub.py e4csfxgrdc5_mirror_dg --preset P8          # [P8-SUB] 조건 검사
    python src/make_p8_submission.py --name e4csfxgrdc5_mirror --repro    # run_all --with-p8 재현 경로. 아래 "재현 경로" 참고
    python src/make_p8_submission.py --repro --check-only --name <이름>    # 학습 없이 사전 확인까지만 (시험용, 파일을 만들지 않는다)
재현 경로 (--repro, 2026-11-07 추가): 새 폴더에는 실험 기록·git이 없을 수 있어 그것에 기대는 확인을 건너뛴다: 생성 조건(experiment_log),
  규칙 문구·권역 표 커밋 대조(CLAUDE.md, git), selftest(DG 단계가 대신함), E4 재현(run_all 해시 비교가 대신함). P3의 --repro와 같은 원칙이다.
  입력 해시 2개와 CatBoost 몫 재현, 권역 표 점검(check_regions), 피처 해시, requirements.txt 20개 = 설치 버전, GFS manifest, 전원, 결측 위치,
  학생 피처 해시 = G2·실측 열 없음, 누출 검사, 가용성 검사, 실측 확인·교사 누출 검사·블록 확인은 그대로 한다. --no-other-training은 없어도 된다
  (run_all을 돌리는 사람이 다른 학습이 없음을 확인한다). 계산은 실험 경로와 같다(같은 함수·같은 시드).

계산: forecast_kwh = 0.5 × 학생(시드 7·42·123·2024·31337의 발전소별 중앙값 → 구성 그대로 묶음 합)
                   + 0.5 × CatBoost(e4csfxgrc5_mirror를 만든 시드 5개 발전소별 중앙값 test_pred_sites_e4csfxgrc5_mirror.parquet → 묶음 합).
  비율·교사 정의·블록·시드는 고정이고 인자로 바꿀 수 없다. CatBoost는 다시 학습하지 않는다.
  CatBoost 몫 확인: (1) 시드 5개 저장본의 중앙값 = 발전소별 저장본, (2) 0.5 × e4csfxgr5_mirror + 0.5 × 이 몫을 저장 경로(save_submission)로 다시 만든
  forecast.csv의 SHA256 = e4csfxgrc5_mirror/forecast.csv의 기록 해시(1C29DD94…). 어긋나면 학습 전에 멈춘다.
학생: train_final의 G2 경로와 같은 구조다(config/csfxg2_cfg.json, train_frames(ts ≤ TRAIN_END), test_frames, fx_cfg, 학습 행 = exclude 아님,
  pipeline.train_predict, 시드마다 params seed). 학습 정답 y만 교사 OOF ŷ_T로 바꾼다(그 뒤 cs 변환 그대로). 학생 피처 163열 해시 = G2(cv3_p3.FEATS_SHA),
  학생 학습·추론 프레임과 cfg에 실측 열이 없다(cv3_p8.student_cfg·frames_clean). 누출 검사·평가 구간 가용성 검사(실패·경고 없음)는 학생 cfg로 한다.
교사: cv3_p8과 같은 정의 — G2 163열 + 실측 13열(cv3_p8.OBS, 대상 시각 값), 같은 실측 정리 규칙(cv3_p8.clean_obs), 블록 4개 OOF(cv3_p8.block_bounds),
  LightGBM·가중치·cs 목표는 G2와 같다. 학습 구간 = TRAIN_END(2025-06-01 00:00) 이전 전체, before = TRAIN_END + 1시간(= 평가 구간 첫 시각).
  교사 시드 7(시드 목록의 첫 시드, [P8-SUB]). 교사 프레임은 학습 프레임의 사본이고, 평가 구간 행·평가 구간 예보는 읽지 않는다.
  실측 원천 시각은 대상 시각(+1440분 등록, 금지 종류 observed_weather)이며 교사 cfg의 예외 플래그로만 누출 검사에서 빠진다.
피처 생성 시각: src/cv3_p3.py·src/cv3_p8.py 머리말과 같다. 학습은 TRAIN_END 이전 실적·실측과 train SMP만 쓴다. 평가 구간 실적·SMP·실측은 읽지 않는다(평가 구간 실측 파일은 없다).
--no-other-training: 다른 세션의 학습이 없음을 세션 목록과 실행 중인 python 프로세스로 확인했다는 표시. 없으면 학습하지 않는다.
사전 확인 (하나라도 실패하면 학습하지 않는다): [P8-SUB] 생성 조건(experiment_log), 입력 해시 2개와 CatBoost 몫 재현, 규칙·권역 표·버전·CatBoost 설정,
  GFS manifest, 전원, selftest 전체 일치, E4 시드 42 fold1 재현, 결측 위치(fx_cfg 안), 학생 피처 해시 = G2·실측 열 없음, 누출 검사(학생),
  평가 구간 가용성 검사(학생, 실패·경고 없음), 실측 확인·교사 누출 검사(플래그 있으면 통과, 빼면 실패)·블록 확인.
학습 중: 15초마다 전원을 확인하고, 배터리로 확인되면 종료 코드 3으로 끝낸다. 끝난 저장본은 남는다 (--resume).
출력: outputs/submissions/<이름>/{forecast.csv, composition.csv}, data/processed/p8_teacher_oof_final_<이름>.parquet·.json,
  data/processed/test_pred_ds_<이름>_seed<시드>.parquet·.json, data/processed/test_pred_sites_<이름>.parquet(학생 발전소별 중앙값),
  outputs/p8_final_times.csv, outputs/availability_report_<이름>.csv, outputs/submission_log.csv 한 줄 ("생성만(미제출)", cfg에 "blend": "P8").
"""
from __future__ import annotations
import argparse, csv, datetime, hashlib, json, os, subprocess, sys, tempfile, time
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
import cv3_p5 as Q5
import cv3_p8 as Q8
import train_final as TF

G2_SRC = "e4csfxgr5_mirror"
G2_SRC_SHA256 = "6D58DBACF8D0F6D907FE8A18158678E783D20377539BF79368259B999CFACC0D"
CB_SRC = "e4csfxgrc5_mirror"                      # CatBoost 몫을 만든 P3 파일 (DG 전)
CB_SRC_SHA256 = "1C29DD94E19D5A382E26B4241854152EFA9F92B72A7E91586875D27CA0BEB554"
DST = "e4csfxgrdc5_mirror"                        # [P8-SUB] 이름 e4csfxgrdc5_mirror_dg의 DG 전 파일
SEEDS = [7, 42, 123, 2024, 31337]
TEACHER_SEED = SEEDS[0]                           # [P8-SUB] 교사 시드 7
BEFORE = TF.TRAIN_END + pd.Timedelta(hours=1)     # 교사 프레임·실측은 이 시각 앞만 (= 평가 구간 첫 시각 2025-06-01 01:00)
SUB = os.path.join(P.ROOT, "outputs", "submissions")
LOG = os.path.join(P.ROOT, "outputs", "submission_log.csv")
TIMES = os.path.join(P.ROOT, "outputs", "p8_final_times.csv")
CFG = os.path.join(P.ROOT, "config", "csfxg2_cfg.json")


def seed_file(name: str, seed: int) -> str:
    return f"{P.PROC}/test_pred_ds_{name}_seed{seed}.parquet"


def teacher_file(name: str) -> str:
    return f"{P.PROC}/p8_teacher_oof_final_{name}.parquet"


def cb_seed_file(seed: int) -> str:
    return f"{P.PROC}/test_pred_cb_{CB_SRC}_seed{seed}.parquet"


def cb_sites_file() -> str:
    return f"{P.PROC}/test_pred_sites_{CB_SRC}.parquet"


def precheck_files(name: str, resume: bool) -> str | None:
    """데이터를 읽기 전에 멈출 이유. 없으면 None."""
    dst = os.path.join(SUB, name)
    if os.path.exists(dst):
        return f"출력 폴더가 이미 있음 (덮어쓰지 않음): {dst}"
    site = f"{P.PROC}/test_pred_sites_{name}.parquet"
    if os.path.exists(site):
        return f"발전소별 예측이 이미 있음 (덮어쓰지 않음): {site}"
    saved = [p for p in [teacher_file(name)] + [seed_file(name, sd) for sd in SEEDS] if os.path.exists(p)]
    if saved and not resume:
        return f"저장본이 이미 있음 (덮어쓰지 않음, 이어서 하려면 --resume): {saved}"
    return None


def cb_share(comp: pd.Series, comp_df: pd.DataFrame, sites: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """CatBoost 몫 확인. 반환 (발전소별 CatBoost 중앙값 [site_id, ts, kwh], 묶음 합 [group, ts, forecast_kwh], 설명). 어긋나면 멈춘다."""
    miss = [p for p in [cb_sites_file()] + [cb_seed_file(sd) for sd in SEEDS] if not os.path.exists(p)]
    if miss:
        sys.exit(f"[사전 확인 실패] CatBoost 저장본 없음: {miss}")
    cs = pd.read_parquet(cb_sites_file())
    seeds = [pd.read_parquet(cb_seed_file(sd)) for sd in SEEDS]
    if not all(x[["site_id", "ts"]].equals(cs[["site_id", "ts"]]) for x in seeds):
        sys.exit("[사전 확인 실패] CatBoost 시드 저장본 행이 발전소별 저장본과 다름")
    med = np.median(np.vstack([x[f"kwh_{sd}"].to_numpy(dtype="float64") for x, sd in zip(seeds, SEEDS)]), axis=0)
    if not np.array_equal(med, cs.kwh.to_numpy(dtype="float64")):
        sys.exit("[사전 확인 실패] CatBoost 시드 5개 중앙값 ≠ 발전소별 저장본")
    cb = group_forecast(cs[["site_id", "ts"]], cs.kwh.to_numpy(dtype="float64"), comp)
    g2 = pd.read_csv(os.path.join(SUB, G2_SRC, "forecast.csv"), dtype={"ts": str})
    with tempfile.TemporaryDirectory() as td:
        r = save_submission(td, blend_forecast(g2, cb), comp_df, sites)
        got = file_upper_sha(os.path.join(td, "forecast.csv")) if r.ok else "(저장 실패)"
    if got != CB_SRC_SHA256:
        sys.exit(f"[사전 확인 실패] 0.5 × {G2_SRC} + 0.5 × CatBoost 몫을 다시 만든 파일 해시가 {CB_SRC} 기록과 다름: {got}")
    return cs, cb, (f"CatBoost 시드 5개 중앙값 = 발전소별 저장본(SHA256 {file_upper_sha(cb_sites_file())[:16]}…), "
                    f"0.5 × {G2_SRC} + 0.5 × CatBoost 몫 → {CB_SRC}/forecast.csv와 같은 해시 {got[:16]}…")


def check_core() -> None:
    """git·CLAUDE.md·실험 기록 없이 되는 확인 (재현 경로). 권역 표 점검, 피처 해시, requirements.txt 20개 = 설치 버전."""
    from gfs_features import check_regions
    from cv3_seedsets import SETS
    print(f"[단계 완료] 권역 표: {check_regions()}", flush=True)
    f = P.feats_for(C3.g2_cfg_plan())
    if len(f) != C3.N_G2 or C3.feats_sha(f) != C3.FEATS_SHA or C3.BLEND_WEIGHT != 0.5 or SETS["S1"] != [2024, 31337, 1234]:
        sys.exit(f"[사전 확인 실패] 구성이 규칙과 다름: 피처 {len(f)}개, 비율 {C3.BLEND_WEIGHT}")
    print(f"[단계 완료] 구성 확인: 학생 피처 {len(f)}개(G2 해시), 교사 피처 {len(f) + len(Q8.OBS)}개, 비율 50:50, 학생 시드 {SEEDS}, 교사 시드 {TEACHER_SEED}", flush=True)
    print(f"[단계 완료] 버전: {Q5.check_versions()}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=DST, help="결합 제출 폴더 이름 (DG 전)")
    ap.add_argument("--no-other-training", action="store_true", help="다른 세션의 학습이 없음을 확인했다는 표시 (실험 경로는 필수)")
    ap.add_argument("--resume", action="store_true", help="저장된 교사 OOF·학생 시드는 읽어서 쓰고 남은 것만 학습")
    ap.add_argument("--repro", action="store_true", help="run_all 재현 경로: 실험 기록·git·selftest·E4 재현에 기대는 확인을 건너뜀")
    ap.add_argument("--check-only", action="store_true", help="사전 확인까지만 하고 학습하지 않음. 파일을 만들지 않는다")
    a = ap.parse_args()
    name = a.name
    if not (a.no_other_training or a.repro):
        print("[사전 확인 실패] --no-other-training 없음: 다른 세션의 학습이 없음을 먼저 확인한다")
        return 2
    why = precheck_files(name, a.resume)
    if why:
        print(f"[중단] {why}")
        return 2
    log_df = None
    if a.repro:
        print("[재현 경로] 생성 조건·규칙 문구·selftest·E4 재현을 건너뜀 (머리말 참고)", flush=True)
    else:
        log_df = pd.read_csv(f"{OUTD}/experiment_log.csv")
        ok, txt = Q8.gate_from_log(log_df)
        print(f"[P8-SUB] 생성 조건: {txt}", flush=True)
        if not ok:
            print("[중단] [P8-SUB]·[SUB-1106] 생성 조건 불충족 → 만들지 않음")
            return 1
    for n_, want in ((G2_SRC, G2_SRC_SHA256), (CB_SRC, CB_SRC_SHA256)):
        got = file_upper_sha(os.path.join(SUB, n_, "forecast.csv"))
        if got != want:
            print(f"[중단] {n_}/forecast.csv 해시가 기록과 다름: {got}")
            return 1
    print(f"[단계 완료] 입력 해시 일치: {G2_SRC} {G2_SRC_SHA256[:16]}…, {CB_SRC} {CB_SRC_SHA256[:16]}…", flush=True)
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    comp_df = pd.read_csv(os.path.join(SUB, CB_SRC, "composition.csv"))
    comp = comp_df.set_index("site_id").group
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    if not comp.sort_index().equals(mirror.sort_index()) or not comp_df.equals(pd.read_csv(os.path.join(SUB, G2_SRC, "composition.csv"))):
        print("[사전 확인 실패] 입력 구성이 mirror·G2 입력과 다름")
        return 1
    _, cb, cb_txt = cb_share(comp, comp_df, sites)
    print(f"[단계 완료] {cb_txt}", flush=True)
    if a.repro:
        check_core()
    else:
        Q8.check_rule()
    Q8.check_store()
    gate = TF.power_gate(on_ac_power())
    if gate == "멈춤" and not a.check_only:
        print(f"[중단] 전원 상태: {power_str()} → 학습하지 않음")
        return 3
    if gate == "경고":
        print("[경고] 전원 상태를 알 수 없음 (Windows 밖 등) → 확인 없이 계속한다", flush=True)
    print(f"[단계 완료] 전원: {power_str()}", flush=True)
    if not a.repro:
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
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    t0 = time.time()
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen[gen.ts <= TF.TRAIN_END]
    TR = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
    mask = ~TR[17].exclude.to_numpy()
    print(f"[단계 완료] 학습 프레임 준비 {fmt(time.time() - t0)}, 학습 {mask.sum():,}행 ({gen.ts.min()} ~ {gen.ts.max()})", flush=True)
    if not a.repro:                                  # E4 재현 (재현 경로는 run_all 해시 비교가 대신한다)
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
    cfg = TF.fx_cfg(spec["cfg"], TR, PR, sites)      # 안에서 결측 위치가 설계와 같은지 확인한다
    try:
        Q8.student_cfg(cfg)                          # 학생 피처 163열 해시 = G2, 교사 플래그·실측 열 없음
    except ValueError as e:
        print(f"[사전 확인 실패] 학생 cfg: {e}")
        return 1
    Q8.frames_clean(TR)
    Q8.frames_clean(PR)
    feats = P.feats_for(cfg)
    print(f"[단계 완료] G2 열 생성·결측 위치 확인 {fmt(time.time() - t1)}, 학생 입력 {len(feats)}열 해시 = G2, 학생 학습·추론 프레임에 실측 열 없음", flush=True)
    P.check_no_leak(feats, cfg, TR, PR, where="P8 제출 (학생)")
    print("[단계 완료] 누출 검사 통과 (학생 학습·추론 데이터, 기준 전일 17:00)", flush=True)
    av_dir = tempfile.gettempdir() if a.check_only else os.path.join(P.ROOT, "outputs")
    res = availability(cfg, TR, PR, mask, out=os.path.join(av_dir, f"availability_report_{name}.csv"))
    print_result(res, "평가 구간 가용성 검사 (학생)")
    if not res.ok or res.warnings:
        print("[중단] 평가 구간 가용성 실패 또는 경고 → 학습하지 않음")
        return 1
    print(f"[단계 완료] 평가 구간 가용성 검사 통과 (학생): 실패 없음, 경고 없음 | 학생 시드 {SEEDS}", flush=True)
    if PR[17].ts.min() < BEFORE or TR[17].ts.max() >= BEFORE:
        print(f"[사전 확인 실패] 학습·평가 시각 경계가 설계와 다름: 학습 최대 {TR[17].ts.max()}, 평가 최소 {PR[17].ts.min()}")
        return 1

    T, m, stats = Q8.teacher_frames(TR, sites, BEFORE)
    if not m.all():
        print("[사전 확인 실패] 교사 프레임이 학습 프레임 전체가 아님")
        return 1
    cfg_T = Q8.teacher_cfg(cfg, BEFORE)
    days = Q8.target_days(T[17].ts)
    tr = (~T[17].exclude).to_numpy()
    bounds = Q8.block_bounds(days, tr)
    block = Q8.block_of(days, bounds)
    cnt = Q8.block_check(block, days, tr)
    print(f"[단계 완료] 블록 확인 (TRAIN_END 이전 전체): 경계 {[str(b) for b in bounds]}, 학습 행 {cnt} (평균 ±10% 이내, 날짜 연속)", flush=True)
    Q8.obs_check(T, stats, BEFORE, cfg_T, cfg)
    if a.check_only:
        print("[--check-only] 사전 확인 통과, 학습하지 않고 끝낸다", flush=True)
        return 0

    def power_ok() -> bool:
        ok_ = TF.power_gate(on_ac_power()) != "멈춤"
        if not ok_:
            print(f"\n[중단] 학습 중 전원 끊김 ({power_str()}) → 종료. 끝난 저장본은 남음, --resume으로 이어서 가능", flush=True)
        return ok_
    stop = start_watchdog(check=power_ok, note=False)
    tp = teacher_file(name)
    meta_want = {"rule_commit": Q8.RULE_COMMIT, "seed": TEACHER_SEED, "obs": Q8.OBS, "bounds": [str(b) for b in bounds], "before": str(BEFORE),
                 "n_rows": int(len(T[17])), "feats_sha_student": C3.FEATS_SHA}
    if os.path.exists(tp):
        with open(C3.meta_path(tp), encoding="utf-8") as fh:
            tmeta = json.load(fh)
        x = pd.read_parquet(tp)
        x["ts"] = x.ts.dt.as_unit("us")
        yT = x.y_teacher.to_numpy(dtype="float32")
        if ({k: tmeta.get(k) for k in meta_want} != meta_want or not (x.site_id.equals(T[17].site_id) and x.ts.equals(T[17].ts))
                or Q8.arr_sha(yT) != tmeta["y_teacher_sha"]):
            print(f"[중단] 교사 OOF 저장본의 설정·행·값이 현재와 다름: {tp}")
            return 1
        print("  교사 OOF: 저장본 사용 (설정 같음)", flush=True)
    else:
        tw, p0 = time.time(), power_str()
        print(f"  교사 학습 시작: 시드 {TEACHER_SEED}, 블록 {Q8.N_BLOCKS}개 | {datetime.datetime.now():%H:%M:%S} | {p0}", flush=True)
        kwh_t, info = Q8.teacher_oof(cfg_T, T, block, tr, smp, TEACHER_SEED)
        yT = Q8.oof_util(kwh_t, T[17].cap.to_numpy())
        out_t = T[17][["site_id", "ts", "exclude"]].copy()
        out_t["block"] = block.astype("int8")
        out_t["y"] = T[17].y.to_numpy(dtype="float32")
        out_t["y_teacher"] = yT
        out_t["kwh_teacher"] = kwh_t
        out_t.to_parquet(tp, index=False)
        t = time.time() - tw
        tmeta = {**meta_want, "y_teacher_sha": Q8.arr_sha(yT), "train_rows_per_block": cnt, "blocks": info, "obs_stats": stats, "t_sec": round(t, 1),
                 "feats_teacher": len(P.feats_for(cfg_T))}
        with open(C3.meta_path(tp), "w", encoding="utf-8") as fh:
            json.dump(tmeta, fh, ensure_ascii=False, indent=1, default=str)
        for i in info:
            append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "model": "교사", "seed": TEACHER_SEED, "block": i["block"] + 1,
                               "train_rows": i["train_rows"], "pred_rows": i["rows"], "t_sec": i["t_sec"], "power_start": p0, "power_end": power_str()})
        print(f"[단계 완료] 교사 OOF 저장: 학습 {Q8.N_BLOCKS}회 {fmt(t)}, 행 {len(yT):,}, 실측 열 gain 비중 " + "/".join(str(i["obs_gain_share"]) for i in info), flush=True)
    del T
    y0 = Q8.set_student_y(TR, m, yT)
    trm = ~TR[17].exclude.to_numpy()
    if not np.array_equal(TR[17].y.to_numpy(dtype="float32")[trm], yT[trm]):
        print("[중단] 학생 학습 행의 y가 교사 OOF와 다름")
        return 1
    d = (yT[trm].astype("float64") - y0[trm].astype("float64")) * 100
    print(f"[단계 완료] 학생 정답 교체: 학습 {int(trm.sum()):,}행의 y ← ŷ_T (교사 시드 {TEACHER_SEED}). ŷ_T − y(설비용량 %) 평균 {d.mean():+.3f}, "
          f"절댓값 평균 {np.abs(d).mean():.3f}, p5 {np.percentile(d, 5):+.2f}, p95 {np.percentile(d, 95):+.2f}", flush=True)

    preds = {}
    now = {"model": "학생 (train_final G2 경로, 정답 = 교사 OOF)", "cfg": spec["cfg"], "n_feats": len(feats), "feats_sha": C3.feats_sha(feats),
           "teacher_y_sha": tmeta["y_teacher_sha"], "teacher_seed": TEACHER_SEED, "rule_commit": Q8.RULE_COMMIT, "availability_ok": True}
    for i, sd in enumerate(SEEDS):
        p_ = seed_file(name, sd)
        col = f"kwh_{sd}"
        if os.path.exists(p_):
            with open(C3.meta_path(p_), encoding="utf-8") as fh:
                saved = json.load(fh)
            x = pd.read_parquet(p_)
            if {k: saved.get(k) for k in now} != now or not x[["site_id", "ts"]].equals(base[["site_id", "ts"]]):
                print(f"[중단] 학생 시드 {sd} 저장본 설정·행이 현재와 다름")
                return 1
            preds[sd] = x[col].to_numpy(dtype="float64")
            print(f"  학생 시드 {sd}: 저장본 사용", flush=True)
            continue
        Q8.student_cfg(cfg)
        Q8.frames_clean(TR)
        Q8.frames_clean(PR)
        tw, p0 = time.time(), power_str()
        print(f"  학습 시작: 학생 시드 {sd} ({i + 1}/{len(SEEDS)}) | {datetime.datetime.now():%H:%M:%S} | {p0}", flush=True)
        c = {**cfg, "params": {**cfg.get("params", {}), "seed": sd}}          # train_final과 같은 시드 지정
        p = P.train_predict(c, TR, PR, mask, smp)
        base[["site_id", "ts"]].assign(**{col: p}).to_parquet(p_, index=False)
        t = time.time() - tw
        with open(C3.meta_path(p_), "w", encoding="utf-8") as fh:
            json.dump({**now, "seed": sd, "t_sec": round(t, 1)}, fh, ensure_ascii=False, indent=1, default=str)
        append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "model": "학생", "seed": sd, "block": "",
                           "train_rows": int(mask.sum()), "pred_rows": len(p), "t_sec": round(t, 1), "power_start": p0, "power_end": power_str()})
        print(f"[단계 완료] 학생 시드 {sd} 저장 ({i + 1}/{len(SEEDS)}): 학습+예측 {fmt(t)}", flush=True)
        preds[sd] = np.asarray(p, dtype="float64")
    stop.set()
    TR[17]["y"] = y0
    kwh = np.median(np.vstack([preds[sd] for sd in SEEDS]), axis=0)
    base.assign(kwh=kwh).to_parquet(f"{P.PROC}/test_pred_sites_{name}.parquet", index=False)
    st = group_forecast(base, kwh, comp)
    out = blend_forecast(st, cb)                      # 0.5 × 학생 + 0.5 × CatBoost (cv3_p3.blend, 비율 고정)
    print(f"연간 합계 (MWh): 학생 {st.forecast_kwh.sum() / 1000:,.1f}, CatBoost {cb.forecast_kwh.sum() / 1000:,.1f}, 결합 {out.forecast_kwh.sum() / 1000:,.1f} (모두 DG 전)", flush=True)
    dst = os.path.join(SUB, name)
    os.makedirs(dst, exist_ok=True)
    r_ = save_submission(dst, out, comp_df, sites)
    rc = 0 if r_.ok and not check(dst) else 1
    cfg_log = {**spec["cfg"], "blend": "P8"}
    with open(LOG, "a", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerow([datetime.date.today().isoformat(), f"outputs/submissions/{name}/",
                                 f"[P8] {C3.BLEND_WEIGHT} × 증류 학생(G2 163열, 정답 = 교사 OOF, 교사 시드 {TEACHER_SEED}, 학생 시드 {SEEDS} 중앙값) + "
                                 f"{1 - C3.BLEND_WEIGHT} × CatBoost({CB_SRC}의 시드 5개 중앙값) | cfg={json.dumps(cfg_log, ensure_ascii=False)} | "
                                 f"구성={CB_SRC} composition 그대로 | 전체기간 재학습 | 생성만(미제출)", "NA", "통과" if rc == 0 else "실패"])
    print(f"{name}: 종료 코드 {rc}, forecast SHA256 {file_upper_sha(os.path.join(dst, 'forecast.csv'))}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
