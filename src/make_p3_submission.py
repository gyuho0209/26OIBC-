"""[P3] 결합 제출 파일(DG 전) 생성. 규칙: CLAUDE.md [P3-SUB] (2026-11-05 19:56 고정). 판정이 리더보드 후보이고 A ≤ −1.2M일 때만, 사용자 승인 뒤 실행한다.

    python src/make_p3_submission.py --no-other-training            # e4csfxgrc5_mirror 생성
    python src/make_p3_submission.py --no-other-training --resume   # 저장된 시드는 읽어서 쓰고 남은 시드만 학습 (사전 확인은 다시 함)
    python src/make_dg_submission.py --src e4csfxgrc5_mirror --name e4csfxgrc5_mirror_dg   # 그다음 [DG-final]
    python src/check_fx_sub.py e4csfxgrc5_mirror_dg --preset P3     # [P3-SUB] 조건 검사
    python src/make_p3_submission.py --repro                        # run_all --with-p3 재현 경로. 아래 "재현 경로" 참고
    python src/make_p3_submission.py --repro --check-only --name <이름>   # 학습 없이 사전 확인까지만 (시험용, 파일을 만들지 않는다)

계산: forecast_kwh = 0.5 × e4csfxgr5_mirror + 0.5 × CatBoost(시드 7·42·123·2024·31337의 발전소별 중앙값 → 구성 그대로 묶음 합). 비율과 설정은 고정이고 인자로 바꿀 수 없다.
G2 발전소 모델은 다시 학습하지 않는다. e4csfxgr5_mirror/forecast.csv의 SHA256이 기록과 다르면 만들지 않는다.
학습은 train_final의 F1 경로와 같은 프레임·같은 cfg(config/csfxg2_cfg.json)이고 pipeline.train_predict 안의 fit만 CatBoost로 바꾼다 (cv3_p3.train_predict_cb).
피처 생성 시각: src/cv3_p3.py 머리말과 같다. 예보 열은 D-1 10·17시 발행, 태양 계산은 수식, 달력은 ts, G1·G2 열은 src/gfs_features.py(−665분), F1 열은 src/cv3_fx.py 머리말. 학습은 TRAIN_END 이전 실적과 train SMP만 쓴다. 평가 구간 실적·SMP는 읽지 않는다.
--no-other-training: 다른 세션의 학습이 없음을 세션 목록과 사용자 확인으로 확인했다는 표시. 없으면 학습하지 않는다.

사전 확인 (하나라도 실패하면 학습하지 않는다): [P3-SUB] 생성 기준(experiment_log), 입력 해시, 규칙·권역 표·버전·CatBoost 설정, GFS manifest, 전원, selftest 전체 일치, E4 시드 42 fold1 재현,
  결측 위치(fx_cfg 안), 입력 163열이 cv3_p3 저장본과 같음, 누출 검사, 평가 구간 가용성 검사(실패·경고 없음).
재현 경로 (--repro): 새 폴더에는 실험 기록·저장본이 없을 수 있어 그것에 기대는 확인을 건너뛴다: 생성 기준, 규칙 문구·권역 표 커밋 대조(git), selftest(DG 단계가 대신함), E4 재현(run_all 해시 비교가 대신함), cv3_p3 저장본 비교(입력 열 해시 FEATS_SHA로 대체).
  입력 해시, 권역 표 점검, 버전·CatBoost 설정, GFS manifest, 전원, 결측 위치, 누출 검사, 가용성 검사는 그대로 한다. --no-other-training은 없어도 된다 (run_all을 돌리는 사람이 다른 학습이 없음을 확인한다).
학습 중: 15초마다 전원을 확인하고, 배터리로 확인되면 종료 코드 3으로 끝낸다. 끝난 시드 저장본은 남는다 (--resume).
출력: outputs/submissions/<이름>/{forecast.csv, composition.csv}, data/processed/test_pred_cb_<이름>_seed<시드>.parquet·.json, data/processed/test_pred_sites_<이름>.parquet(CatBoost 발전소별 중앙값),
  outputs/p3_final_times.csv, outputs/availability_report_<이름>.csv, outputs/submission_log.csv 한 줄 ("생성만(미제출)", cfg에 "blend": "P3").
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
from cv3_seedsets import fmt, pred_path
from cv3_blend_seedsets import on_ac_power, power_str
from cv3_fx import REPRO_LOG, REPRO_REF_M, append_csv, start_watchdog
from make_p2_submission import ts_text
import cv3_p3 as C
import train_final as TF

SRC = "e4csfxgr5_mirror"
SRC_SHA256 = "6D58DBACF8D0F6D907FE8A18158678E783D20377539BF79368259B999CFACC0D"
DST = "e4csfxgrc5_mirror"
SEEDS = [7, 42, 123, 2024, 31337]
SUB = os.path.join(P.ROOT, "outputs", "submissions")
LOG = os.path.join(P.ROOT, "outputs", "submission_log.csv")
TIMES = os.path.join(P.ROOT, "outputs", "p3_final_times.csv")
CFG = os.path.join(P.ROOT, "config", "csfxg2_cfg.json")


def seed_file(name: str, seed: int) -> str:
    return f"{P.PROC}/test_pred_cb_{name}_seed{seed}.parquet"


def group_forecast(base: pd.DataFrame, kwh: np.ndarray, comp: pd.Series) -> pd.DataFrame:
    """발전소별 예측 → [group, ts 문자열, forecast_kwh]. train_final과 같은 집계·정렬·시각 형식."""
    f = (base.assign(kwh=kwh).assign(group=base.site_id.map(comp))
         .groupby(["group", "ts"], as_index=False).kwh.sum()
         .rename(columns={"kwh": "forecast_kwh"}).sort_values(["group", "ts"]))
    f["ts"] = ts_text(f.ts)
    return f


def blend_forecast(fc: pd.DataFrame, cb: pd.DataFrame) -> pd.DataFrame:
    """fc = G2 [group, ts 문자열, forecast_kwh], cb = CatBoost의 같은 형식. 행 순서를 유지한다. 키가 겹치거나 빠지면 멈춘다 (cv3_p3.blend가 NaN을 막는다)."""
    m = fc[["group", "ts"]].merge(cb[["group", "ts", "forecast_kwh"]].rename(columns={"forecast_kwh": "c"}), on=["group", "ts"], how="left", validate="one_to_one")
    assert m[["group", "ts"]].equals(fc[["group", "ts"]].reset_index(drop=True)), "행 순서가 바뀜"
    assert len(cb) == len(fc), f"CatBoost 행 {len(cb):,}개 ≠ G2 행 {len(fc):,}개"
    return fc.assign(forecast_kwh=C.blend(fc.forecast_kwh.to_numpy(dtype="float64"), m.c.to_numpy(dtype="float64")))


def file_upper_sha(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest().upper()


def precheck_files(name: str, resume: bool) -> str | None:
    """데이터를 읽기 전에 멈출 이유. 없으면 None."""
    dst = os.path.join(SUB, name)
    if os.path.exists(dst):
        return f"출력 폴더가 이미 있음 (덮어쓰지 않음): {dst}"
    site = f"{P.PROC}/test_pred_sites_{name}.parquet"
    if os.path.exists(site):
        return f"발전소별 예측이 이미 있음 (덮어쓰지 않음): {site}"
    seeds = [p for sd in SEEDS if os.path.exists(p := seed_file(name, sd))]
    if seeds and not resume:
        return f"시드 저장본이 이미 있음 (덮어쓰지 않음, 이어서 하려면 --resume): {seeds}"
    return None


def check_feats(feats: list[str], repro: bool) -> str | None:
    """입력 열이 P3 판정 때와 같은지. 재현 경로는 고정 해시로, 실험 경로는 cv3_p3 저장본 설정까지 비교한다. 문제가 있으면 설명을 돌려준다."""
    if len(feats) != C.N_G2 or C.feats_sha(feats) != C.FEATS_SHA:
        return f"입력 {len(feats)}열의 이름·순서가 P3 판정과 다름"
    if repro:
        return None
    with open(C.meta_path(pred_path(C.TAG, C.SCREEN_SET, C.SCREEN_FOLD)), encoding="utf-8") as fh:
        bad = C.reuse_problems(json.load(fh), C.meta_now(feats))
    return f"cv3_p3 저장본과 다름: {bad}" if bad else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=DST)
    ap.add_argument("--no-other-training", action="store_true", help="다른 세션의 학습이 없음을 확인했다는 표시 (학습할 때 필수)")
    ap.add_argument("--resume", action="store_true", help="저장된 시드는 읽어서 쓰고 남은 시드만 학습")
    ap.add_argument("--repro", action="store_true", help="run_all 재현 경로: 실험 기록·저장본·git에 기대는 확인을 건너뜀")
    ap.add_argument("--check-only", action="store_true", help="사전 확인까지만 하고 학습하지 않음. 파일을 만들지 않는다")
    a = ap.parse_args()
    if not (a.no_other_training or a.repro):
        print("[사전 확인 실패] --no-other-training 없음: 다른 세션의 학습이 없음을 먼저 확인한다")
        return 2
    why = precheck_files(a.name, a.resume)
    if why:
        print(f"[중단] {why}")
        return 2
    log_df = None
    if a.repro:
        print("[재현 경로] 생성 기준·규칙 문구·selftest·E4 재현·저장본 비교를 건너뜀 (머리말 참고)", flush=True)
    else:
        log_df = pd.read_csv(f"{OUTD}/experiment_log.csv")
        ok, txt = C.gate_from_log(log_df)
        print(f"[P3-SUB] 생성 기준: {txt}", flush=True)
        if not ok:
            print("[중단] [P3-SUB] 생성 기준을 못 넘음 → 만들지 않음")
            return 1
    src, dst = os.path.join(SUB, SRC), os.path.join(SUB, a.name)
    got = file_upper_sha(os.path.join(src, "forecast.csv"))
    if got != SRC_SHA256:
        print(f"[중단] {SRC}/forecast.csv 해시가 기록과 다름: {got}")
        return 1
    print(f"[단계 완료] 입력 {SRC}/forecast.csv SHA256 일치: {got}", flush=True)
    if a.repro:
        C.check_core()
    else:
        C.check_rule()
    C.check_store()
    gate = TF.power_gate(on_ac_power())
    if gate == "멈춤" and not a.check_only:          # --check-only는 학습하지 않으므로 전원 상태만 알린다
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
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    comp_df = pd.read_csv(os.path.join(src, "composition.csv"))
    comp = comp_df.set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    t0 = time.time()
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen[gen.ts <= TF.TRAIN_END]
    TR = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
    mask = ~TR[17].exclude.to_numpy()
    print(f"[단계 완료] 학습 프레임 준비 {fmt(time.time() - t0)}, 학습 {mask.sum():,}행 ({gen.ts.min()} ~ {gen.ts.max()})", flush=True)

    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    if not comp.sort_index().equals(mirror.sort_index()):
        print("[사전 확인 실패] 입력 구성이 mirror와 다름")
        return 1
    if not a.repro:                                  # E4 재현: 설치 뒤에도 기존 경로가 같은 값을 내는지 (재현 경로는 run_all 해시 비교가 대신한다)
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
    feats = P.feats_for(cfg)
    why = check_feats(feats, a.repro)
    if why:
        print(f"[사전 확인 실패] {why}")
        return 1
    print(f"[단계 완료] G2 열 생성·결측 위치 확인 {fmt(time.time() - t1)}, 입력 {len(feats)}열이 P3 판정과 같음", flush=True)
    P.check_no_leak(feats, cfg, TR, PR, where="P3 제출")
    print("[단계 완료] 누출 검사 통과", flush=True)
    av_dir = tempfile.gettempdir() if a.check_only else os.path.join(P.ROOT, "outputs")     # --check-only는 저장소에 파일을 남기지 않는다
    res = availability(cfg, TR, PR, mask, out=os.path.join(av_dir, f"availability_report_{a.name}.csv"))
    print_result(res, "평가 구간 가용성 검사")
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
            print(f"\n[중단] 학습 중 전원 끊김 ({power_str()}) → 종료. 끝난 시드 저장본은 남음, --resume으로 이어서 가능", flush=True)
        return ok_
    stop = start_watchdog(check=power_ok, note=False)
    preds = {}
    now = C.meta_now(feats)
    for i, sd in enumerate(SEEDS):
        p_ = seed_file(a.name, sd)
        col = f"kwh_{sd}"
        if os.path.exists(p_):
            with open(C.meta_path(p_), encoding="utf-8") as fh:
                bad = C.reuse_problems(json.load(fh), now)
            if bad:
                print(f"[중단] 시드 {sd} 저장본 설정이 현재와 다름: {bad}")
                return 1
            x = pd.read_parquet(p_)
            if not x[["site_id", "ts"]].equals(base[["site_id", "ts"]]):
                print(f"[중단] 시드 {sd} 저장본 행이 다름")
                return 1
            preds[sd] = x[col].to_numpy(dtype="float64")
            print(f"  시드 {sd}: 저장본 사용", flush=True)
            continue
        tw, p0 = time.time(), power_str()
        print(f"  학습 시작: 시드 {sd} ({i + 1}/{len(SEEDS)}) | {datetime.datetime.now():%H:%M:%S} | {p0}", flush=True)
        p, m, feats_m, timer = C.train_predict_cb(cfg, TR, PR, mask, smp, sd)
        resolved = C.model_params(m)
        bad = C.resolved_problems(resolved, {**C.CB_RESOLVED, "random_seed": sd})
        if bad or feats_m != feats:
            print(f"[중단] 학습된 모델이 규칙과 다름: {bad}")
            return 1
        base[["site_id", "ts"]].assign(**{col: p}).to_parquet(p_, index=False)
        t = timer["fit"] + timer["predict"]
        with open(C.meta_path(p_), "w", encoding="utf-8") as fh:
            json.dump({**now, "seed": sd, "resolved": resolved, "t_sec": round(t, 1)}, fh, ensure_ascii=False, indent=1, default=str)
        sec, p1 = time.time() - tw, power_str()
        append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "name": a.name, "seed": sd, "train_rows": int(mask.sum()),
                           "fit_sec": round(timer["fit"], 1), "predict_sec": round(timer["predict"], 1), "t_sec": round(t, 1), "wall_sec": round(sec, 1),
                           "power_start": p0, "power_end": p1})
        print(f"[단계 완료] 시드 {sd} 저장 ({i + 1}/{len(SEEDS)}): 학습+예측 {fmt(t)} (학습 {fmt(timer['fit'])}, 예측 {fmt(timer['predict'])}), 전체 {fmt(sec)}, 전원 {p0}→{p1}", flush=True)
        preds[sd] = np.asarray(p, dtype="float64")
    stop.set()
    kwh = np.median(np.vstack([preds[sd] for sd in SEEDS]), axis=0)
    base.assign(kwh=kwh).to_parquet(f"{P.PROC}/test_pred_sites_{a.name}.parquet", index=False)
    cb = group_forecast(base, kwh, comp)
    fc = pd.read_csv(os.path.join(src, "forecast.csv"), dtype={"ts": str})
    out = blend_forecast(fc, cb)
    print(f"연간 합계 (MWh): G2 {fc.forecast_kwh.sum() / 1000:,.1f}, CatBoost {cb.forecast_kwh.sum() / 1000:,.1f}, 결합 {out.forecast_kwh.sum() / 1000:,.1f} (모두 DG 전)", flush=True)
    os.makedirs(dst, exist_ok=True)
    r_ = save_submission(dst, out, comp_df, sites)
    rc = 0 if r_.ok and not check(dst) else 1
    cfg_log = {**spec["cfg"], "blend": "P3"}
    with open(LOG, "a", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerow([datetime.date.today().isoformat(), f"outputs/submissions/{a.name}/",
                                 f"[P3] {C.BLEND_WEIGHT} × {SRC} + {1 - C.BLEND_WEIGHT} × CatBoost {C.PINS['catboost']} | cfg={json.dumps(cfg_log, ensure_ascii=False)} | "
                                 f"구성={SRC} composition 그대로 | 전체기간 재학습 | CatBoost 시드 {SEEDS} 중앙값 | 생성만(미제출)", "NA", "통과" if rc == 0 else "실패"])
    print(f"{a.name}: 종료 코드 {rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
