"""[P3-THREAD] CatBoost 스레드 수 점검. 규칙: docs/RUNBOOK.md [P3-THREAD] (2026-11-06 01:46 점검 전 고정, 결과 확인 전).

    python src/diag_p3_threads.py --no-other-training

fold2·S1·시드 2024를 thread_count 4로 한 번 학습해, thread_count 8로 저장한 예측과 비교한다. 다른 설정·입력·학습 행은 [P3-SCREEN]과 같다.
보고: 값 배열 바이트 일치 여부, 다른 행 수, 최대 절대 차이(kWh), 시드 하나의 mirror 묶음 합 + DG 뒤 fold2 W 차이.
결과가 저장본과 달라도 설정과 제출 파일은 바꾸지 않고 REPRODUCE 한계에 적기만 한다. 8회차는 thread_count 8로 이미 제출됐기 때문이다. 판정·리더보드 비교·운영 모델 결정에 쓰지 않는다.
피처 생성 시각: src/cv3_p3.py 머리말과 같다 (입력은 G2 163열 그대로). 학습 구간 실적과 train SMP만 쓰고 평가 구간 실적·SMP는 읽지 않는다.
저장 (덮어쓰지 않음): data/processed/cv3_p3thread_S1_fold2_2024_t4.parquet, outputs/p3_thread_check.json. 제출 파일은 건드리지 않는다.
"""
from __future__ import annotations
import argparse, datetime, hashlib, json, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import leakcheck as LC
from validate import OUTD
from cv3 import FOLDS
from cv3_seedsets import fmt
from cv3_blend_seedsets import on_ac_power, power_str
from cv3_fx import FX_FEATS, attach_fx, dg_params, make_cfg as fx_make_cfg, start_watchdog
from gfs_features import add_g2_to_cfg, add_to_cfg
import cv3_p3 as C
import train_final as TF

THREADS = 4
SET, FOLD, SEED = "S1", "fold2", 2024
OUT_PRED = f"{P.PROC}/cv3_p3thread_{SET}_{FOLD}_{SEED}_t{THREADS}.parquet"
OUT_JSON = f"{OUTD}/p3_thread_check.json"


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    """두 예측 배열 비교. 길이가 다르면 ValueError."""
    a, b = np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")
    if a.shape != b.shape:
        raise ValueError(f"길이가 다름: {a.shape}, {b.shape}")
    d = np.abs(a - b)
    return {"same": a.tobytes() == b.tobytes(), "n_diff": int((a != b).sum()), "max_abs": float(d.max()), "rows": int(len(a)),
            "sha_saved": hashlib.sha256(a.tobytes()).hexdigest(), "sha_new": hashlib.sha256(b.tobytes()).hexdigest()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-other-training", action="store_true", help="다른 세션의 학습이 없음을 확인했다는 표시 (필수)")
    a = ap.parse_args()
    if not a.no_other_training:
        print("[중단] --no-other-training 없음: 다른 세션의 학습이 없음을 먼저 확인한다")
        return 2
    exist = [p for p in (OUT_PRED, OUT_JSON) if os.path.exists(p)]
    if exist:
        print(f"[중단] 이미 있는 출력 (덮어쓰지 않음): {exist}")
        return 2
    saved_path = C.seed_path(SET, FOLD, SEED)
    if not os.path.exists(saved_path):
        print(f"[중단] 저장본 없음: {saved_path}")
        return 1
    if on_ac_power() is not True:
        print(f"[중단] 전원 상태: {power_str()} → 학습하지 않음")
        return 3
    print(f"전원: {power_str()} | 버전: {C.check_versions()}", flush=True)
    C.check_store()
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    t0 = time.time()
    gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
    gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
    src_tr = attach_fx(F, "train", sites)
    _, PR = TF.test_frames(sites)
    src_te = attach_fx(PR, "test", sites)
    cfg = fx_make_cfg({k: LC.mx(src_tr[k], src_te[k]) for k in FX_FEATS})
    cfg = add_to_cfg(cfg, F, PR)
    cfg = add_g2_to_cfg(cfg, F, PR)
    feats = P.feats_for(cfg)
    if len(feats) != C.N_G2 or C.feats_sha(feats) != C.FEATS_SHA:
        print(f"[중단] 입력 {len(feats)}열이 P3와 다름")
        return 1
    del PR
    print(f"프레임 준비 {fmt(time.time() - t0)}, 입력 {len(feats)}열이 P3와 같음", flush=True)

    _, start, end = next(x for x in FOLDS if x[0] == FOLD)
    stop = start_watchdog(check=lambda: on_ac_power() is True, note=False)
    print(f"학습 시작: {SET} {FOLD} 시드 {SEED}, thread_count {THREADS} | {datetime.datetime.now():%H:%M:%S}", flush=True)
    va, m, _, timer, n = C.run_seed(cfg, SEED, F, gen_raw, start, end, smp, fit_fn=lambda X, y, w, seed: C.cb_fit(X, y, w, seed, thread_count=THREADS))
    stop.set()
    bad = C.resolved_problems(C.model_params(m), {**C.CB_RESOLVED, "random_seed": SEED, "thread_count": THREADS})
    if bad:
        print(f"[중단] 학습된 모델의 설정이 다름: {bad}")
        return 1
    va.to_parquet(OUT_PRED, index=False)
    col = f"kwh_{SEED}"
    saved = pd.read_parquet(saved_path)
    if not saved[["site_id", "ts"]].equals(va[["site_id", "ts"]]):
        print("[중단] 저장본과 행이 다름")
        return 1
    res = compare(saved[col].to_numpy(), va[col].to_numpy())
    par = dg_params(sites, cap)
    w_saved = C.bundle_seed(saved, col, FOLD, par, mirror, cap, smp, smp_df)[2]["W"]
    w_new = C.bundle_seed(va, col, FOLD, par, mirror, cap, smp, smp_df)[2]["W"]
    res.update({"thread_count_saved": C.CB_PARAMS["thread_count"], "thread_count_new": THREADS, "set": SET, "fold": FOLD, "seed": SEED, "train_rows": n,
                "t_sec": round(timer["fit"] + timer["predict"], 1), "W_saved": float(w_saved), "W_new": float(w_new), "dW": float(w_new - w_saved)})
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print(f"\n[P3-THREAD] thread_count {C.CB_PARAMS['thread_count']} 저장본 vs thread_count {THREADS} ({SET} {FOLD} 시드 {SEED}, {res['rows']:,}행, 학습+예측 {fmt(res['t_sec'])})")
    print(f"값 배열 바이트: {'같음' if res['same'] else '다름'}, 다른 행 {res['n_diff']:,}개, 최대 절대 차이 {res['max_abs']:.6g} kWh")
    print(f"시드 하나 + mirror + DG 뒤 fold2 W: 저장본 {w_saved:,.0f}원, 이번 {w_new:,.0f}원, 차이 {w_new - w_saved:+,.0f}원")
    print("처리: 설정과 제출 파일은 바꾸지 않는다. REPRODUCE 한계에 적는다 ([P3-THREAD])")
    return 0


if __name__ == "__main__":
    sys.exit(main())
