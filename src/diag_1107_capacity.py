"""D1 학습 곡선 진단 (2026-11-07, 사용자 지시, 판정에 쓰지 않음). 규칙·운영 모델·제출 파일·저장 예측은 바꾸지 않고 experiment_log에 쓰지 않는다.

    python src/diag_1107_capacity.py --no-other-training

fold3·S1·시드 2024에서 두 모델을 한 번씩 학습하고, 중간 시점 예측으로 단독+DG W를 낸다. 다른 설정은 저장 예측과 같다.
  (a) G2 LightGBM: 2400라운드 학습 → 300·600·900·1200·1800·2400라운드 시점 예측(num_iteration). 600 시점이 cv3g2 저장본 kwh_2024와 1e-6 kWh 이내인지 확인.
  (b) P3 CatBoost: 3000회 학습 → 600·1200·1800·2400·3000회 시점 예측(ntree_end). 1200 시점이 cv3p3 저장본(E4csF1G2cb) kwh_2024와 같은지 확인.
학습은 pipeline.train_predict 안의 fit만 바꾼 hook으로 한다(목표·가중치·학습 행·클립·야간 0은 같은 코드). 첫 호출에서 한 번 학습하고,
같은 모델을 시점만 바꿔 다시 예측한다. pipeline.py는 고치지 않는다.
단독+DG W = 시드 하나 예측 → mirror 묶음 합 → DG(cv3_dg s·t̄) → W (cv3_p3.bundle_seed).
피처 생성 시각·원천 종류: 입력은 G2 163열 그대로(cv3_p3 머리말). 새 피처·외부 자료·다운로드 없음. 예측은 저장하지 않는다.
--no-other-training: 다른 세션의 학습이 없음을 확인했다는 표시. 없으면 학습하지 않는다. 학습 중 15초마다 전원을 확인하고 끊기면 종료 코드 3.
출력: outputs/diag_1107_capacity.txt (집계만, 원본 행 없음)
"""
from __future__ import annotations
import argparse, datetime, gc, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE
from validate import OUTD
from cv3 import FOLDS
from cv3_seedsets import fmt, load_saved
from cv3_blend_seedsets import on_ac_power, power_str
from cv3_fx import FX_FEATS, attach_fx, dg_params, make_cfg as fx_make_cfg, start_watchdog
import cv3_p3 as C3
from gfs_features import MANIFEST_SHA256, add_g2_to_cfg, add_to_cfg, manifest_sha

M_ = 1e6
SET, FOLD, SEED = "S1", "fold3", 2024
G2_TAG, CB_TAG = "E4csF1G2", C3.TAG
LGB_TOTAL, LGB_POINTS, LGB_REF = 2400, [300, 600, 900, 1200, 1800, 2400], 600
CB_TOTAL, CB_POINTS, CB_REF = 3000, [600, 1200, 1800, 2400, 3000], 1200
TOL_KWH = 1e-6
MID = [11, 12, 13, 14, 15]
OUT = f"{OUTD}/diag_1107_capacity.txt"


def frames(sites, smp):
    """G2 학습 프레임과 cfg (cv3_p11.precheck와 같은 순서). 피처 이름·순서가 G2와 다르면 멈춘다."""
    import train_final as TF
    import leakcheck as LC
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
    if len(feats) != C3.N_G2 or C3.feats_sha(feats) != C3.FEATS_SHA:
        sys.exit("[중단] G2 피처 이름·순서가 저장 예측과 다름")
    P.check_no_leak(feats, cfg, F, PR, where="D1")
    del PR
    gc.collect()
    return F, gen_raw, cfg


class AtPoint:
    """학습한 모델 하나를 시점 k까지만 써서 예측한다."""
    def __init__(self, m, kind: str, k: int):
        self.m, self.kind, self.k = m, kind, k

    def predict(self, X):
        if self.kind == "lgb":
            return self.m.predict(X, num_iteration=self.k)
        return self.m.predict(X, ntree_end=self.k)


def curve(kind: str, cfg, F, gen_raw, smp, start, end, total: int, points: list[int]) -> tuple[dict, float, object]:
    """한 번 학습하고 시점별 예측(PR 행 순서 → 저장 예측과 같은 형식의 va)을 돌려준다. 반환 ({시점: va}, 학습 초, 모델)."""
    ts = F[17].ts
    tr_mask = ((ts < start) & ~F[17].exclude).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    day = PR[17][["site_id", "ts"]].copy()
    va0 = gen_raw[(gen_raw.ts >= start) & (gen_raw.ts <= end)].reset_index(drop=True)
    cache, state = {}, {"k": None}
    orig = P.fit

    def hook(X, y, w=None, objective="l1", params=None, n_rounds=None):
        if objective != "l1" or n_rounds != P.N_ROUNDS or params != {"seed": SEED}:
            raise ValueError(f"설정이 저장 예측 경로와 다름: objective={objective}, n_rounds={n_rounds}, params={params}")
        if "m" not in cache:
            t0 = time.time()
            if kind == "lgb":
                m = orig(X, y, w, objective=objective, params=params, n_rounds=total)
                if m.current_iteration() != total:
                    raise ValueError(f"LightGBM 반복 수 {m.current_iteration()} ≠ {total}")
            else:
                m = C3.cb_fit(X, y, w, SEED, iterations=total)
                bad = C3.resolved_problems(C3.model_params(m), {**C3.CB_RESOLVED, "iterations": total, "random_seed": SEED})
                if bad or m.tree_count_ != total:
                    raise ValueError(f"CatBoost 설정이 P3와 다름: {bad}, 나무 {m.tree_count_}")
            cache.update(m=m, sec=time.time() - t0, shape=X.shape)
        elif X.shape != cache["shape"]:
            raise ValueError("두 번째 호출의 학습 행이 첫 호출과 다름")
        return AtPoint(cache["m"], kind, state["k"])

    out = {}
    P.fit = hook
    try:
        for k in points:
            state["k"] = k
            col = f"kwh_{SEED}"
            p = P.train_predict({**cfg, "params": {"seed": SEED}}, F, PR, tr_mask, smp)
            va = va0.merge(day.assign(**{col: p}), on=["site_id", "ts"], how="left")
            va[[col]] = va[[col]].fillna(0.0)
            out[k] = va[["site_id", "ts", "energy", col]]
            print(f"  {kind} {k} 시점 예측 완료", flush=True)
    finally:
        P.fit = orig
    if P.fit.__name__ != "fit":
        sys.exit("[중단] pipeline.fit이 원래 함수로 돌아오지 않음")
    return out, cache["sec"], cache["m"]


def max_diff(va: pd.DataFrame, saved: pd.DataFrame) -> float:
    col = f"kwh_{SEED}"
    if not (va.site_id.equals(saved.site_id) and va.ts.equals(saved.ts)):
        sys.exit("[중단] 저장 예측과 행(site_id, ts)이 다름")
    return float(np.abs(va[col].to_numpy(dtype="float64") - saved[col].to_numpy(dtype="float64")).max())


def w_parts(va, par, mirror, cap, smp, smp_df) -> tuple[float, float]:
    """(단독+DG W, 그중 ts 11~15 W). 전체 W는 settle, 한낮은 같은 식의 행 합."""
    g, fc, res, _ = C3.bundle_seed(va, f"kwh_{SEED}", FOLD, par, mirror, cap, smp, smp_df)
    row = PENALTY_RATE * g.ts.map(smp).to_numpy() * k_of(g.ts) * np.abs(fc - g.actual.to_numpy())
    if abs(row.sum() - res["W"]) >= 1.0:
        sys.exit(f"[중단] 행 합 W와 settle W가 다름 ({row.sum() - res['W']:+,.3f}원)")
    return float(res["W"]), float(row[g.hour.isin(MID).to_numpy()].sum())


def table(name: str, res: dict, ref: int, unit: str) -> list[str]:
    w0, m0 = res[ref]
    best = min(res, key=lambda k: res[k][0])
    lines = [f"  {unit:>6} | 단독+DG W (M) | {ref} 대비 ΔW (M) | 한낮(ts 11~15) {ref} 대비 ΔW (M)"]
    for k, (w, m) in res.items():
        lines.append(f"  {k:>6} | {w / M_:13.3f} | {(w - w0) / M_:+15.3f} | {(m - m0) / M_:+27.3f}" + ("  ← 최저" if k == best else ""))
    lines.append(f"  최저 시점: {best}{unit} (W {res[best][0] / M_:.3f}M, {ref} 대비 {(res[best][0] - w0) / M_:+.3f}M)")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-other-training", action="store_true", help="다른 세션의 학습이 없음을 확인했다는 표시 (필수)")
    a = ap.parse_args()
    if not a.no_other_training:
        sys.exit("[중단] --no-other-training 없음: 다른 세션의 학습이 없음을 먼저 확인한다")
    if on_ac_power() is not True:
        sys.exit(f"[중단] 전원 상태: {power_str()}")
    if manifest_sha() != MANIFEST_SHA256:
        sys.exit("[중단] GFS manifest.csv SHA256이 다름")
    t_all = time.time()
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    par = dg_params(sites, cap)
    _, start, end = next(x for x in FOLDS if x[0] == FOLD)
    C3.check_versions()
    C3.check_settings()
    t0 = time.time()
    F, gen_raw, cfg = frames(sites, smp)
    t_frame = time.time() - t0
    print(f"프레임 준비 {fmt(t_frame)} | 전원 {power_str()}", flush=True)

    def chk():
        ok = on_ac_power() is True
        if not ok:
            print(f"\n[중단] 학습 중 전원 끊김 ({power_str()}) → 종료 코드 3", flush=True)
        return ok
    start_watchdog(check=chk, note=False)

    saved_g2 = load_saved(G2_TAG, SET, FOLD)[["site_id", "ts", "energy", f"kwh_{SEED}"]]
    saved_cb = load_saved(CB_TAG, SET, FOLD)[["site_id", "ts", "energy", f"kwh_{SEED}"]]
    ref_g2, ref_cb = w_parts(saved_g2, par, mirror, cap, smp, smp_df), w_parts(saved_cb, par, mirror, cap, smp, smp_df)
    n_tr = int(((F[17].ts < start) & ~F[17].exclude).sum())

    t1 = time.time()
    p0 = power_str()
    lg, sec_lg, _ = curve("lgb", cfg, F, gen_raw, smp, start, end, LGB_TOTAL, LGB_POINTS)
    wall_lg = time.time() - t1
    d_lg = max_diff(lg[LGB_REF], saved_g2)
    res_lg = {k: w_parts(v, par, mirror, cap, smp, smp_df) for k, v in lg.items()}
    del lg
    gc.collect()
    print(f"LightGBM 끝: 학습 {fmt(sec_lg)}, 600 시점 최대 차이 {d_lg:.1e} kWh", flush=True)

    t2 = time.time()
    cb, sec_cb, _ = curve("cb", cfg, F, gen_raw, smp, start, end, CB_TOTAL, CB_POINTS)
    wall_cb = time.time() - t2
    d_cb = max_diff(cb[CB_REF], saved_cb)
    res_cb = {k: w_parts(v, par, mirror, cap, smp, smp_df) for k, v in cb.items()}
    del cb
    gc.collect()
    p1 = power_str()
    print(f"CatBoost 끝: 학습 {fmt(sec_cb)}, 1200 시점 최대 차이 {d_cb:.1e} kWh", flush=True)

    ok_lg, ok_cb = d_lg <= TOL_KWH, d_cb <= TOL_KWH
    L = [f"D1 학습 곡선 진단 ({datetime.datetime.now():%Y-%m-%d %H:%M}, 판정에 쓰지 않음, experiment_log 기록 없음)",
         f"조건: {FOLD}·{SET}·시드 {SEED}, 입력 G2 {C3.N_G2}열(피처 해시 = G2), cs 목표·가중치·학습 행·mirror·DG는 저장 예측과 같다. 예측은 저장하지 않았다.",
         f"학습 행 {n_tr:,}개, 검증 {start:%Y-%m-%d %H:%M} ~ {end:%Y-%m-%d %H:%M}. 단독+DG W = 시드 하나 예측 → mirror 묶음 합 → DG → W.",
         "",
         f"(a) G2 LightGBM {LGB_TOTAL}라운드 (설정은 pipeline.LGB_PARAMS 그대로, 라운드 수만 바꿈)"]
    L += table("lgb", res_lg, LGB_REF, "라운드")
    L += [f"  확인: {LGB_REF} 시점 vs cv3g2 저장본 kwh_{SEED} 최대 차이 {d_lg:.1e} kWh (기준 {TOL_KWH:.0e}) → {'일치' if ok_lg else '불일치'}",
          f"        저장본 단독+DG W {ref_g2[0] / M_:.3f}M, {LGB_REF} 시점과 차이 {res_lg[LGB_REF][0] - ref_g2[0]:+,.1f}원",
          f"  학습 시간: {fmt(sec_lg)} ({LGB_TOTAL}라운드 한 번), 시점 예측 포함 {fmt(wall_lg)}",
          "",
          f"(b) P3 CatBoost {CB_TOTAL}회 (설정은 cv3_p3.CB_PARAMS 그대로, iterations만 바꿈. 학습률 0.06 고정)"]
    L += table("cb", res_cb, CB_REF, "회")
    L += [f"  확인: {CB_REF} 시점 vs cv3p3 저장본({CB_TAG}) kwh_{SEED} 최대 차이 {d_cb:.1e} kWh (기준 {TOL_KWH:.0e}) → {'일치' if ok_cb else '불일치'}",
          f"        저장본 단독+DG W {ref_cb[0] / M_:.3f}M, {CB_REF} 시점과 차이 {res_cb[CB_REF][0] - ref_cb[0]:+,.1f}원",
          f"  학습 시간: {fmt(sec_cb)} ({CB_TOTAL}회 한 번), 시점 예측 포함 {fmt(wall_cb)}",
          "",
          f"프레임 준비 {fmt(t_frame)}, 전체 {fmt(time.time() - t_all)}, 전원 {p0} → {p1}",
          "주의: 시드 하나·fold 하나·세트 하나의 값이다. 판정 규칙의 단위(세트 중앙값, 4칸)가 아니며 판정·설정 변경 근거로 쓰지 않는다."]
    text = "\n".join(L) + "\n"
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("\n" + text, flush=True)
    if not (ok_lg and ok_cb):
        print("[주의] 저장본 대조 불일치가 있다. 위 표를 해석하기 전에 원인을 본다.", flush=True)
        sys.exit(5)


if __name__ == "__main__":
    main()
