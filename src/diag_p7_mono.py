"""P7 전제 측정: 제약 없는 G2(LightGBM)가 일사·운량 입력에 대해 거꾸로 움직이는 정도 (학습 1회, 2026-11-06 사용자 지시).
experiment_log 기록 없음. 커밋은 사용자가 결과를 본 뒤 정한다.

    python src/diag_p7_mono.py

정의 (결과를 보기 전에 고정, 2026-11-06):
  모델: G2 설정(cv3_p3.g2_cfg_plan과 같은 163열, cs 목표, LightGBM) fold3·S1·시드 2024 한 번. 예측이 cv3g2 저장본 S1 fold3 kwh_2024와
        최대 1e-6 kWh 안에서 같아야 한다(다르면 멈춤).
  섭동: fold3 검증 행(학습 프레임 행 = 태양고도 > 0)의 입력만 바꿔 같은 모델로 다시 예측한다. 다른 열은 그대로.
    K±  : gfs_kt ± 0.05 ([0, 3]로 자름, NaN은 NaN 그대로)
    C±  : 운량 열 A·B round 17 = wa_cloud, wa_cloud_m2, wb_cloud, wb_cloud_m2 함께 ± 10 ([0, 100]으로 자름)
    (참고, 지시 4) KR± : gfs_kt와 권역 비율 6열(gfs_kt_<권역>)을 함께 ± 0.05. gfs_sw(분자)는 두 경우 모두 그대로
    (참고, 추가) C±파생 : C±에 더해 같은 행에서 바로 계산되는 파생 열을 맞춰 바꾼다: ghi_cs_clr_a/b = ghi_cs × (1 − *_cloud_m2/100),
                 wa/wb_cloud_m2_d = *_cloud_m2 − *_cloud_m2_r10. 다른 시각·집계 열(lead1, day, fleet)은 그대로
  방향(학습 목표 r에 대해): gfs_kt ↑ → r ↑, 운량 ↑ → r ↓. 예측 kWh = clip(r̂ × 분모, 0, 1.2) × 설비용량이고 분모(ghi_cs)는 바꾸지 않으므로
        kWh의 방향 = r̂의 방향(자르기 구간에서는 움직임 0). ghi_cs는 제약 대상이 아니라 바꾸지 않는다.
  거꾸로 움직임: 기대 방향 부호 s(K+: +, K−: −, C+: −, C−: +)에 대해 rev = max(0, −s × (예측_섭동 − 예측_기준)) > 1e-9 kWh.
  한낮 행: ts의 시 11~15인 검증 행(학습 프레임 행).
  W·몫: diag_w_breakdown과 같다. 예측 = max(kWh × (1 + s(t − t̄)), 0)(fold3 [DG]), 묶음 mirror, E = 묶음 오차,
        발전소 몫 c_i = 0.1 × SMP × k × sign(E) × e_i (Σ c_i = W). 거꾸로 행의 W 몫 = 그 행들의 c 합 ÷ 칸 W (한낮 W 대비도).
  오라클 ΔW 상한 (판정 값): 행마다 R_i = 네 섭동(K+, K−, C+, C−) 중 거꾸로 움직인 양의 최댓값(DG 배율 적용 kWh).
        (묶음, ts)마다 B = Σ R_i만큼 예측을 실적 쪽으로 옮길 수 있다고 보고(방향은 실적으로 고름 = 오라클),
        ΔW = −Σ 0.1 × SMP × k × min(|E|, B). 거꾸로 움직인 양을 0으로 누를 때 예측이 바뀔 수 있는 최대 폭을 실적에 유리하게 쓴 상한이다.
  (참고) 섭동별 "누른 뒤 ΔW": 섭동 예측에서 거꾸로 움직인 몫만 0으로 되돌렸을 때의 W − 섭동 예측의 W (오라클 아님).
  기준 (사용자, 결과 전): 오라클 ΔW > −0.6M(덜 줄어듦)이면 P7을 닫는다. ≤ −0.6M이면 P7 설계(CatBoost Gradient 전환 + 통제 학습)를 다시 다듬는다.
        이 값은 fold3·S1·시드 2024 한 칸이다(4칸 평균 아님).
저장: outputs/diag_p7_mono.csv(섭동별 표), outputs/diag_p7_mono_report.txt. 원본 행은 출력하지 않는다.
피처 생성 시각·원천 종류: 입력은 G2와 같다(src/cv3_p6.py 머리말). 새 피처·외부 자료·다운로드 없음. 평가 구간 smp.csv는 쓰지 않는다.
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE
from validate import OUTD
from cv3 import FOLDS
from cv3_seedsets import fmt, load_saved
from cv3_blend_seedsets import on_ac_power, power_str
from cv3_dg import years
from cv3_fx import FX_FEATS, attach_fx, dg_params, make_cfg as fx_make_cfg
from cv3_p3 import FEATS_SHA, N_G2, feats_sha
from gfs_features import G2_FEATS, add_g2_to_cfg, add_to_cfg

M_ = 1e6
SEED, SET_, FOLD = 2024, "S1", "fold3"
DK, DC, KT_MAX = 0.05, 10.0, 3.0
CLOUD = ["wa_cloud", "wa_cloud_m2", "wb_cloud", "wb_cloud_m2"]
KT_FAM = ["gfs_kt"] + list(G2_FEATS)
MID = range(11, 16)
EPS = 1e-9
CLOSE_M = -0.6
MAIN = ["K+", "K-", "C+", "C-"]
SCEN = {"K+": (+1, "kt", +DK), "K-": (-1, "kt", -DK), "C+": (-1, "cloud", +DC), "C-": (+1, "cloud", -DC),
        "KR+": (+1, "ktfam", +DK), "KR-": (-1, "ktfam", -DK), "C+파생": (-1, "cloudd", +DC), "C-파생": (+1, "cloudd", -DC)}
CSV = f"{OUTD}/diag_p7_mono.csv"
REPORT = f"{OUTD}/diag_p7_mono_report.txt"


def perturb(X: pd.DataFrame, kind: str, step: float) -> pd.DataFrame:
    Y = X.copy()
    if kind in ("kt", "ktfam"):
        for c in (["gfs_kt"] if kind == "kt" else KT_FAM):
            Y[c] = np.clip(Y[c].astype("float64") + step, 0.0, KT_MAX).astype("float32")
    else:
        for c in CLOUD:
            Y[c] = np.clip(Y[c].astype("float64") + step, 0.0, 100.0).astype("float32")
        if kind == "cloudd":
            gcs = Y["ghi_cs"].astype("float64")
            for a in ("wa", "wb"):
                m2 = Y[f"{a}_cloud_m2"].astype("float64")
                Y[f"ghi_cs_clr_{a[1]}"] = (gcs * (1 - m2 / 100)).astype("float32")
                Y[f"{a}_cloud_m2_d"] = (m2 - Y[f"{a}_cloud_m2_r10"].astype("float64")).astype("float32")
    return Y


def main() -> None:
    lines = []

    def out(s=""):
        print(s, flush=True)
        lines.append(s)

    if on_ac_power() is not True:
        sys.exit(f"[중단] 전원 상태: {power_str()}")
    t0 = time.time()
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
    gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
    import train_final as TF
    import leakcheck as LC
    src_tr = attach_fx(F, "train", sites)
    _, PRt = TF.test_frames(sites)
    src_te = attach_fx(PRt, "test", sites)
    cfg = fx_make_cfg({k: LC.mx(src_tr[k], src_te[k]) for k in FX_FEATS})
    cfg = add_to_cfg(cfg, F, PRt)
    cfg = add_g2_to_cfg(cfg, F, PRt)
    del PRt
    feats = P.feats_for(cfg)
    if len(feats) != N_G2 or feats_sha(feats) != FEATS_SHA or not set(CLOUD + KT_FAM) <= set(feats) or cfg.get("target") != "cs":
        sys.exit("[중단] G2 피처·목표가 설계와 다름")
    out(f"프레임·G2 열 준비 {fmt(time.time() - t0)}")

    _, start, end = next(x for x in FOLDS if x[0] == FOLD)
    ts = F[17].ts
    tr_mask = ((ts < start) & ~F[17].exclude).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    t1 = time.time()
    p_tp, models, feats2 = P.train_predict({**cfg, "params": {"seed": SEED}}, F, PR, tr_mask, smp, return_models=True)
    if feats2 != feats or len(models) != 1:
        sys.exit("[중단] 모델·피처가 예상과 다름")
    m = models[0]
    out(f"학습 {FOLD}·{SET_}·시드 {SEED}: 학습 {int(tr_mask.sum()):,}행, {fmt(time.time() - t1)}, 전원 {power_str()}")
    del F
    pr = P.both_frame(PR[17], PR[10])
    X = pr[feats].astype("float32")
    den, capv, day_ok = P.cs_denom(pr), pr.cap.to_numpy(dtype="float64"), pr.elev.to_numpy() > 0

    def predict(Xm: pd.DataFrame) -> np.ndarray:
        r = m.predict(Xm)
        p = np.where(day_ok, np.clip(r * den, 0.0, 1.2), 0.0)
        return np.clip(p, 0, None) * capv

    base = predict(X)
    if not np.array_equal(base, p_tp):
        sys.exit("[중단] 다시 계산한 기준 예측이 train_predict와 다름")
    key = pr[["site_id", "ts"]]
    va = gen_raw[(gen_raw.ts >= start) & (gen_raw.ts <= end)].reset_index(drop=True)
    pos = pd.MultiIndex.from_frame(key).get_indexer(pd.MultiIndex.from_frame(va[["site_id", "ts"]]))
    has = pos >= 0
    kwh = np.where(has, base[np.maximum(pos, 0)], 0.0)
    saved = load_saved("E4csF1G2", SET_, FOLD)
    if not (va.site_id.equals(saved.site_id) and va.ts.equals(saved.ts)):
        sys.exit("[중단] 검증 행이 cv3g2 저장본과 다름")
    dmax = float(np.abs(kwh - saved[f"kwh_{SEED}"].to_numpy(dtype="float64")).max())
    if not dmax <= 1e-6:
        sys.exit(f"[중단] 모델 예측이 cv3g2 저장본 kwh_{SEED}와 다름 (최대 {dmax:.3e} kWh)")
    out(f"모델 확인: 예측 = cv3g2 저장본 {SET_} {FOLD} kwh_{SEED} (최대 차이 {dmax:.1e} kWh)")
    rng_txt = ", ".join(f"{c} {np.nanmin(X[c]):.3g}~{np.nanmax(X[c]):.3g} (NaN {X[c].isna().mean() * 100:.2f}%)" for c in CLOUD + ["gfs_kt"])
    out(f"검증 행 {len(X):,}개 입력 범위: {rng_txt}")

    par = dg_params(sites, cap)
    s_, tb, _ = par[FOLD]
    mfac = 1.0 + s_ * (years(va.ts) - tb)
    w = PENALTY_RATE * va.ts.map(smp).to_numpy() * k_of(va.ts)
    grp = va.site_id.map(mirror).to_numpy()
    act = va.energy.to_numpy(dtype="float64")
    gkey = pd.MultiIndex.from_arrays([grp, va.ts])
    gid = pd.factorize(gkey)[0]
    ng = gid.max() + 1

    def gsum(x: np.ndarray) -> np.ndarray:
        return np.bincount(gid, weights=x, minlength=ng)

    gw = np.bincount(gid, weights=w, minlength=ng) / np.bincount(gid, minlength=ng)   # 묶음·시각마다 같은 w

    def W_of(k: np.ndarray) -> float:
        fc = np.clip(k * mfac, 0, None)
        return float((gw * np.abs(gsum(fc - act))).sum())

    fc0 = np.clip(kwh * mfac, 0, None)
    e = fc0 - act
    E = gsum(e)
    c = w * np.sign(E[gid]) * e
    W0 = float((gw * np.abs(E)).sum())
    if abs(c.sum() - W0) > 1.0:
        sys.exit("[중단] 발전소 몫 합 ≠ W")
    hour = va.ts.dt.hour.to_numpy()
    mid_va = np.isin(hour, MID)
    W_mid = float(c[mid_va].sum())
    mid_pr = np.isin(pr.ts.dt.hour.to_numpy(), MID)
    out(f"기준: 단일 시드 G2 + DG W {W0 / M_:.3f}M, 한낮(ts 11~15) 몫 {W_mid / M_:.3f}M ({W_mid / W0 * 100:.1f}%), 한낮 검증 행 {int(mid_pr.sum()):,}개")

    rows, R = [], {}
    for name, (sgn, kind, step) in SCEN.items():
        Xs = perturb(X, kind, step)
        d = predict(Xs) - base
        rev = np.maximum(0.0, -sgn * d)
        isrev = rev > EPS
        moved = np.abs(d) > EPS
        cols = ["gfs_kt"] if kind in ("kt", "ktfam") else CLOUD
        a0, a1 = X[cols].to_numpy(), Xs[cols].to_numpy()
        applied = ((a0 != a1) & ~(np.isnan(a0) & np.isnan(a1))).any(axis=1)      # NaN은 바뀌지 않은 것으로
        rev_pct = rev / capv * 100
        # 검증(va) 행으로 옮김
        rev_va = np.where(has, rev[np.maximum(pos, 0)], 0.0) * mfac
        isrev_va = np.where(has, isrev[np.maximum(pos, 0)], False) & mid_va
        d_va = np.where(has, d[np.maximum(pos, 0)], 0.0)
        R[name] = rev_va
        k_pert = kwh + d_va
        k_press = kwh + np.where(np.where(has, isrev[np.maximum(pos, 0)], False), 0.0, d_va)
        dW_press = W_of(k_press) - W_of(k_pert)
        mr = mid_pr & isrev
        rows.append({"섭동": name, "변경": f"{'gfs_kt' if kind == 'kt' else 'gfs_kt+권역 6' if kind == 'ktfam' else '운량 4열' if kind == 'cloud' else '운량 4열+파생'} {step:+g}",
                     "한낮 행": int(mid_pr.sum()), "값이 바뀐 한낮 행 %": round(float((mid_pr & applied).sum() / mid_pr.sum() * 100), 3),
                     "예측이 움직인 한낮 행 %": round(float((mid_pr & moved).sum() / mid_pr.sum() * 100), 3),
                     "거꾸로 한낮 행 %": round(float(mr.sum() / mid_pr.sum() * 100), 3),
                     "거꾸로 양 중앙값 %": round(float(np.median(rev_pct[mr])), 4) if mr.any() else 0.0,
                     "거꾸로 양 최댓값 %": round(float(rev_pct[mr].max()), 4) if mr.any() else 0.0,
                     "거꾸로 행 W 몫 % (칸 W)": round(float(c[isrev_va].sum() / W0 * 100), 3),
                     "거꾸로 행 W 몫 % (한낮 W)": round(float(c[isrev_va].sum() / W_mid * 100), 3),
                     "누른 뒤 ΔW (참고, 백만 원)": round(dW_press / M_, 4)})
    tab = pd.DataFrame(rows)
    tab.to_csv(CSV, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 260)
    out("\n=== 섭동별 거꾸로 움직임 (한낮 행 = ts 11~15 검증 행, 양은 설비용량 대비 %) ===\n" + tab.to_string(index=False))

    def oracle(names: list[str]) -> tuple[float, float]:
        Ri = np.max(np.vstack([R[n] for n in names]), axis=0)
        B = gsum(Ri)
        dW = -float((gw * np.minimum(np.abs(E), B)).sum())
        union = np.zeros(len(va), bool)
        for n in names:
            union |= R[n] > EPS
        return dW, float(c[union & mid_va].sum())

    dW_main, c_main = oracle(MAIN)
    dW_kr, _ = oracle(["KR+", "KR-", "C+", "C-"])
    dW_cd, _ = oracle(["K+", "K-", "C+파생", "C-파생"])
    out(f"\n네 섭동(K±, C±) 중 하나라도 거꾸로 움직인 한낮 행의 W 몫: {c_main / M_:+.3f}M (칸 W의 {c_main / W0 * 100:.2f}%, 한낮 W의 {c_main / W_mid * 100:.2f}%)")
    out(f"\n=== 오라클 ΔW 상한 ({FOLD}·{SET_}·시드 {SEED} 한 칸) ===")
    out(f"판정 값 (K±, C±): {dW_main / M_:+.3f}M")
    out(f"(참고) 권역 6열도 함께 바꾼 KR± + C±: {dW_kr / M_:+.3f}M | 운량 파생 열도 바꾼 K± + C±파생: {dW_cd / M_:+.3f}M")
    verdict = "P7을 닫는다" if dW_main / M_ > CLOSE_M else "P7 설계를 다시 다듬는다"
    out(f"기준 (결과 전, 사용자): 오라클 ΔW > {CLOSE_M}M이면 P7을 닫는다 → {dW_main / M_:+.3f}M → {verdict}")
    out(f"\n전체 {fmt(time.time() - t0)}, 전원 {power_str()}")
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write(__doc__ + "\n\n=== 결과 (" + time.strftime("%Y-%m-%d %H:%M") + ") ===\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
