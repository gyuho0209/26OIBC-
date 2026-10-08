"""마지막 실험: 발전소 특성 피처, 묶음 직접 모델 + 블렌딩 (3구간, mirror, 시드 3개 앙상블).

    python src/preprocess.py
    python src/cv3_bias.py        # 선행: 기준 예측 cv3_pred_E4ens3_<fold>.parquet
    python src/cv3_site_group.py                    # 1(대체 없음)·2·3
    python src/cv3_site_group.py --site-fill-only   # 1'(신규 발전소 대체값 적용)·3

기준: E4 시드 7·42·123 중앙값 (저장본 재사용)

1. 발전소 특성 피처 (fold마다 그 fold의 학습 기간(ts < fold 시작) 데이터로만 계산)
   - site_prof   : 맑은 날(대상일 10~15시 예보운량 A·B 평균 ≤ CLEAR_MAX, round 17)의 발전소×시각 이용률 중앙값
   - site_cf99   : 발전소별 시간 이용률 99분위
   - site_peak_h : 맑은 날 평균 이용률이 가장 높은 시각
   생성 시각: 학습 기간 실적(대상 fold 시작 이전) → 예측 시점 이전에 확정된 과거 정보.
   학습 기간 실적이 없는 발전소는 NaN.
2. 묶음 직접 모델
   - 타깃 : 묶음 합계 실적 ÷ 그 시각 가동 설비용량 (mirror G1·G2, 장애 제외일 행은 합계·용량에서 제외)
   - 피처 : E4 발전소 피처(예보·태양)를 설비용량 가중 평균 + 시각·연중일 + 가동 설비용량
   - L1, 가중치 train SMP × k × 가동 설비용량, 시드 3개 중앙값
   - 블렌드 = 0.5 × 기준(발전소 합산) + 0.5 × 묶음 모델. 묶음 모델 단독 W도 보고
3. 1·2 중 채택이 있으면 c) 주변 불확실성 피처(UNC sp)를 함께 넣은 버전도 계산
판정 (CLAUDE.md): 3개 중 2개 이상 W 감소 & 평균 W 감소, |평균 ΔW| < 2백만 원이면 '차이 없음(유지)'.
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import leakcheck as LC
from scoring import settle, k_of
from validate import aggregate, log_experiment
from cv3 import FOLDS, E4

SEEDS = [7, 42, 123]
NO_DIFF = 2e6
CLEAR_MAX = 20.0
SITE_FEATS = ["site_prof", "site_cf99", "site_peak_h"]
# 발전소 특성의 원천 시각: fold 시작 이전 실적 → 예측 시점보다 한참 전에 확정 (누출 검사용 등록)
# 원천 종류: 학습 기간 고정 통계 (평가 구간에는 학습 구간 전체 실적으로 계산한 고정값)
SITE_CFG = {"extra": SITE_FEATS, "extra_src": {f: LC.PAST for f in SITE_FEATS},
            "extra_kind": {f: ("train_stat",) for f in SITE_FEATS}}
G_PARAMS = dict(num_leaves=31, min_data_in_leaf=50, learning_rate=0.05)
G_ROUNDS = 500
K3 = [11, 12, 13, 14, 15]


# ------------------------------------------------------------------ 1. 발전소 특성
def site_stats(F17: pd.DataFrame, start) -> tuple[pd.Series, pd.Series, pd.Series, int]:
    tr = F17[(F17.ts < start) & ~F17.exclude]
    day = P.target_date(tr.ts)
    mid = tr.hour.between(10, 15)
    cloud = ((tr.wa_cloud + tr.wb_cloud) / 2)[mid].groupby([tr.site_id[mid], day[mid]]).mean()
    clear = cloud[cloud <= CLEAR_MAX].index
    key = pd.MultiIndex.from_arrays([tr.site_id, day])
    c = tr[key.isin(clear)]
    prof = c.groupby(["site_id", "hour"]).y.median()
    cf99 = tr.groupby("site_id").y.quantile(0.99)
    peak = c.groupby(["site_id", "hour"]).y.mean().unstack().idxmax(axis=1).astype("float32")
    return prof, cf99, peak, len(clear)


def attach_site_feats(F: dict, start, cold_fill: bool = False) -> int:
    """cold_fill=True: 학습 기간 이력이 없는 발전소(신규)에 학습 기간 전체 발전소의 시각별 중앙값 등을 채운다.
    (LightGBM은 학습 때 결측을 못 본 피처의 NaN을 0으로 처리 → 신규 발전소가 '이용률 0'으로 예측되는 문제 방지)"""
    prof, cf99, peak, n_clear = site_stats(F[17], start)
    fleet_prof = prof.groupby(level="hour").median()
    for r in P.ROUNDS:
        d = F[r]
        d["site_prof"] = prof.reindex(pd.MultiIndex.from_arrays([d.site_id, d.hour])).to_numpy(dtype="float32")
        d["site_cf99"] = d.site_id.map(cf99).astype("float32")
        d["site_peak_h"] = d.site_id.map(peak).astype("float32")
        if cold_fill:
            d["site_prof"] = d.site_prof.fillna(d.hour.map(fleet_prof)).fillna(0).astype("float32")
            d["site_cf99"] = d.site_cf99.fillna(float(cf99.median())).astype("float32")
            d["site_peak_h"] = d.site_peak_h.fillna(float(peak.median())).astype("float32")
    return n_clear


def fold_site_ensemble(cfg, F, gen_raw, start, end, smp):
    ts = F[17].ts
    tr_mask = ((ts < start) & ~F[17].exclude).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    preds = [P.train_predict({**cfg, "params": {"seed": sd}}, F, PR, tr_mask, smp) for sd in SEEDS]
    day = PR[17][["site_id", "ts"]].assign(kwh=np.median(np.vstack(preds), axis=0))
    va = gen_raw[(gen_raw.ts >= start) & (gen_raw.ts <= end)].reset_index(drop=True)
    va = va.merge(day, on=["site_id", "ts"], how="left")
    va["kwh"] = va.kwh.fillna(0.0)
    return va


# ------------------------------------------------------------------ 2. 묶음 직접 모델
def group_frame(d: pd.DataFrame, comp: pd.Series, feats: list[str]) -> pd.DataFrame:
    """발전소 행 → (group, ts) 설비용량 가중 평균 피처, 가동 용량, 실적 합계."""
    g = d.site_id.map(comp).to_numpy()
    cap = d.cap.to_numpy(dtype="float64")
    key = pd.MultiIndex.from_arrays([g, d.ts])
    X = d[feats].to_numpy(dtype="float64")
    ok = ~np.isnan(X)
    num = pd.DataFrame(np.where(ok, X, 0.0) * cap[:, None], index=key).groupby(level=[0, 1]).sum()
    den = pd.DataFrame(ok * cap[:, None], index=key).groupby(level=[0, 1]).sum()
    out = pd.DataFrame(num.to_numpy() / np.where(den.to_numpy() > 0, den.to_numpy(), np.nan),
                       index=num.index, columns=[f + "_g" for f in feats])
    base = pd.DataFrame({"cap": cap, "energy": d.energy.to_numpy()}, index=key).groupby(level=[0, 1]).sum()
    out["cap_active"] = base.cap
    out["act"] = base.energy
    out = out.reset_index().rename(columns={"level_0": "group", "level_1": "ts"})
    ts = pd.DatetimeIndex(out.ts)
    out["hour"] = ts.hour
    doy = ts.dayofyear.to_numpy()
    out["doy_sin"], out["doy_cos"] = np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25)
    return out


def group_model(cfg_site, F, start, end, smp, comp, extra_feats=(), seeds=SEEDS, keep_seeds=False,
                tr_extra=None):
    """묶음 이용률 직접 예측. 반환: (group, ts, fc_group[, fc_<시드>...]) — 낮 시간(묶음 내 elev>0 행이 있는 시각)만.
    keep_seeds=True면 시드별 예측 열도 함께 반환.
    tr_extra: F 행 순서의 bool 배열이면 학습 행을 그 안으로 더 줄임 (기본 None = 기존과 동일)."""
    site_feats = [f for f in P.feats_for(cfg_site) if f not in ("cap", "lat", "lon", "hour", "doy_sin", "doy_cos")]
    site_feats += list(extra_feats)
    P.check_no_leak(site_feats, {**cfg_site, "mode": "both"}, F, where="group_model")
    ts = F[17].ts
    tr_sel = ((ts < start) & ~F[17].exclude).to_numpy()
    if tr_extra is not None:
        tr_sel = tr_sel & tr_extra                   # to_numpy()가 읽기 전용일 수 있어 새 배열로
    va_sel = ((ts >= start) & (ts <= end)).to_numpy()
    B_tr = P.both_frame(F[17][tr_sel], F[10][tr_sel])
    B_va = P.both_frame(F[17][va_sel], F[10][va_sel])
    gtr = group_frame(B_tr, comp, site_feats)
    gva = group_frame(B_va, comp, site_feats)
    gfeats = [f + "_g" for f in site_feats] + ["hour", "doy_sin", "doy_cos", "cap_active"]
    y = (gtr.act / gtr.cap_active).clip(0, 1.2)
    w = pd.DatetimeIndex(gtr.ts).map(smp).to_numpy() * k_of(gtr.ts) * gtr.cap_active.to_numpy()
    cols = [f"fc_{sd}" for sd in seeds]
    for sd, c in zip(seeds, cols):
        m = P.fit(gtr[gfeats].astype("float32"), y, w, params={**G_PARAMS, "seed": sd}, n_rounds=G_ROUNDS)
        gva[c] = np.clip(m.predict(gva[gfeats].astype("float32")), 0, None) * gva.cap_active.to_numpy()
    gva["fc_group"] = np.median(gva[cols].to_numpy(), axis=1)
    return gva[["group", "ts", "fc_group"] + (cols if keep_seeds else [])], len(gtr)


# ------------------------------------------------------------------ 공통 평가
def group_eval(pv: pd.DataFrame, comp: pd.Series, cap: pd.Series) -> pd.DataFrame:
    x = pv.assign(group=pv.site_id.map(comp), cap=pv.site_id.map(cap))
    return x.groupby(["group", "ts"]).agg(actual=("energy", "sum"), forecast=("kwh", "sum"),
                                         cap=("cap", "sum")).reset_index()


def k3_err(g: pd.DataFrame, col: str) -> tuple[float, float]:
    m = g.ts.dt.hour.isin(K3)
    e = (g.loc[m, col] - g.loc[m, "actual"]) / g.loc[m, "cap"] * 100
    return float(e.mean()), float(e.abs().mean())


def main() -> None:
    pd.set_option("display.width", 250)
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
    gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    folds = [f[0] for f in FOLDS]
    F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)

    res, k3 = {}, []
    base_g = {}
    for f in folds:
        pv = pd.read_parquet(f"{P.PROC}/cv3_pred_E4ens3_{f}.parquet")
        g = group_eval(pv, mirror, cap)
        base_g[f] = g
        res[("기준 E4", f)] = settle(g, smp_df)
        k3.append(("기준 E4", f, *k3_err(g, "forecast")))

    def record(exp, f, g, col):
        d = g[["group", "ts", "actual"]].assign(forecast=g[col].to_numpy())
        res[(exp, f)] = settle(d, smp_df)
        k3.append((exp, f, *k3_err(g, col)))
        print(f"  {exp:26s} {f}: W={res[(exp, f)]['W']/1e6:8.2f}M", flush=True)

    def run_site(exp, cfg, cold_fill=False):
        for name, start, end in FOLDS:
            n_clear = attach_site_feats(F, start, cold_fill)
            pv = fold_site_ensemble(cfg, F, gen_raw, start, end, smp)
            if exp.startswith("1"):
                cov = F[17].loc[(F[17].ts >= start) & (F[17].ts <= end), "site_prof"].notna().mean() * 100
                print(f"    {name}: 학습기간 맑은 발전소-일 {n_clear:,}개, 검증 행 중 site_prof 있는 비율 {cov:.1f}%")
            record(exp, name, group_eval(pv, mirror, cap), "forecast")

    def run_group(tag, extra=()):
        for name, start, end in FOLDS:
            gp, n = group_model(E4, F, start, end, smp, mirror, extra)
            g = base_g[name].merge(gp, on=["group", "ts"], how="left")
            g["fc_group"] = g.fc_group.fillna(g.forecast)          # 야간 등 묶음 모델 미적용 시각은 기준값
            g["blend"] = 0.5 * g.forecast + 0.5 * g.fc_group
            record(f"2) 묶음 단독{tag}", name, g, "fc_group")
            record(f"2) 블렌드 50:50{tag}", name, g, "blend")

    if "--site-fill-only" in sys.argv:
        # 재실험: 신규 발전소 대체값을 넣은 발전소 특성 피처만
        run_site("1') 발전소 특성(신규 대체)", {**E4, **SITE_CFG}, cold_fill=True)
    else:
        # ---- 2. 묶음 직접 모델 (빠름, 먼저)
        run_group("")
        # ---- 1. 발전소 특성 피처
        run_site("1) 발전소 특성", {**E4, **SITE_CFG})

    def table():
        t = pd.DataFrame([{"실험": e, "fold": f, "W": r["W"] / 1e6, "WR": r["W"] / r["R"] * 100}
                          for (e, f), r in res.items()])
        w = t.pivot(index="실험", columns="fold", values="W")[folds]
        wr = t.pivot(index="실험", columns="fold", values="WR")[folds]
        out = w.copy()
        out["평균 W"] = w.mean(axis=1)
        out["평균 W/R %"] = wr.mean(axis=1)
        out["감소 fold"] = (w.sub(w.loc["기준 E4"], axis=1) < 0).sum(axis=1)
        out["평균 ΔW"] = out["평균 W"] - out.loc["기준 E4", "평균 W"]
        out["판정"] = ["기준" if n == "기준 E4" else
                      ("차이 없음(유지)" if abs(r["평균 ΔW"]) * 1e6 < NO_DIFF else
                       ("채택" if r["감소 fold"] >= 2 and r["평균 ΔW"] < 0 else "기각"))
                      for n, r in out.iterrows()]
        return out

    out = table()
    adopted = [e for e in out.index if out.loc[e, "판정"] == "채택"]
    print(f"\n1·2 채택: {adopted if adopted else '없음'}", flush=True)
    # ---- 3. 채택된 것에 c) 주변 불확실성 추가
    if any(e.startswith("1") for e in adopted):
        run_site("3) 발전소 특성 + c)", {**E4, **SITE_CFG, "unc": ["sp"]},
                 cold_fill="--site-fill-only" in sys.argv)
    if any(e.startswith("2)") for e in adopted):
        run_group(" + c)", extra=P.UNC["sp"])
    out = table()

    order = [e for e in out.index if e == "기준 E4"] + sorted(e for e in out.index if e != "기준 E4")
    print("\n=== mirror, 시드 3개 앙상블, W (백만원) ===\n" + out.loc[order].round(3).to_string())
    k = pd.DataFrame(k3, columns=["실험", "fold", "11~15시 평균오차%", "11~15시 평균절대오차%"])
    print("\n=== 11~15시 오차 (가동 설비용량 대비 %, +과대/−과소) ===")
    print(k.pivot(index="실험", columns="fold").round(2).loc[order].to_string())
    log_experiment([(f"cv3sg:{e}:{f}", f"3구간 {f} | {e} | 구성 mirror, 시드3 앙상블",
                     r["S"], r["W"], r["R"], r["AE"]) for (e, f), r in res.items() if e != "기준 E4"])


if __name__ == "__main__":
    main()
