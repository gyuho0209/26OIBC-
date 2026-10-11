"""진단 (학습 없음, 읽기 전용): 유사일 검색(analog ensemble) — 단독 W, E4와의 오차 겹침, 섞기 상한. [DIAG] 분류.

    python src/cv3_seedsets.py        # 선행: E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet). 없으면 학습하지 않고 중단
    python src/diag_analog.py

설계 (실행 전 고정):
  날 벡터 = 대상일 9~16시(ts 시각)의 17시판(round 17 = D-1 17:00 발행) A·B 예보 운량, 전 관측소(A 61, B 73) × 8시각 = 1,072차원.
    정각이 아닌 행은 뺌(같은 키 중복은 평균). 표준화 평균·표준편차는 그 fold 학습 구간 날(라이브러리)로만 구함
    (표준편차 0이면 1). 결측은 그 fold 학습 구간 평균으로 채움(표준화 후 0).
  라이브러리 = 그 fold 학습 구간(대상일 < fold 시작일)의 날 중 전체 이용률이 24시각 모두 있는 날.
    대상일과 연중일 차이(원형) 30일 이내인 날에서만 찾음.
  거리 = 표준화 날 벡터의 유클리드 거리, 가까운 K = 15일.
  예측 = 시각별(대상일 ts 시각 1~24)로 15일의 전체 이용률 중앙값 × 대상 시각의 묶음 가동 설비용량.
    전체 이용률 = 그 시각 실적 행이 있는 발전소의 실적 합 ÷ 그 발전소들의 설비용량 합 (data/processed/generation.parquet).
    묶음 가동 설비용량 = [BC]와 같음 (그 시각 저장 예측 프레임에 행이 있는 발전소 설비용량 합, 실적 미사용).
  누출: 대상일 정보는 D-1 17:00 발행 예보만, 실적은 라이브러리(학습 구간)에서만 읽음.
측정 (W = 0.1 × SMP × k × |묶음 예측 − 묶음 실적|, 원):
  1. 유사일 단독 W (fold별, 세트 무관)
  2. E4와의 오차 겹침: 11~15시 묶음×시각 오차(예측 − 실적)의 상관계수, 두 오차 부호가 반대인 시각 비율 (둘 다 0이 아닌 행)
  3. 섞기 상한(분류용, 오라클): (1 − w)·E4 + w·유사일, w = 0, 0.05, …, 1 중 그 fold W가 가장 작은 w의 개선 (3 fold, S1·S2 평균)
  4. 정직한 버전(참고): 직전 fold에서 고른 w를 다음 fold에 적용 (fold2 ← fold1, fold3 ← fold2, 같은 세트)
  5. (참고) DG 보정 후 E4(cv3_dg와 같은 s·t̄, fold2·3)를 기준으로 3을 다시 계산
[DIAG] (CLAUDE.md): 3의 3 fold 평균 ≥ 2백만 원 후보 / 1~2백만 원 보류 / < 1백만 원 제외.
결과: outputs/diag_analog.csv [항목, 구분, fold, 세트, 지표, 값]. experiment_log 기록 없음.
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
from cv3_seedsets import FOLD_NAMES, pred_path
from cv3_bc import bundles
from rejudge_tiers import check_log
from diag_pr_trend import clear_hours
from cv3_dg import slope_s, t_bar, years

SET_NAMES = ("S1", "S2")
HOURS = list(range(9, 17))
K, DOY_WIN = 15, 30
W_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
MID = list(range(11, 16))
UB_HI, UB_LO = 2e6, 1e6
APPLY = {"fold2": "fold1", "fold3": "fold2"}
OUT = f"{OUTD}/diag_analog.csv"
AVG = "3fold평균"


def day_vectors() -> pd.DataFrame:
    """대상일 × (제공사, 관측소, 시각) 17시판 운량. D-1 17:00 발행 → 예측 시점에 사용 가능."""
    parts = []
    for src, st, col in (("wa", "wa_station", "wa_cloud"), ("wb", "wb_station", "wb_cloud")):
        f = pd.read_parquet(f"{P.RAW}/train/forecast_{src}.parquet", columns=[st, "round", "ts", col])
        f = f[(f["round"] == 17) & f.ts.dt.hour.isin(HOURS) & (f.ts.dt.minute == 0) & (f.ts.dt.second == 0)]
        f = f.assign(d=P.target_date(f.ts), h=f.ts.dt.hour, k=src + ":" + f[st])
        parts.append(f.pivot_table(index="d", columns=["k", "h"], values=col, aggfunc="mean"))
    return pd.concat(parts, axis=1)


def fleet_cf() -> pd.DataFrame:
    """대상일 × 시각 위치(1~24) 전체 이용률. 실적 → 라이브러리(학습 구간)에서만 사용."""
    sites = pd.read_csv(f"{P.RAW}/sites.csv").set_index("site_id")
    g = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "energy"])
    g["cap"] = g.site_id.map(sites.capacity_kw)
    s = g.groupby("ts").agg(e=("energy", "sum"), c=("cap", "sum"))
    cf = (s.e / s.c).rename("cf").reset_index()
    cf["d"] = P.target_date(cf.ts)
    cf["pos"] = (cf.ts.dt.hour - 1) % 24 + 1                                # 01시 → 1, …, 다음날 00시 → 24
    return cf.pivot_table(index="d", columns="pos", values="cf")


def analog_cf(V: pd.DataFrame, CF: pd.DataFrame, start: pd.Timestamp, tgt_days) -> tuple[pd.DataFrame, dict]:
    """대상일별 시각 위치 1~24의 유사일 이용률 중앙값."""
    lib = [d for d in V.index if d < start.date() and d in CF.index and CF.loc[d].notna().all()]
    Xl = V.loc[lib].to_numpy(dtype=float)
    mu, sd = np.nanmean(Xl, axis=0), np.nanstd(Xl, axis=0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    sd = np.where(~(sd > 0), 1.0, sd)
    Zl = np.nan_to_num((Xl - mu) / sd, nan=0.0)
    doy_l = np.array([pd.Timestamp(d).dayofyear for d in lib])
    CFl = CF.loc[lib].to_numpy(dtype=float)
    tgt = [d for d in tgt_days if d in V.index]
    Xt = V.loc[tgt].to_numpy(dtype=float)
    nan_share = float(np.isnan(Xt).mean())
    Zt = np.nan_to_num((Xt - mu) / sd, nan=0.0)
    out, ncand = np.full((len(tgt), 24), np.nan), []
    for i, d in enumerate(tgt):
        dd = np.abs(doy_l - pd.Timestamp(d).dayofyear)
        cand = np.where(np.minimum(dd, 365 - dd) <= DOY_WIN)[0]
        ncand.append(len(cand))
        dist = np.sqrt(((Zl[cand] - Zt[i]) ** 2).sum(axis=1))
        pick = cand[np.argsort(dist)[:K]]
        out[i] = np.median(CFl[pick], axis=0)
    info = {"라이브러리 일수": len(lib), "대상일 수": len(tgt), "후보 일수 중앙값": float(np.median(ncand)),
            "후보 일수 최소": int(np.min(ncand)), "대상일 날 벡터 결측 비율%": nan_share * 100,
            "라이브러리 날 벡터 결측 비율%": float(np.isnan(Xl).mean() * 100)}
    return pd.DataFrame(out, index=tgt, columns=range(1, 25)), info


def main() -> None:
    t0 = time.time()
    pd.set_option("display.width", 200)
    miss = [pred_path("E4", s, f) for s in SET_NAMES for f in FOLD_NAMES if not os.path.exists(pred_path("E4", s, f))]
    if miss:
        sys.exit(f"[중단] 저장된 E4 예측 없음 (학습하지 않음): {miss}")
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    V, CF = day_vectors(), fleet_cf()
    print(f"날 벡터 {V.shape[0]}일 × {V.shape[1]}차원, 전체 이용률 {CF.shape[0]}일 | {time.time() - t0:.0f}초", flush=True)
    x = clear_hours(sites)
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude"])
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen.merge(sites[["site_id", "capacity_kw", "lat", "lon"]], on="site_id", how="left")

    R, info = [], []

    def rec(item, lvl, f, s, metric, v):
        R.append({"항목": item, "구분": lvl, "fold": f, "세트": s, "지표": metric, "값": float(v)})

    best_w = {}
    for name, start, end in FOLDS:
        G = {s: bundles(s, name, mirror, cap) for s in SET_NAMES}
        g0 = G["S1"]
        A, Fa = analog_cf(V, CF, start, sorted(g0.d.unique()))
        info.append({"fold": name, **Fa})
        pos = ((g0.ts.dt.hour - 1) % 24 + 1).to_numpy()
        cfp = np.array([A.at[d, p] if d in A.index else np.nan for d, p in zip(g0.d, pos)])
        assert not np.isnan(cfp).any(), "유사일 예측 없는 행"
        fa = cfp * g0.cap.to_numpy()                                          # 유사일 묶음 예측 (세트 무관)
        c = PENALTY_RATE * g0.ts.map(smp).to_numpy() * k_of(g0.ts)
        act = g0.actual.to_numpy()
        Wa = float((c * np.abs(fa - act)).sum())
        rec("1 유사일 단독", "W", name, "공통", "W", Wa)
        mid = g0.hour.isin(MID).to_numpy()
        dg = None
        if name in APPLY:
            s_, _ = slope_s(x, start, cap)
            dg = (s_, t_bar(gen, start))
        for s in SET_NAMES:
            g = G[s]
            assert (g.ts.values == g0.ts.values).all() and (g.group.values == g0.group.values).all()
            fe = g.forecast.to_numpy()
            We = float((c * np.abs(fe - act)).sum())
            check_log({("base", s, name): We}, {("base", s, name): f"cv3seed:E4:{s}:{name}"}, log, "기준 E4")
            rec("0 기준", "E4 W", name, s, "W", We)
            ee, ea = (fe - act)[mid], (fa - act)[mid]
            rec("2 오차 겹침", "11~15시", name, s, "상관계수", np.corrcoef(ee, ea)[0, 1])
            nz = (ee != 0) & (ea != 0)
            rec("2 오차 겹침", "11~15시", name, s, "부호 반대 비율%", (np.sign(ee[nz]) != np.sign(ea[nz])).mean() * 100)
            curve = np.array([(c * np.abs((1 - w) * fe + w * fa - act)).sum() for w in W_GRID])
            wb = float(W_GRID[curve.argmin()])
            best_w[(s, name)] = wb
            rec("3 섞기 오라클", "E4 기준", name, s, "최적 w", wb)
            rec("3 섞기 오라클", "E4 기준", name, s, "개선 상한", We - curve.min())
            if name in APPLY:
                wp = best_w[(s, APPLY[name])]
                rec("4 정직(직전 fold w)", "E4 기준", name, s, "적용 w", wp)
                rec("4 정직(직전 fold w)", "E4 기준", name, s, "개선",
                    We - float((c * np.abs((1 - wp) * fe + wp * fa - act)).sum()))
                fd = np.clip(fe * (1.0 + dg[0] * (years(g.ts) - dg[1])), 0, None)
                Wd = float((c * np.abs(fd - act)).sum())
                cd = np.array([(c * np.abs((1 - w) * fd + w * fa - act)).sum() for w in W_GRID])
                rec("5 DG 기준 섞기 오라클", "DG 보정 E4 기준", name, s, "DG 보정 후 W", Wd)
                rec("5 DG 기준 섞기 오라클", "DG 보정 E4 기준", name, s, "최적 w", float(W_GRID[cd.argmin()]))
                rec("5 DG 기준 섞기 오라클", "DG 보정 E4 기준", name, s, "개선 상한", Wd - cd.min())
                rec("5 DG 기준 섞기 오라클", "E4 기준", name, s, "개선 상한", We - curve.min())
        print(f"  {name}: 유사일 W {Wa:,.0f}원 | {time.time() - t0:.0f}초", flush=True)

    D = pd.DataFrame(R)
    key = ["항목", "구분", "fold", "지표"]
    sets = D[D.세트 != "공통"]
    D = pd.concat([D, sets.groupby(key, sort=False).값.mean().reset_index().assign(세트="평균")], ignore_index=True)
    grp = ["항목", "구분", "세트", "지표"]
    nf = D.groupby(grp, sort=False).fold.nunique()
    fm = D.groupby(grp, sort=False).값.mean().reset_index()
    fm["fold"] = [AVG if nf[tuple(r)] == 3 else "fold2·3 평균" for r in fm[grp].itertuples(index=False)]
    D = pd.concat([D, fm], ignore_index=True)[["항목", "구분", "fold", "세트", "지표", "값"]]
    I = pd.DataFrame(info).set_index("fold")
    D = pd.concat([D, I.reset_index().melt(id_vars="fold", var_name="지표", value_name="값").assign(
        항목="0 라이브러리", 구분="검색", 세트="공통")], ignore_index=True)
    D.to_csv(OUT, index=False, encoding="utf-8-sig")

    def tab(item, s, metrics, cols, fmt):
        x_ = D[(D.항목 == item) & (D.세트 == s) & D.지표.isin(metrics)]
        t = x_.pivot_table(index=["구분", "지표"], columns="fold", values="값", sort=False)
        return t[[c for c in cols if c in t.columns]].apply(lambda col: col.map(fmt)).to_string()

    money = lambda v: "" if pd.isna(v) else f"{v:,.0f}"
    cols = FOLD_NAMES + [AVG, "fold2·3 평균"]
    print("\n=== 0. 라이브러리 ===\n" + I.round(2).to_string())
    print("\n=== 1. 유사일 단독 W vs E4 W (원, E4는 S1·S2 평균) ===")
    print(tab("1 유사일 단독", "공통", ["W"], cols, money))
    print(tab("0 기준", "평균", ["W"], cols, money))
    print("\n=== 2. E4와의 오차 겹침 (11~15시 묶음×시각, S1·S2 평균) ===\n"
          + tab("2 오차 겹침", "평균", ["상관계수", "부호 반대 비율%"], cols, lambda v: f"{v:.3f}"))
    print("\n=== 3. 섞기 오라클 (원, 세트별 최적 w) ===")
    for s in SET_NAMES + ("평균",):
        print(f"[{s}]\n" + tab("3 섞기 오라클", s, ["최적 w", "개선 상한"], cols,
                               lambda v: f"{v:,.2f}" if abs(v) < 2 else f"{v:,.0f}"))
    print("\n=== 4. 정직한 버전 (직전 fold w, 원, S1·S2 평균) ===\n"
          + tab("4 정직(직전 fold w)", "평균", ["적용 w", "개선"], cols,
                lambda v: f"{v:,.2f}" if abs(v) < 2 else f"{v:,.0f}"))
    print("\n=== 5. (참고) DG 보정 E4 기준 섞기 오라클 (fold2·3, 원, S1·S2 평균) ===\n"
          + tab("5 DG 기준 섞기 오라클", "평균", ["DG 보정 후 W", "최적 w", "개선 상한"], cols,
                lambda v: f"{v:,.2f}" if abs(v) < 2 else f"{v:,.0f}"))
    v = D[(D.항목 == "3 섞기 오라클") & (D.지표 == "개선 상한") & (D.fold == AVG)].set_index("세트").값
    u = v["평균"]
    cls = "후보" if u >= UB_HI else ("보류" if u >= UB_LO else "제외")
    print(f"\n=== [DIAG] 분류: 섞기 오라클 상한 3 fold 평균 S1 {v['S1']:,.0f} / S2 {v['S2']:,.0f} / "
          f"S1·S2 평균 {u:,.0f}원 → {cls} ===")
    print(f"\n저장: {OUT} ({len(D)}행) | {time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
