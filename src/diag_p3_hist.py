"""진단 (학습 없음, 읽기 전용): CatBoost+DG와 G2+DG의 W 차이를 발전소 이력·월로 나누고, 이력별 CatBoost 비중의 오라클 상한을 본다.
2026-11-06 사용자 요청. 판정 규칙·experiment_log 기록 없음. 커밋 여부는 결과를 본 뒤 사용자가 정한다.

    python src/diag_p3_hist.py

입력: 저장 예측 cv3_seedpred_E4csF1G2_<S1|S2>_<fold2|fold3>.parquet (G2, cv3g2), cv3_seedpred_E4csF1G2cb_... (CatBoost, cv3p3),
      train SMP, generation.parquet(첫 실적 시각). 새 학습·다운로드 없음.
DG: cv3_fx.dg_params의 fold별 s·t̄ (cv3g2·cv3p3와 같은 값).

1) W 차이 분해 (diag_w_breakdown과 같은 방식):
   모델마다 발전소별 시드 3개 중앙값 × (1 + s(t − t̄)), 0 미만은 0 → mirror 묶음 오차 E = Σ e_i (e_i = 발전소 예측 − 실적).
   발전소 몫 c_i = 0.1 × SMP × k × sign(E) × e_i, Σ c_i = 그 모델의 묶음 W. 차이 몫 = c_i(CatBoost) − c_i(G2), 합 = W_CB − W_G2.
   점검 (어긋나면 중단): G2 몫 합 = 로그 cv3g2:G2:<세트>:<fold> 1원 이내, CatBoost 몫 합 = 묶음 합 뒤 DG로 계산한 CatBoost+DG W 1원 이내,
   P3 몫 합(발전소별 0.5 × (G2 + CatBoost)) = 로그 cv3p3:P3:<세트>:<fold> 1원 이내.
   이력 = fold 시작 시각 − 그 발전소의 첫 실적 시각(generation.parquet 모든 행의 최소 ts). diag_w_breakdown·diag_aging과 같은 정의:
          신규(첫 실적이 fold 도중) / 신규(이력 365일 미만) / 기존(이력 365일 이상). fold마다 다시 나눈다.
   월   = 대상일(ts − 1시간)의 월.
   값   = 두 시드 세트(S1·S2) 평균. "4칸 평균" = S1·S2 × fold2·3 네 칸의 평균.

2) 오라클 상한 (검증 실적으로 고른 값이라 상한으로만 본다):
   이력 구분 h마다 CatBoost 비중 w_h ∈ {0.0, 0.1, …, 1.0}. 발전소 예측 = (1 − w_h) × G2 + w_h × CatBoost → mirror 묶음 합 → DG → 0 미만은 0.
   w = (0.5, 0.5, 0.5)가 P3이고, 이 점의 W가 로그 cv3p3과 1원 이내여야 한다 (아니면 중단). ΔW = 후보 − P3+DG, 같은 세트·fold끼리.
   판정에 쓰는 오라클 (결과를 보기 전에 고정): 네 칸이 같은 w를 쓰고, 11³ = 1,331개 조합을 모두 계산해 네 칸 평균 W가 가장 작은 조합.
          같은 값이면 (0.5, 0.5, 0.5)에서 L1 거리가 가까운 쪽, 그다음 사전순 앞쪽.
   판정 (결과를 보기 전에 사용자가 정함, 2026-11-06): 오라클 ΔW(4칸 평균) > −2.4M → "이력별 비율은 닫는다".
          ≤ −2.4M → P5 설계 초안만 쓴다 (규칙 고정·학습은 사용자 승인 뒤).
   참고 (판정에 안 씀): 칸마다 따로 고른 오라클(가장 낙관적), 세 구분에 같은 w 하나(전체 비율만 바꾸기), 한 구분만 바꾸고 나머지 0.5,
          한 fold에서 고른 w를 다른 fold에 적용한 값(fold2→fold3, fold3→fold2).

출력 (집계만, 발전소·날짜 목록 없음): outputs/diag_p3_hist.csv (분해), outputs/diag_p3_hist_oracle.csv (오라클 요약),
      outputs/diag_p3_hist_grid.csv (1,331개 조합 × 네 칸 W).
"""
from __future__ import annotations
import itertools, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE
from validate import OUTD
from cv3 import FOLDS
from cv3_seedsets import SETS, ensemble, load_saved, pred_path
from cv3_dg import years
from cv3_fx import dg_params, JUDGE, RUN_SETS

G2_TAG, CB_TAG = "E4csF1G2", "E4csF1G2cb"
M = 1e6
HIST_LABELS = ["신규(첫 실적이 fold 도중)", "신규(이력 365일 미만)", "기존(이력 365일 이상)"]
SHORT = {HIST_LABELS[0]: "도중", HIST_LABELS[1]: "365일 미만", HIST_LABELS[2]: "365일 이상"}
FSTART = {f[0]: f[1] for f in FOLDS}
GRID = np.arange(11)                     # 비중 = GRID / 10
P3_IDX = (5, 5, 5)
CLOSE_M = -2.4                           # 사용자가 결과 전에 정한 기준 (백만 원)
OUT = f"{OUTD}/diag_p3_hist.csv"
OUT_OR = f"{OUTD}/diag_p3_hist_oracle.csv"
OUT_GRID = f"{OUTD}/diag_p3_hist_grid.csv"
CELLS = [(s, f) for f in JUDGE for s in RUN_SETS]


def shares(fr: pd.DataFrame, pred: np.ndarray) -> np.ndarray:
    """발전소 몫 c_i = w × sign(E) × e_i (diag_w_breakdown과 같은 식)."""
    e = pred - fr.energy.to_numpy(dtype="float64")
    E = pd.Series(e).groupby([fr.group.to_numpy(), fr.ts.to_numpy()]).transform("sum").to_numpy()
    return fr.wt.to_numpy() * np.sign(E) * e


def pick(Wm: np.ndarray) -> tuple:
    """가장 작은 W의 (i, j, k). 같은 값이면 P3에서 L1 거리가 가까운 쪽, 그다음 사전순."""
    best = Wm.min()
    cand = [idx for idx in itertools.product(range(11), repeat=3) if Wm[idx] <= best + 1e-6]
    return min(cand, key=lambda t: (sum(abs(a - b) for a, b in zip(t, P3_IDX)), t))


def wfmt(t) -> str:
    return "(" + ", ".join(f"{x / 10:.1f}" for x in t) + ")"


def main() -> None:
    t0 = time.time()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    miss = [pred_path(t, s, f) for t in (G2_TAG, CB_TAG) for s in RUN_SETS for f in JUDGE if not os.path.exists(pred_path(t, s, f))]
    if miss:
        sys.exit(f"[중단] 저장 예측 없음 (학습하지 않음): {miss}")
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv").set_index("experiment").val_W
    par = dg_params(sites, cap)
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts"])
    gen["ts"] = gen.ts.dt.as_unit("us")
    first = gen.groupby("site_id").ts.min()
    print("s·t̄: " + ", ".join(f"{f} {v[0] * 100:+.3f}%/년, {v[1]:.3f}년" for f, v in par.items()), flush=True)

    rows = []                 # 분해 (축, 영역, 세트, fold, W_G2, W_CB, W_P3, 발전소, 설비)
    GW = {}                   # 칸별 1,331개 조합 W
    BASE = {}                 # 칸별 G2, CB, P3 W (묶음 계산)
    for s, f in CELLS:
        g2 = ensemble(load_saved(G2_TAG, s, f), SETS[s])
        cb = ensemble(load_saved(CB_TAG, s, f), SETS[s])
        if not (g2[["site_id", "ts"]].equals(cb[["site_id", "ts"]]) and np.array_equal(g2.energy.to_numpy(), cb.energy.to_numpy())):
            sys.exit(f"[중단] {s} {f}: G2·CatBoost 발전소 행이 다름")
        neg = int((g2.kwh < 0).sum() + (cb.kwh < 0).sum())
        s_, tb, _ = par[f]
        m = 1.0 + s_ * (years(g2.ts) - tb)
        if (m <= 0).any():
            sys.exit(f"[중단] {s} {f}: DG 배율이 0 이하인 행")
        fr = g2[["site_id", "ts", "energy"]].copy()
        fr["group"] = fr.site_id.map(mirror).to_numpy()
        fr["wt"] = PENALTY_RATE * fr.ts.map(smp).to_numpy() * k_of(fr.ts)
        if fr.wt.isna().any() or fr.group.isna().any():
            sys.exit(f"[중단] {s} {f}: SMP 또는 묶음 없는 행")
        hist = (FSTART[f] - fr.site_id.map(first)).dt.total_seconds() / 86400
        fr["이력"] = np.select([hist < 0, hist < 365], HIST_LABELS[:2], HIST_LABELS[2])
        fr["월"] = pd.DatetimeIndex(fr.ts - pd.Timedelta(hours=1)).month
        G = g2.kwh.to_numpy(dtype="float64")
        C = cb.kwh.to_numpy(dtype="float64")
        pg = np.clip(G * m, 0, None)
        pc = np.clip(C * m, 0, None)
        pp = np.clip(0.5 * (G + C) * m, 0, None)
        fr["cG"], fr["cC"], fr["cP"] = shares(fr, pg), shares(fr, pc), shares(fr, pp)

        # 묶음 단위 계산 (기준값과 오라클)
        fr["G"], fr["C"] = G, C
        key = ["group", "ts"]
        gb = fr.groupby(key, as_index=False).agg(actual=("energy", "sum"), wt=("wt", "first"))
        piv = fr.pivot_table(index=key, columns="이력", values=["G", "C"], aggfunc="sum", fill_value=0.0)
        piv = piv.reindex(pd.MultiIndex.from_frame(gb[key]))
        Sh = np.column_stack([piv[("G", h)].to_numpy() if ("G", h) in piv.columns else np.zeros(len(gb)) for h in HIST_LABELS])
        Ch = np.column_stack([piv[("C", h)].to_numpy() if ("C", h) in piv.columns else np.zeros(len(gb)) for h in HIST_LABELS])
        a = gb.actual.to_numpy(dtype="float64")
        wt = gb.wt.to_numpy(dtype="float64")
        mg = 1.0 + s_ * (years(gb.ts) - tb)
        Sg = Sh.sum(axis=1)
        D = Ch - Sh

        def wof(fc_raw: np.ndarray) -> float:
            return float((wt * np.abs(np.clip(fc_raw * mg, 0, None) - a)).sum())
        wG, wC, wP = wof(Sg), wof(Ch.sum(axis=1)), wof(0.5 * Sg + 0.5 * Ch.sum(axis=1))
        lg, lp = float(log[f"cv3g2:G2:{s}:{f}"]), float(log[f"cv3p3:P3:{s}:{f}"])
        chk = {"G2 묶음 W − 로그 cv3g2": wG - lg, "P3 묶음 W − 로그 cv3p3": wP - lp, "G2 몫 합 − 로그 cv3g2": fr.cG.sum() - lg,
               "CatBoost 몫 합 − CatBoost 묶음 W": fr.cC.sum() - wC, "P3 몫 합 − 로그 cv3p3": fr.cP.sum() - lp}
        bad = {k: v for k, v in chk.items() if abs(v) > 1.0}
        if bad:
            sys.exit(f"[중단] {s} {f}: 1원 넘게 다름 {bad}")
        BASE[(s, f)] = {"G2": wG, "CB": wC, "P3": wP}

        W3 = np.empty((11, 11, 11))
        wj = np.repeat(GRID, 11) / 10.0
        wk = np.tile(GRID, 11) / 10.0
        for i in GRID:
            b1 = Sg + D[:, 0] * (i / 10.0)
            B = b1[:, None] + D[:, 1][:, None] * wj[None, :] + D[:, 2][:, None] * wk[None, :]
            W3[i] = (wt[:, None] * np.abs(np.clip(B * mg[:, None], 0, None) - a[:, None])).sum(axis=0).reshape(11, 11)
        for idx, ref, name in [((0, 0, 0), wG, "G2"), ((10, 10, 10), wC, "CatBoost"), (P3_IDX, wP, "P3")]:
            if abs(W3[idx] - ref) > 1.0:
                sys.exit(f"[중단] {s} {f}: 격자 {name} 점 W가 묶음 계산과 1원 넘게 다름 ({W3[idx] - ref:+.3f})")
        GW[(s, f)] = W3

        for axis in ["이력", "월"]:
            g = fr.groupby(axis).agg(cG=("cG", "sum"), cC=("cC", "sum"), cP=("cP", "sum"), nsite=("site_id", "nunique"),
                                     mw=("site_id", lambda x: float(cap[x.unique()].sum()) / 1000))
            for lab, r in g.iterrows():
                rows.append({"축": axis, "영역": lab, "세트": s, "fold": f, "W_G2": r.cG, "W_CB": r.cC, "W_P3": r.cP,
                             "발전소": r.nsite, "설비MW": r.mw})
        print(f"  {s} {f}: G2+DG {wG / M:,.3f} / CatBoost+DG {wC / M:,.3f} / P3+DG {wP / M:,.3f}백만 원 (로그·몫 합 1원 이내), "
              f"음수 예측 {neg}행, 발전소 {fr.site_id.nunique()}곳, {time.time() - t0:.0f}초", flush=True)

    # ------------------------------------------------------------ 1) 분해 표
    R = pd.DataFrame(rows)
    R["dCB"] = R.W_CB - R.W_G2
    R["dP3"] = R.W_P3 - R.W_G2
    a = R.groupby(["축", "영역", "fold"]).agg(W_G2=("W_G2", "mean"), W_CB=("W_CB", "mean"), dCB=("dCB", "mean"), dP3=("dP3", "mean"),
                                             nsite=("발전소", "mean"), mw=("설비MW", "mean")).reset_index()
    tot = {f: float(np.mean([BASE[(s, f)]["CB"] - BASE[(s, f)]["G2"] for s in RUN_SETS])) for f in JUDGE}
    out = []
    for (ax, lab), d in a.groupby(["축", "영역"], sort=False):
        d = d.set_index("fold").reindex(JUDGE)
        out.append({"축": ax, "영역": SHORT.get(lab, lab) if ax == "이력" else f"{int(lab)}월",
                    "발전소 fold2/3": f"{d.nsite.fillna(0)['fold2']:.0f}/{d.nsite.fillna(0)['fold3']:.0f}",
                    "설비MW fold2/3": f"{d.mw.fillna(0)['fold2']:.1f}/{d.mw.fillna(0)['fold3']:.1f}",
                    "G2 W fold2": d.W_G2["fold2"] / M, "G2 W fold3": d.W_G2["fold3"] / M,
                    "ΔW(CB−G2) fold2": d.dCB["fold2"] / M, "ΔW(CB−G2) fold3": d.dCB["fold3"] / M,
                    "ΔW(CB−G2) 4칸평균": d.dCB.fillna(0).mean() / M,
                    "ΔW÷G2 W %": float(d.dCB.fillna(0).sum() / d.W_G2.fillna(0).sum() * 100) if d.W_G2.fillna(0).sum() else np.nan,
                    "ΔW(P3−G2) 4칸평균": d.dP3.fillna(0).mean() / M})
    O = pd.DataFrame(out)
    mo = O[O.축 == "월"].copy()
    mo["_o"] = mo.영역.str.replace("월", "").astype(int).map(lambda x: (x - 6) % 12)
    O = pd.concat([O[O.축 == "이력"], mo.sort_values("_o").drop(columns="_o")], ignore_index=True)
    O.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"\n전체 CatBoost+DG − G2+DG (두 세트 평균): " + ", ".join(f"{f} {tot[f] / M:+.3f}" for f in JUDGE)
          + f" | 4칸 평균 {np.mean(list(tot.values())) / M:+.3f} 백만 원")
    p3tot = {f: float(np.mean([BASE[(s, f)]["P3"] - BASE[(s, f)]["G2"] for s in RUN_SETS])) for f in JUDGE}
    print(f"전체 P3+DG − G2+DG (두 세트 평균): " + ", ".join(f"{f} {p3tot[f] / M:+.3f}" for f in JUDGE)
          + f" | 4칸 평균 {np.mean(list(p3tot.values())) / M:+.3f} 백만 원 (로그 cv3p3 A −1.985와 같아야 함)")
    for ax in ["이력", "월"]:
        t = O[O.축 == ax].drop(columns="축")
        print(f"\n=== (1) {ax}별 W 몫 (백만 원, 두 세트 평균) ===\n" + t.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
        sm = t[["ΔW(CB−G2) fold2", "ΔW(CB−G2) fold3"]].fillna(0).sum()
        print(f"  합 검산: fold2 {sm.iloc[0]:+.3f}, fold3 {sm.iloc[1]:+.3f} (위 전체와 같아야 함)")

    # ------------------------------------------------------------ 2) 오라클
    Wmean = np.mean([GW[c] for c in CELLS], axis=0)
    base4 = float(Wmean[P3_IDX])
    dmean = lambda idx: float(Wmean[idx] - base4) / M
    dcell = lambda idx: {c: float(GW[c][idx] - GW[c][P3_IDX]) / M for c in CELLS}
    orow = []

    def add(kind: str, idx_by_cell: dict, note: str = "") -> None:
        d = {c: float(GW[c][idx_by_cell[c]] - GW[c][P3_IDX]) / M for c in CELLS}
        vals = set(idx_by_cell.values())
        wtxt = wfmt(next(iter(vals))) if len(vals) == 1 else " / ".join(f"{s} {f} {wfmt(idx_by_cell[(s, f)])}" for s, f in CELLS)
        r = {"종류": kind, "비중(도중, 365일 미만, 365일 이상)": wtxt,
             **{f"{s} {f}": d[(s, f)] for s, f in CELLS}, "4칸 평균 ΔW": float(np.mean(list(d.values()))),
             "fold2 평균": float(np.mean([d[(s, "fold2")] for s in RUN_SETS])), "fold3 평균": float(np.mean([d[(s, "fold3")] for s in RUN_SETS])),
             "비고": note}
        orow.append(r)

    best = pick(Wmean)
    add("판정용: 네 칸 공통 이력별 비중", {c: best for c in CELLS}, "11³ 조합 전수, 네 칸 평균 W 최소")
    add("참고: 칸마다 따로 고른 이력별 비중", {c: pick(GW[c]) for c in CELLS}, "가장 낙관적")
    diag = [(i, i, i) for i in GRID]
    bu = min(diag, key=lambda t: (Wmean[t], abs(t[0] - 5)))
    add("참고: 세 구분 같은 비중 하나", {c: bu for c in CELLS}, "전체 비율만 바꾸기")
    for h in range(3):
        line = []
        for i in GRID:
            t = list(P3_IDX)
            t[h] = i
            line.append(tuple(t))
        bh = min(line, key=lambda t: (Wmean[t], abs(t[h] - 5)))
        add(f"참고: {SHORT[HIST_LABELS[h]]}만 바꾸고 나머지 0.5", {c: bh for c in CELLS})
    for src, dst in [("fold2", "fold3"), ("fold3", "fold2")]:
        Wsrc = np.mean([GW[(s, src)] for s in RUN_SETS], axis=0)
        bs = pick(Wsrc)
        d = {s: float(GW[(s, dst)][bs] - GW[(s, dst)][P3_IDX]) / M for s in RUN_SETS}
        orow.append({"종류": f"참고: {src}에서 고른 비중을 {dst}에 적용", "비중(도중, 365일 미만, 365일 이상)": wfmt(bs),
                     **{f"{s} {dst}": d[s] for s in RUN_SETS}, f"{dst} 평균": float(np.mean(list(d.values()))),
                     "비고": f"{src} 안에서는 {float(np.mean([GW[(s, src)][bs] - GW[(s, src)][P3_IDX] for s in RUN_SETS])) / M:+.3f}"})
    OR = pd.DataFrame(orow)
    OR.to_csv(OUT_OR, index=False, encoding="utf-8-sig")

    curve = pd.DataFrame({"CatBoost 비중(세 구분 같음)": [f"{i / 10:.1f}" for i in GRID],
                          "4칸 평균 ΔW (P3 대비)": [dmean((i, i, i)) for i in GRID],
                          "fold2": [float(np.mean([GW[(s, 'fold2')][(i, i, i)] - GW[(s, 'fold2')][P3_IDX] for s in RUN_SETS])) / M for i in GRID],
                          "fold3": [float(np.mean([GW[(s, 'fold3')][(i, i, i)] - GW[(s, 'fold3')][P3_IDX] for s in RUN_SETS])) / M for i in GRID]})
    grid_rows = []
    for idx in itertools.product(range(11), repeat=3):
        grid_rows.append({"w_도중": idx[0] / 10, "w_365미만": idx[1] / 10, "w_365이상": idx[2] / 10,
                          **{f"W {s} {f}": GW[(s, f)][idx] for s, f in CELLS}, "4칸 평균 ΔW(P3 대비, 원)": float(Wmean[idx] - base4)})
    pd.DataFrame(grid_rows).to_csv(OUT_GRID, index=False, encoding="utf-8-sig")

    print(f"\n=== (2) 오라클 상한: 이력별 CatBoost 비중 (P3+DG 대비 ΔW, 백만 원, 검증 실적으로 고른 값이라 상한) ===")
    print(f"P3+DG 4칸 평균 W {base4 / M:,.3f}백만 원 (격자 (0.5, 0.5, 0.5) = 로그 cv3p3 1원 이내)")
    print(OR.to_string(index=False, float_format=lambda v: f"{v:+.3f}", na_rep=""))
    print("\n세 구분 같은 비중일 때 곡선:\n" + curve.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    od = dmean(best)
    verdict = "이력별 비율은 닫는다" if od > CLOSE_M else "P5 설계 초안만 쓴다 (규칙 고정·학습은 사용자 승인 뒤)"
    print(f"\n판정 (사용자가 결과 전에 정한 기준 −2.4M): 오라클 비중 {wfmt(best)}, 4칸 평균 ΔW {od:+.3f}M "
          f"→ {'> −2.4M' if od > CLOSE_M else '≤ −2.4M'} → {verdict}")
    print(f"\n저장: {OUT}, {OUT_OR}, {OUT_GRID} ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
