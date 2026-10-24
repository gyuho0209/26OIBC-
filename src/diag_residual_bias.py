"""진단 (학습 없음, 읽기 전용): 실측 맑은 시각 11~15시 묶음 편향 — E4·cs·cs+DG 저장 예측 재사용 (fold2·3, S1·S2, mirror).

    python src/cv3_seedsets.py · src/cv3_cstarget.py   # 선행: 시드별 예측 (cv3_seedpred_<E4|E4cstgt>_<세트>_<fold>.parquet). 없으면 중단
    python src/diag_residual_bias.py

모델: E4 (cv3seed:E4), cs (청천 기준 목표, cv3cstgt), cs+DG (cs × (1 + s(t − t̄)), s·t̄ = cv3_dg.slope_s·t_bar, cv3csdg).
  세 모델 모두 묶음 W가 로그 행과 1원 이내인지 먼저 확인.
맑은 시각 = [DG] 학습 구간과 같은 기준 (diag_pr_trend.clear_hours): 그 발전소 A 관측소 실측 운량(observed_wa.wa_cloud) ≤ 10
  이고 태양고도(구간 중앙) ≥ 30°. 여기서는 검증 구간 ts 시 11~15에 적용. 실측 기상·실적은 진단에만 사용 (피처·학습 미사용).
  장애 표시(exclude_run) 행은 빼지 않음 (W 채점과 같음).
1. (주) 묶음 맑은 시각 = 그 시각 예측 행이 있는 묶음 발전소가 모두 맑은 시각인 (묶음, ts).
   묶음 편향(%) = (묶음 예측 합 − 실적 합) ÷ 그 시각 묶음 가동 설비용량(예측 행이 있는 발전소 설비용량 합) × 100. +면 과대예측.
2. (참고) 맑은 발전소만: 모든 (묶음, ts 11~15)에서 맑은 시각인 발전소만 합친 편향 = Σ(예측 − 실적) ÷ Σ 설비용량 × 100.
중앙값·평균은 G1·G2 행을 함께 세트별로 계산해 S1·S2 평균. E4 대비 감소율 = (E4 − 모델) ÷ E4 × 100.
판정 없음, experiment_log 기록 없음. 값은 출력만 (원본 데이터 행은 출력하지 않음).
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle
from validate import OUTD
from cv3 import FOLDS
from cv3_seedsets import SETS, ensemble, load_saved, pred_path
from cv3_bc import bundles
from cv3_dg import slope_s, t_bar, years
from cv3_csdg import CS_TAG
from rejudge_tiers import check_log
from diag_pr_trend import clear_hours

RUN_SETS = ["S1", "S2"]
JUDGE = ["fold2", "fold3"]
MID = [11, 12, 13, 14, 15]
MODELS = ["E4", "cs", "cs+DG"]
LOGS = {"E4": "cv3seed:E4:{s}:{f}", "cs": "cv3cstgt:{s}:{f}", "cs+DG": "cv3csdg:{s}:{f}"}


def site_frame(tag: str, s: str, f: str, mirror: pd.Series, cap: pd.Series, clear: set) -> pd.DataFrame:
    """세트 앙상블 발전소×시각 (ts 시 11~15만) + group, cap, 맑은 시각 표시."""
    x = ensemble(load_saved(tag, s, f), SETS[s])
    x = x[x.ts.dt.hour.isin(MID)].reset_index(drop=True)
    x["group"] = x.site_id.map(mirror)
    x["cap"] = x.site_id.map(cap)
    x["clear"] = [k in clear for k in zip(x.site_id, x.ts)]
    return x


def stats(v: np.ndarray) -> dict:
    return {"중앙값": float(np.median(v)), "평균": float(np.mean(v))}


def main() -> None:
    pd.set_option("display.width", 200)
    miss = [pred_path(t, s, f) for t in ("E4", CS_TAG) for s in RUN_SETS for f in JUDGE if not os.path.exists(pred_path(t, s, f))]
    if miss:
        sys.exit(f"[중단] 저장된 예측 없음 (학습하지 않음): {miss}")
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp_df = P.load_smp_train().rename("smp").reset_index()
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude"])
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen.merge(sites[["site_id", "capacity_kw", "lat", "lon"]], on="site_id", how="left")
    xa = clear_hours(sites)
    xc = xa[xa.hour.isin(MID)]
    clear = set(zip(xc.site_id, xc.ts))
    par = {name: (slope_s(xa, start, cap)[0], t_bar(gen, start)) for name, start, _ in FOLDS if name in JUDGE}

    # ---- 로그 확인 (묶음 W)
    W = {}
    for f in JUDGE:
        s_, tb = par[f]
        for st in RUN_SETS:
            g4, gc = bundles(st, f, mirror, cap), bundles(st, f, mirror, cap, tag=CS_TAG)
            fac = 1.0 + s_ * (years(gc.ts) - tb)
            for m, g, fc in (("E4", g4, g4.forecast.to_numpy()), ("cs", gc, gc.forecast.to_numpy()),
                             ("cs+DG", gc, np.clip(gc.forecast.to_numpy() * fac, 0, None))):
                W[(m, st, f)] = settle(g[["group", "ts", "actual"]].assign(forecast=fc), smp_df)["W"]
    for m in MODELS:
        check_log({(st, f): W[(m, st, f)] for st in RUN_SETS for f in JUDGE},
                  {(st, f): LOGS[m].format(s=st, f=f) for st in RUN_SETS for f in JUDGE}, log, m)
    print("저장 예측의 묶음 W = 로그 (E4 = cv3seed:E4, cs = cv3cstgt, cs+DG = cv3csdg, 1원 이내) 확인")
    for f in JUDGE:
        print(f"  {f}: cs+DG s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년")

    # ---- 편향
    R, CNT = [], []
    for f in JUDGE:
        s_, tb = par[f]
        for st in RUN_SETS:
            fr = {"E4": site_frame("E4", st, f, mirror, cap, clear), "cs": site_frame(CS_TAG, st, f, mirror, cap, clear)}
            assert fr["E4"][["site_id", "ts"]].equals(fr["cs"][["site_id", "ts"]]), "E4·cs 행 다름"
            fr["cs+DG"] = fr["cs"].assign(kwh=fr["cs"].kwh * (1.0 + s_ * (years(fr["cs"].ts) - tb)))
            for m in MODELS:
                x = fr[m]
                b = x.groupby(["group", "ts"]).agg(fc=("kwh", "sum"), act=("energy", "sum"), cap=("cap", "sum"),
                                                   all_clear=("clear", "all"), n=("clear", "size"))
                bb = b[b.all_clear]
                v1 = ((bb.fc - bb.act) / bb.cap * 100).to_numpy()
                c = x[x.clear].groupby(["group", "ts"]).agg(fc=("kwh", "sum"), act=("energy", "sum"), cap=("cap", "sum"))
                v2 = ((c.fc - c.act) / c.cap * 100).to_numpy()
                R.append({"fold": f, "세트": st, "모델": m, "기준": "1 묶음 전체 맑음", **stats(v1)})
                R.append({"fold": f, "세트": st, "모델": m, "기준": "2 맑은 발전소만", **stats(v2)})
                if m == "E4":
                    CNT.append({"fold": f, "세트": st, "11~15시 묶음 행": len(b), "묶음 전체 맑음 행": len(bb),
                                "G1": int((bb.index.get_level_values("group") == "G1").sum()),
                                "G2": int((bb.index.get_level_values("group") == "G2").sum()),
                                "맑은 발전소-시각 비율 %": x.clear.mean() * 100,
                                "(묶음,ts) 맑은 설비용량 비율 중앙값 %":
                                    float((x.cap * x.clear).groupby([x.group, x.ts]).sum().div(b.cap).median() * 100)})
    D = pd.DataFrame(R)
    C = pd.DataFrame(CNT)
    print("\n=== 맑은 시각 수 (세트별, 행 수만) ===\n" + C.set_index(["fold", "세트"]).round(2).to_string())
    for crit in ("1 묶음 전체 맑음", "2 맑은 발전소만"):
        t = D[D.기준 == crit].groupby(["fold", "모델"], sort=False)[["중앙값", "평균"]].mean().unstack("모델")
        out = []
        for f in JUDGE:
            row = {"fold": f}
            for k in ("중앙값", "평균"):
                e4 = t.loc[f, (k, "E4")]
                for m in MODELS:
                    row[f"{k} {m} %"] = t.loc[f, (k, m)]
                for m in MODELS[1:]:
                    row[f"{k} 감소율 {m} %"] = (e4 - t.loc[f, (k, m)]) / e4 * 100
            out.append(row)
        print(f"\n=== 편향 (%, S1·S2 평균) — {crit} ===\n" + pd.DataFrame(out).set_index("fold").round(2).T.to_string())
        sd = D[D.기준 == crit].pivot_table(index=["fold", "모델"], columns="세트", values=["중앙값", "평균"], sort=False)
        print("(세트별)\n" + sd.round(2).to_string())

    # ---- 실측 파일 컬럼명 (값은 읽지 않음)
    import pyarrow.parquet as pq
    for fn in ("observed_wa.parquet", "observed_wb.parquet"):
        print(f"\n{fn} 컬럼명: {pq.read_schema(f'{P.RAW}/train/{fn}').names}")


if __name__ == "__main__":
    main()
