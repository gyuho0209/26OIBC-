"""진단 (학습 없음, 읽기 전용): P8+DG fold3 저장 예측(S1·S2)의 W를 시간대·월·날씨 칸·묶음·날짜 집중도로 나눈다. 판정 규칙·experiment_log 기록 없음.

    python src/diag_p8_w_breakdown.py

출처: 세션 2가 2026-11-07 scratchpad에서 만든 p8_w_breakdown.py를 옮겼다. 계산은 같고, 경로(저장소 기준)·출력 파일 쓰기·로그 대조만 더했다.
입력: P8 저장 예측(학생 cv3_seedpred_E4csF1G2ds_<S1|S2>_fold3, CatBoost cv3_seedpred_E4csF1G2cb_<S1|S2>_fold3, cv3_p8.bundle_w_p8로 결합 + DG),
      train SMP(학습 구간, 평가 구간 smp.csv는 읽지 않음), 예보 운량 A·B(round 17 = D-1 17:00 발행, 결측이면 round 10 = D-1 10:00 발행). 실측 기상은 쓰지 않는다.
계산: 행별 W = 0.1 × SMP × k × |P8+DG 묶음 예측 − 묶음 실적|. 행 W 합이 settle W와 1원 이내, settle W가 로그 cv3p8:P8:<세트>:fold3과 1원 이내여야 한다(아니면 중단).
영역: 시간대(ts의 시, 묶음: 밤 20~6 / 아침 7~10 / 한낮 11~15 / 오후 16~19), 월(대상일 기준), 묶음,
      날씨 칸 = 대상일 ts 11~15 예보 운량의 전국 설비용량 가중 평균(A는 wa_station, B는 wb_station별 설비용량 합 가중, cv3_bc.fc_cloud_nat과 같은 방식)을
                fold3 대상일 안 순위로 3등분(맑음/중간/흐림). 주 기준은 A·B 순위 백분위 평균, A만·B만도 낸다.
      날짜 집중도 = 일 W 상위 10%·5%·20%의 몫, 하루 최대 몫, 상위 10% 날짜의 날씨 칸·월 분포(일수 집계만).
출력: outputs/diag_p8_w_breakdown.txt (집계만, 날짜 목록·원본 행 없음). 단위 백만 원(로컬 W, 0.10 포함).
"""
from __future__ import annotations
import contextlib, io, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE
from validate import OUTD
from cv3_fx import dg_params
import cv3_p8 as C8
from cv3_bc import HOURS

M = 1e6
F = "fold3"
LOGKEY = "cv3p8:P8"
OUT = f"{OUTD}/diag_p8_w_breakdown.txt"


def day_cloud(sites: pd.DataFrame, kind: str) -> pd.Series:
    """대상일별 ts 11~15 예보 운량 전국 가중 평균. round 17, 결측이면 round 10 (cv3_bc.fc_cloud_nat과 같은 방식). 실측 미사용."""
    st, col = f"{kind}_station", f"{kind}_cloud"
    w = sites.groupby(st).capacity_kw.sum()
    fc = pd.read_parquet(f"{P.RAW}/train/forecast_{kind}.parquet", columns=[st, "round", "ts", col])
    fc = fc[fc.ts.dt.hour.isin(HOURS) & fc[st].isin(w.index) & fc["round"].isin(P.ROUNDS)]
    fc = fc.pivot_table(index=[st, "ts"], columns="round", values=col)
    f = fc[17].fillna(fc[10]).dropna().rename("fc").reset_index()
    f["d"] = P.target_date(f.ts)
    sd = f.groupby([st, "d"]).fc.mean().reset_index()
    sd["w"] = sd[st].map(w)
    g = sd.assign(x=sd.fc * sd.w).groupby("d")[["x", "w"]].sum()
    return g.x / g.w


def tert(x: pd.Series) -> pd.Series:
    return pd.Series(pd.qcut(x.rank(method="first"), 3, labels=["맑음", "중간", "흐림"]), index=x.index)


def table(df: pd.DataFrame, key: str, total: float) -> pd.DataFrame:
    g = df.groupby(key, observed=True).agg(W=("w", "sum"), rows=("w", "size"), days=("d", "nunique"))
    g["비중%"] = g.W / total * 100
    g["W(M)"] = g.W / M
    g["일평균W(M)"] = g.W / M / g.days
    return g[["W(M)", "비중%", "days", "일평균W(M)"]].round(3)


def compute() -> dict:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    par = dg_params(sites, cap)
    logW = pd.to_numeric(pd.read_csv(f"{OUTD}/experiment_log.csv").set_index("experiment").val_W, errors="coerce")
    cA, cB = day_cloud(sites, "wa"), day_cloud(sites, "wb")
    res = {}
    for s in ("S1", "S2"):
        gs, fc, rc, dc, S, C = C8.bundle_w_p8(s, F, par, mirror, cap, smp, smp_df)
        key = f"{LOGKEY}:{s}:{F}"
        if key not in logW.index or abs(float(logW[key]) - rc["W"]) >= 1.0:
            sys.exit(f"[중단] P8+DG W가 로그 {key}와 1원 이내가 아님: {rc['W']:,.1f} vs {logW.get(key)}")
        a = gs.actual.to_numpy(dtype="float64")
        w = PENALTY_RATE * gs.ts.map(smp).to_numpy() * k_of(gs.ts) * np.abs(fc - a)
        df = pd.DataFrame({"group": gs.group.to_numpy(), "ts": gs.ts, "d": gs.d.to_numpy(), "w": w, "hour": gs.ts.dt.hour.to_numpy()})
        if abs(df.w.sum() - rc["W"]) >= 1.0:
            sys.exit(f"[중단] 행 W 합 ≠ settle W: {df.w.sum()} vs {rc['W']}")
        df["month"] = pd.DatetimeIndex(pd.to_datetime(df.d)).strftime("%Y-%m")
        days = pd.Index(sorted(df.d.unique()))
        xa, xb = cA.reindex(days), cB.reindex(days)
        if xa.isna().any() or xb.isna().any():
            sys.exit(f"[중단] 운량 예보 없는 날 A {int(xa.isna().sum())} B {int(xb.isna().sum())}")
        comb = (xa.rank(pct=True) + xb.rank(pct=True)) / 2
        for nm, x in (("AB", comb), ("A", xa), ("B", xb)):
            df["cl_" + nm] = df.d.map(tert(x))
        res[s] = (df, rc["W"], len(days), float(np.corrcoef(xa, xb)[0, 1]))
        print(f"  {s}: P8+DG W {rc['W'] / M:,.3f}M = 로그 {key} (1원 이내)", file=sys.stderr, flush=True)
    return res


def report(res: dict) -> None:
    bands = {"밤(20~6)": [20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6], "아침(7~10)": [7, 8, 9, 10], "한낮(11~15)": [11, 12, 13, 14, 15], "오후(16~19)": [16, 17, 18, 19]}
    print(f"[읽기 전용] P8+DG {F} 저장 예측 W 분해 (원본 행·날짜 목록 없음). W 단위 백만 원(로컬 W, 0.10 포함)")
    for s, (df, W, nd, rho) in res.items():
        print(f"\n===== {s} | 전체 W {W / M:,.3f}M | 대상일 {nd}일 | 일평균 {W / M / nd:.4f}M | A·B 일 운량 상관 {rho:.3f} =====")
        print("\n[시간대: ts 시] (W>0인 시각만)")
        t = table(df, "hour", W)
        print(t[t["W(M)"] > 0].drop(columns=["days"]).to_string())
        print("[시간대 묶음] " + ", ".join(f"{k} {df.w[df.hour.isin(v)].sum() / M:.3f}M ({df.w[df.hour.isin(v)].sum() / W * 100:.1f}%)" for k, v in bands.items()))
        print("\n[월별: 대상일 기준]")
        print(table(df, "month", W).to_string())
        for nm, lab in (("AB", "A·B 합산 순위 3등분(주 기준)"), ("A", "A만"), ("B", "B만")):
            print(f"\n[날씨 칸: {lab}] (대상일 ts 11~15 예보 운량, fold3 대상일 안의 순위로 3등분)")
            print(table(df, "cl_" + nm, W).to_string())
        print("\n[묶음]")
        print(table(df, "group", W).drop(columns=["days"]).to_string())
        dw = df.groupby("d").w.sum().sort_values(ascending=False)
        n10 = int(np.ceil(len(dw) * 0.10))
        top = dw.iloc[:n10].sum()
        print(f"\n[상위 10% 날짜] 상위 {n10}일 W {top / M:.3f}M = 전체의 {top / W * 100:.2f}% (날짜 수 기준 10%) | 일 W 중앙값 {dw.median() / M:.4f}M, 평균 {dw.mean() / M:.4f}M, 최대 {dw.iloc[0] / M:.3f}M, 최소 {dw.iloc[-1] / M:.4f}M")
        cum = dw.cumsum() / W
        print("  상위 1일 {:.1f}% | 상위 5% ({}일) {:.1f}% | 상위 20% ({}일) {:.1f}% | 하위 50% 합 {:.1f}%".format(
            dw.iloc[0] / W * 100, int(np.ceil(len(dw) * .05)), cum.iloc[int(np.ceil(len(dw) * .05)) - 1] * 100,
            int(np.ceil(len(dw) * .2)), cum.iloc[int(np.ceil(len(dw) * .2)) - 1] * 100, dw.iloc[len(dw) // 2:].sum() / W * 100))
        # 상위 10% 날짜의 구성 (날짜 목록 대신 집계)
        tdays = set(dw.index[:n10])
        sub = df[df.d.isin(tdays)]
        dd = pd.DataFrame({"d": list(tdays)})
        dd["cl"] = dd.d.map(df.drop_duplicates("d").set_index("d").cl_AB)
        dd["m"] = dd.d.map(df.drop_duplicates("d").set_index("d").month)
        print("  상위 10% 날짜의 날씨 칸 분포: " + ", ".join(f"{k} {v}일" for k, v in dd.cl.value_counts().sort_index().items()))
        print("  상위 10% 날짜의 월 분포(월: 일수): " + ", ".join(f"{k[-2:]}월 {v}" for k, v in dd.m.value_counts().sort_index().items()))
        print("  상위 10% 날짜의 W 중 한낮(11~15) 비중 {:.1f}%".format(sub.w[sub.hour.isin(range(11, 16))].sum() / sub.w.sum() * 100))

    # 두 세트 평균 (같은 행끼리 W 평균)
    (d1, W1, nd, _), (d2, W2, _, _) = res["S1"], res["S2"]
    m = d1.copy()
    m["w"] = (d1.w.to_numpy() + d2.w.to_numpy()) / 2
    Wm = (W1 + W2) / 2
    if not (d1.group.equals(d2.group) and (d1.ts == d2.ts).all()):
        sys.exit("[중단] S1·S2 행이 다름")
    print(f"\n===== 두 세트 평균 (행별 W 평균) | 전체 W {Wm / M:,.3f}M | 일평균 {Wm / M / nd:.4f}M =====")
    print("[시간대 묶음] " + ", ".join(f"{k} {m.w[m.hour.isin(v)].sum() / M:.3f}M ({m.w[m.hour.isin(v)].sum() / Wm * 100:.1f}%)" for k, v in bands.items()))
    print("[월별]\n" + table(m, "month", Wm).to_string())
    print("[날씨 칸 A·B]\n" + table(m, "cl_AB", Wm).to_string())
    print("[묶음]\n" + table(m, "group", Wm).drop(columns=["days"]).to_string())
    dw = m.groupby("d").w.sum().sort_values(ascending=False)
    n10 = int(np.ceil(len(dw) * 0.10))
    print(f"[상위 10% 날짜] {n10}일 = 전체 W의 {dw.iloc[:n10].sum() / Wm * 100:.2f}%")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    res = compute()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        report(res)
    text = buf.getvalue()
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    sys.stdout.write(text)
    print(f"저장: {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
