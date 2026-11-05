"""진단 (학습 없음, 읽기 전용): 한낮(ts 11~15) 날씨 칸(운량 예보 3등분)별 과대예측 시각 비율과 상수 배율 오라클 상한. 2026-11-05 사용자 요청. experiment_log 기록 없음.

    python src/diag_w_weather_oracle.py

입력: 저장된 G2 시드별 예측 E4csF1G2 (S1·S2, fold2·3), 예보 A·B, train SMP. 새 학습·다운로드 없음.
칸: diag_w_breakdown.py의 "운량(A+B)"와 같은 정의 — 대상일 11~15시 A·B 운량 예보(round 17, 결측 시 10)의 전국 설비용량 가중 평균 (A+B)/2를
    fold 안 대상일 순위로 3등분 (맑음/중간/흐림). 예보만 사용. 행 = 한낮(ts의 시 11~15) 묶음×시각 행, 두 묶음 모두.
기준 예측 = G2+DG (cv3_fx.bundle_w, W는 로그 cv3g2:G2:<세트>:<fold>와 1원 이내여야 함).
1. 과대 시각 비율 = Σ(0.1·SMP·k · [묶음 예측 > 묶음 실적]) ÷ Σ(0.1·SMP·k). 참고로 가중 없는 비율도 낸다.
2. 오라클 = 칸마다 상수 배율 m ∈ {0.80, 0.81, …, 1.20}을 칸 안 모든 묶음 예측에 곱했을 때 칸 W가 최소인 m (동률이면 작은 m). ΔW = 칸 W(m) − 칸 W(1.00) ≤ 0.
   검증 구간 실적으로 고른 값이라 실제로는 쓸 수 없고 상한으로만 본다. 칸 밖 행은 그대로.
3. 결론 기준 (결과를 보기 전에 사용자가 정함): 세 칸 오라클 ΔW 합의 (세트 2 × fold 2 = 4칸) 평균이 −1.2M보다 덜 줄면(> −1.2M) "날씨 칸별 보정은 닫는다".
결과: outputs/diag_w_weather_oracle.csv. 발전소·날짜 목록은 출력하지 않는다.
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE
from validate import OUTD
from cv3_fx import dg_params, bundle_w, JUDGE, RUN_SETS
from diag_w_breakdown import station_cloud, terciles, TAG, LOGKEY

M = 1e6
OUT = f"{OUTD}/diag_w_weather_oracle.csv"
CELLS = ["맑음", "중간", "흐림"]
MULT = np.round(np.arange(80, 121) / 100.0, 2)
THRESH = -1.2          # 백만 원. 이보다 덜 줄면(> −1.2) 닫는다


def main() -> None:
    pd.set_option("display.width", 250)
    miss = [f"{s} {f}" for s in RUN_SETS for f in JUDGE if not os.path.exists(P.PROC + f"/cv3_seedpred_{TAG}_{s}_{f}.parquet")]
    if miss:
        sys.exit(f"[중단] 저장 예측 없음 (학습하지 않음): {miss}")
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv").set_index("experiment").val_W
    par = dg_params(sites, cap)
    cA = station_cloud(f"{P.RAW}/train/forecast_wa.parquet", "wa_station", "wa_cloud", sites.groupby("wa_station").capacity_kw.sum())
    cB = station_cloud(f"{P.RAW}/train/forecast_wb.parquet", "wb_station", "wb_cloud", sites.groupby("wb_station").capacity_kw.sum())
    cl = pd.concat([cA.rename("A"), cB.rename("B")], axis=1)
    cl["AB"] = (cl.A + cl.B) / 2

    rows = []
    for f in JUDGE:
        for s in RUN_SETS:
            g, fc, r, _ = bundle_w(s, f, TAG, par, mirror, cap, smp, smp_df)
            lg = float(log[f"{LOGKEY}:{s}:{f}"])
            if abs(r["W"] - lg) > 1.0:
                sys.exit(f"[중단] {s} {f}: W {r['W']:,.1f} ≠ 로그 {lg:,.1f}")
            days = pd.Index(sorted(set(g.d)))
            ok = cl.reindex(days).dropna()
            lab = terciles(ok.AB, CELLS).to_dict()
            cell = g.d.map(lab).fillna("예보 없음").to_numpy()
            w = (PENALTY_RATE * g.ts.map(smp).to_numpy() * k_of(g.ts)).astype("float64")
            act = g.actual.to_numpy(dtype="float64")
            mid = g.hour.isin(range(11, 16)).to_numpy()
            # 한낮 밖·예보 없음 행은 칸에 넣지 않는다. 총 W는 검산용.
            print(f"{s} {f}: W {r['W'] / M:,.3f}M (로그와 1원 이내), 한낮 행 {int(mid.sum()):,}, 예보 없음 한낮 행 {int((mid & (cell == '예보 없음')).sum())}", flush=True)
            for c in CELLS:
                m = mid & (cell == c)
                wc, ac, fcc = w[m], act[m], fc[m]
                w1 = float((wc * np.abs(fcc - ac)).sum())
                wm = np.array([(wc * np.abs(x * fcc - ac)).sum() for x in MULT])
                i = int(np.argmin(wm))                       # 동률이면 첫(작은) 배율
                rows.append({"세트": s, "fold": f, "칸": c, "묶음 시각 행": int(m.sum()), "대상일": int(pd.Series(g.d.to_numpy()[m]).nunique()),
                             "W(m=1.00) 백만": w1 / M, "과대 시각 비율 가중 %": float((wc * (fcc > ac)).sum() / wc.sum() * 100),
                             "과대 시각 비율 무가중 %": float((fcc > ac).mean() * 100), "최적 배율": float(MULT[i]),
                             "오라클 W 백만": float(wm[i]) / M, "오라클 ΔW 백만": (float(wm[i]) - w1) / M})
    R = pd.DataFrame(rows)
    # 요약: 칸별 4칸 평균, 세 칸 합의 4칸 평균
    A = R.groupby("칸", sort=False).agg(**{"W(m=1.00) 백만": ("W(m=1.00) 백만", "mean"), "과대 시각 비율 가중 %": ("과대 시각 비율 가중 %", "mean"),
                                           "과대 시각 비율 무가중 %": ("과대 시각 비율 무가중 %", "mean"), "최적 배율(평균)": ("최적 배율", "mean"),
                                           "오라클 ΔW 백만": ("오라클 ΔW 백만", "mean")}).reindex(CELLS)
    tot = R.groupby(["세트", "fold"])["오라클 ΔW 백만"].sum().rename("세 칸 오라클 ΔW 합 백만")
    avg = float(tot.mean())
    closed = avg > THRESH
    print("\n=== 칸×세트×fold ===\n" + R.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    print("\n=== 칸별 4칸(세트 2 × fold 2) 평균 ===\n" + A.to_string(float_format=lambda v: f"{v:,.3f}"))
    print("\n=== 세 칸 오라클 ΔW 합 (세트·fold별, 백만 원) ===\n" + tot.to_string(float_format=lambda v: f"{v:,.3f}"))
    print(f"\n두 세트·두 fold 평균 {avg:+.3f}M, 기준 {THRESH:+.1f}M → " + ("기준보다 덜 줄어듦(> −1.2M): 날씨 칸별 보정은 닫는다" if closed else "기준 이상으로 줄어듦(≤ −1.2M): 닫지 않는다"))
    out = pd.concat([R.assign(구분="칸×세트×fold"),
                     A.reset_index().assign(구분="칸별 4칸 평균"),
                     tot.reset_index().assign(구분="세 칸 합").rename(columns={"세 칸 오라클 ΔW 합 백만": "오라클 ΔW 백만"}),
                     pd.DataFrame([{"구분": "결론", "칸": "세 칸 합 4칸 평균", "오라클 ΔW 백만": avg,
                                    "결론": ("닫는다 (> −1.2M)" if closed else "닫지 않는다 (≤ −1.2M)")}])], ignore_index=True)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"저장: {OUT}")


if __name__ == "__main__":
    main()
