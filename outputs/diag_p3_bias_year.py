"""P3+DG·G2+DG 검증 구간 연도별 한낮 묶음 편향 (학습 없음, 참고 출력, 2026-11-06 사용자 지시). 판정·보정에는 쓰지 않는다.

    python outputs/diag_p3_bias_year.py

배경 (기록): 사용자 진단 요청 "P3 결합의 묶음 잔차로 DG 기울기 s·t̄를 cv3_dg와 같은 방식으로 다시 재서 G2 기준 값과 비교"는
  전제(DG 기울기 = G2 잔차로 잰 값)가 틀려 닫았다(사용자 결정, 1번). cv3_dg.slope_s·t_bar는 학습 구간의 실적과 A 실측 운량(맑은 시각 선택)만으로
  성능비(PR) 추세를 재고 모델 예측을 쓰지 않으므로, s·t̄는 E4·G2·P3 어떤 모델에도 같다(fold2 −0.554%/년·2.718년, fold3 −1.019%/년·3.619년).
  같은 방식으로 다시 재면 같은 값이 나와 P3+DG 대비 ΔW는 0이다.

정의: 저장 예측(cv3g2 G2, cv3p3 CatBoost E4csF1G2cb), fold2·3 × S1·S2. 묶음 = mirror, 세트 안 시드 3개 발전소별 중앙값 → 묶음 합(cv3_bc.bundles).
  P3+DG = cv3_p3.bundle_w_p3(0.5 × G2 + 0.5 × CatBoost, 그 뒤 DG), G2+DG = G2 묶음 합 × DG 배율(0 미만은 0). 두 W가 로그(cv3p3·cv3g2)와 1원 이내인지 확인.
  한낮 = ts의 시 11~15. 연도 = 대상일(ts − 1시간 날짜)의 연도. 편향 = (예측 − 실적) ÷ 그 시각 묶음 가동 설비용량(cv3_bc.bundles cap) × 100,
  (묶음, ts) 행의 중앙값. 양수 = 과대예측.
저장: outputs/diag_p3_bias_year.csv, outputs/diag_p3_bias_year.txt. 원본 행은 출력하지 않는다. 평가 구간 smp.csv는 쓰지 않는다.
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import pipeline as P
from scoring import settle
from validate import OUTD
from cv3_bc import bundles
from cv3_dg import years
from cv3_fx import RUN_SETS, JUDGE, dg_params
from cv3_p2 import dg_apply
import cv3_p3 as C3
from rejudge_tiers import check_log

MID = range(11, 16)
CSV = os.path.join(OUTD, "diag_p3_bias_year.csv")
TXT = os.path.join(OUTD, "diag_p3_bias_year.txt")


def main() -> None:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    par = dg_params(sites, cap)
    Wp, Wg, rows = {}, {}, []
    for f in JUDGE:
        s_, tb, n = par[f]
        for s in RUN_SETS:
            gs, fc_p3, rp, _, _ = C3.bundle_w_p3(s, f, par, mirror, cap, smp, smp_df)
            g2 = bundles(s, f, mirror, cap, tag="E4csF1G2")
            if not (g2[["group", "ts"]].equals(gs[["group", "ts"]]) and np.array_equal(g2.actual, gs.actual)):
                sys.exit("[중단] G2 묶음 행이 P3와 다름")
            fc_g2 = dg_apply(g2.forecast.to_numpy(dtype="float64"), s_, years(g2.ts), tb)
            Wp[(s, f)] = rp["W"]
            Wg[(s, f)] = settle(g2[["group", "ts", "actual"]].assign(forecast=fc_g2), smp_df)["W"]
            mid = g2.hour.isin(MID).to_numpy()
            yr = pd.DatetimeIndex(pd.to_datetime(g2.d)).year.to_numpy()
            capb = g2.cap.to_numpy(dtype="float64")
            act = g2.actual.to_numpy(dtype="float64")
            for y in sorted(set(yr[mid])):
                m = mid & (yr == y)
                rows.append({"fold": f, "set": s, "year": int(y), "rows": int(m.sum()), "days": int(pd.Series(g2.d[m]).nunique()),
                             "G2+DG": float(np.median((fc_g2[m] - act[m]) / capb[m] * 100)),
                             "P3+DG": float(np.median((fc_p3[m] - act[m]) / capb[m] * 100))})
    check_log(Wp, {(s, f): f"cv3p3:P3:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "P3+DG")
    check_log(Wg, {(s, f): f"cv3g2:G2:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "G2+DG")
    t = pd.DataFrame(rows)
    t.to_csv(CSV, index=False, encoding="utf-8-sig")
    w = t.pivot_table(index=["fold", "year"], columns="set", values=["G2+DG", "P3+DG"])
    w.columns = [f"{a} {b}" for a, b in w.columns]
    w["G2+DG 평균"] = w[["G2+DG S1", "G2+DG S2"]].mean(axis=1)
    w["P3+DG 평균"] = w[["P3+DG S1", "P3+DG S2"]].mean(axis=1)
    w["P3+DG 부호"] = np.where(w["P3+DG 평균"] > 0, "+ (과대)", np.where(w["P3+DG 평균"] < 0, "− (과소)", "0"))
    days = t[t.set == "S1"].set_index(["fold", "year"])[["days", "rows"]]
    w = days.join(w).reset_index()
    pd.set_option("display.width", 220)
    txt = ("P3+DG·G2+DG 검증 구간 연도별 한낮(ts 11~15) 묶음 편향 중앙값, (예측 − 실적) ÷ 묶음 가동 설비용량 × 100 (%), 참고 출력\n"
           "W 확인: P3+DG = 로그 cv3p3, G2+DG = 로그 cv3g2 (4칸 모두 1원 이내)\n"
           "s·t̄ (모델과 무관, 실적 PR): " + ", ".join(f"{f} {v[0] * 100:+.3f}%/년, {v[1]:.3f}년 ({v[2]}곳)" for f, v in par.items()) + "\n\n"
           + w.round(3).to_string(index=False) + "\n")
    print(txt)
    with open(TXT, "w", encoding="utf-8") as fh:
        fh.write(__doc__ + "\n=== 결과 ===\n" + txt)


if __name__ == "__main__":
    main()
