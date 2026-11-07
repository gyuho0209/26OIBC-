"""D3 시간 평활 진단 (2026-11-07, 사용자 지시, 판정에 쓰지 않음, 학습 없음). experiment_log에 쓰지 않는다.

    python src/diag_1107_smooth.py

대상: 로컬 기준 P8+DG 묶음 예측 (cv3_p8.bundle_w_p8, fold2·3 × S1·S2 4칸). 기준 W가 로그 cv3p8와 1원 이내인지 먼저 확인한다(cv3_p9.check_p8_base).
평활: 같은 묶음·같은 대상일(ts − 1시간의 날짜) 안에서 커널 [0.25, 0.5, 0.25]를 한 번 적용한다.
  이웃 시각(ts ± 1시간)이 같은 대상일에 없으면(날짜의 양 끝) 남은 가중치 합으로 나눠 정규화한다. 커널은 이것 하나만 쓴다.
  DG 뒤 최종 예측에 적용하며, 밤 시각도 날짜 안의 행이면 그대로 적용한다(예측 0이던 행으로 번진 몫은 따로 보고한다).
ΔW = 평활 W − P8+DG W, 같은 세트·fold끼리. 참고로 시간대별 ΔW와 예측 0이던 행의 ΔW를 낸다.
출력: outputs/diag_1107_smooth.txt (집계만, 원본 행 없음)
"""
from __future__ import annotations
import datetime, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE, settle
from validate import OUTD
from cv3_seedsets import fmt
from cv3_fx import RUN_SETS, JUDGE, BANDS, dg_params
import cv3_p8 as Q8
import cv3_p9 as Q9

M_ = 1e6
KERNEL = (0.25, 0.5, 0.25)
OUT = f"{OUTD}/diag_1107_smooth.txt"


def smooth(group: np.ndarray, d: np.ndarray, ts: pd.Series, fc: np.ndarray) -> tuple[np.ndarray, int]:
    """같은 (묶음, 대상일)에서 ts가 정확히 1시간 차이인 앞뒤 행만 이웃으로 쓴다. 입력은 (묶음, ts) 순서여야 한다.
    반환 (평활 예측, 이웃이 하나뿐인 행 수)."""
    t = pd.DatetimeIndex(ts).as_unit("ns").asi8     # 저장 예측의 ts는 마이크로초 단위라 나노초로 맞춘 뒤 비교한다
    hour_ns = pd.Timedelta(hours=1).value
    same_prev = np.r_[False, (group[1:] == group[:-1]) & (d[1:] == d[:-1]) & (t[1:] - t[:-1] == hour_ns)]
    same_next = np.r_[same_prev[1:], False]
    prev = np.r_[0.0, fc[:-1]]
    nxt = np.r_[fc[1:], 0.0]
    a, b, c = KERNEL
    num = a * np.where(same_prev, prev, 0.0) + b * fc + c * np.where(same_next, nxt, 0.0)
    den = a * same_prev + b + c * same_next
    return num / den, int((same_prev ^ same_next).sum())


def row_w(g: pd.DataFrame, fc: np.ndarray, smp: pd.Series) -> np.ndarray:
    return PENALTY_RATE * g.ts.map(smp).to_numpy() * k_of(g.ts) * np.abs(fc - g.actual.to_numpy())


def main() -> None:
    t0 = time.time()
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    par = dg_params(sites, cap)
    Q9.check_p8_base(par, mirror, cap, smp, smp_df, log)

    rows, bands = [], []
    for s in RUN_SETS:
        for f in JUDGE:
            g, fc, res, *_ = Q8.bundle_w_p8(s, f, par, mirror, cap, smp, smp_df)
            order = np.lexsort((pd.DatetimeIndex(g.ts).asi8, g.group.to_numpy().astype(str)))
            if not np.array_equal(order, np.arange(len(g))):
                sys.exit(f"[중단] {s} {f} 묶음 프레임이 (묶음, ts) 순서가 아님")
            sm, n_edge = smooth(g.group.to_numpy(), g.d.to_numpy(), g.ts, fc)
            if (sm < 0).any() or not np.isfinite(sm).all():
                sys.exit("[중단] 평활 예측에 음수·비유한 값")
            w0, w1 = float(res["W"]), float(settle(g[["group", "ts", "actual"]].assign(forecast=sm), smp_df)["W"])
            r0, r1 = row_w(g, fc, smp), row_w(g, sm, smp)
            if abs(r0.sum() - w0) >= 1.0 or abs(r1.sum() - w1) >= 1.0:
                sys.exit("[중단] 행 합 W와 settle W가 다름")
            per_day = g.groupby(["group", "d"]).size()
            rows.append({"set": s, "fold": f, "W0": w0, "W1": w1, "dW": w1 - w0, "rows": len(g), "edge": n_edge,
                         "days": len(per_day), "days_not24": int((per_day != 24).sum()),
                         "zero_rows": int((fc == 0).sum()), "zero_spread": int(((fc == 0) & (sm > 0)).sum()),
                         "dW_zero": float((r1 - r0)[fc == 0].sum()),
                         "abs_change": float(np.abs(sm - fc).mean() / fc.mean())})
            for name, hours in BANDS:
                m = g.hour.isin(hours).to_numpy()
                bands.append({"set": s, "fold": f, "band": name, "dW": float((r1 - r0)[m].sum())})
            print(f"{s} {f}: ΔW {(w1 - w0) / M_:+.3f}M", flush=True)
    R, B = pd.DataFrame(rows), pd.DataFrame(bands)

    L = [f"D3 시간 평활 진단 ({datetime.datetime.now():%Y-%m-%d %H:%M}, 판정에 쓰지 않음, 학습 없음, experiment_log 기록 없음)",
         "대상: 로컬 기준 P8+DG 묶음 예측 (cv3_p8.bundle_w_p8, 로그 cv3p8 4칸과 1원 이내 확인). 평활 = 같은 묶음·대상일 안에서 [0.25, 0.5, 0.25] 한 번,",
         "날짜 양 끝은 남은 가중치 합으로 정규화. DG 뒤 최종 예측에 적용. 커널은 이것 하나만.",
         "",
         "  세트 | fold  | P8+DG W (M) | 평활 W (M) | ΔW (M) | 예측 변화 크기(|평활 − 원래| 평균 ÷ 원래 평균)"]
    for r in rows:
        L.append(f"  {r['set']:<4} | {r['fold']:<5} | {r['W0'] / M_:11.3f} | {r['W1'] / M_:10.3f} | {r['dW'] / M_:+6.3f} | {r['abs_change'] * 100:.2f}%")
    L += [f"  4칸 평균 ΔW {R.dW.mean() / M_:+.3f}M (W 감소 칸 {int((R.dW < 0).sum())}/4), fold2 평균 {R[R.fold == 'fold2'].dW.mean() / M_:+.3f}M, "
          f"fold3 평균 {R[R.fold == 'fold3'].dW.mean() / M_:+.3f}M",
          "",
          "참고 (4칸 평균, 백만 원): 시간대별 ΔW"]
    bm = B.groupby("band", sort=False).dW.mean()
    L.append("  " + ", ".join(f"{k} {v / M_:+.3f}" for k, v in bm.items()) + f" (합 {bm.sum() / M_:+.3f})")
    L += [f"참고: 원래 예측 0이던 행으로 번진 몫 ΔW {R.dW_zero.mean() / M_:+.3f}M (4칸 평균). "
          f"예측 0 행 중 평활 뒤 양수가 된 행 칸당 평균 {R.zero_spread.mean():,.0f}개 / 예측 0 행 {R.zero_rows.mean():,.0f}개",
          f"참고: 칸당 행 {int(R.rows.mean()):,}개, (묶음, 대상일) {int(R.days.mean()):,}개, 그중 24행이 아닌 것 칸당 평균 {R.days_not24.mean():.1f}개, "
          f"이웃이 하나뿐인 행(날짜 양 끝·빠진 시각) 칸당 평균 {R.edge.mean():,.0f}개",
          "",
          f"실행 시간 {fmt(time.time() - t0)}",
          "주의: 검증 구간 W로 잰 사후 진단이다. 판정·후처리 변경 근거로 쓰지 않는다."]
    text = "\n".join(L) + "\n"
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("\n" + text, flush=True)


if __name__ == "__main__":
    main()
