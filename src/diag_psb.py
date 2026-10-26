"""진단 (학습 없음, 읽기 전용): [PSB] 발전소별 맑은 날 모양 보정 상한. 규칙: CLAUDE.md [PSB] (2026-10-27 실행 전 고정).

    python src/cv3_cstarget.py        # 선행: cs S1·S2 시드별 예측 (cv3_seedpred_E4cstgt_<세트>_<fold>.parquet). 없으면 중단
    python src/diag_psb.py

대상 = cs+DG: cs 세트 앙상블(시드 3개 중앙값) 발전소 예측 × (1 + s(t − t̄)), 0 미만은 0.
  s·t̄ = cv3_dg.slope_s·t_bar (fold별 학습 구간, cv3csdg와 같은 값). 배율이 발전소와 무관하므로 발전소 단위로 곱해도
  묶음 합은 cv3csdg와 같다 → mirror 묶음 W가 로그 cv3csdg:<세트>:<fold>와 1원 이내인지 먼저 확인 (다르면 중단).
맑은 시각 = [DG]와 같은 기준 (diag_pr_trend.clear_hours: A 실측 운량 ≤ 10 · 태양고도 ≥ 30°, 장애 표시 exclude_run 행 제외),
  그 fold 검증 구간 행만. 실측 운량은 이 진단에만 사용 (피처·학습 미사용, R5).
비율 = 실적 이용률 ÷ cs+DG 예측 이용률 = 실적 ÷ 예측 (같은 발전소·시각, 실적은 채점과 같은 저장 예측 파일의 energy).
  예측 ≤ 0인 맑은 시각은 비율에서 뺀다.
m(발전소, 시각, 계절) = 칸 비율 중앙값 ÷ 그 발전소의 맑은 시각 전체 비율 중앙값 (수준은 빼고 모양만).
  시각 = ts의 시, 계절 = ts의 월 3~5 / 6~8 / 9~11 / 12~2. 칸 맑은 시각 < 10 → m = 1.
  발전소 전체 중앙값이 0 이하면 그 발전소의 m = 1 (나눗셈 불가, 개수 출력). m은 0.8~1.2로 자른다.
보정 예측 = cs+DG 발전소 예측 × m (모든 시각, 칸이 없으면 m = 1) → mirror 묶음 합 → W.
상한 = (보정 후 W − cs+DG W)의 S1·S2·fold2·3 평균. 검증 구간 실적으로 m을 만들어 같은 구간에 적용한 낙관값.
[DIAG] 기준: 감소 ≥ 2백만 원 → 실험 후보, 1~2백만 원 → 보류, < 1백만 원 → 제외.
분해: k=3(ts의 시 11~15) / 그 밖 시각의 W. 칸 통계: 낮 칸(예측 > 0인 행이 있는 칸) 중 m ≠ 1 비율, 잘린 칸, m 분포.
결과: outputs/diag_psb.csv. 원본 행은 출력하지 않는다 (집계만). experiment_log 기록 없음.
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle, k_of, PENALTY_RATE
from validate import OUTD
from cv3 import FOLDS
from cv3_seedsets import SETS, pred_path, ensemble, load_saved
from cv3_dg import slope_s, t_bar, years, EPOCH, YEAR, MIN_SITES
from diag_pr_trend import clear_hours

M = 1e6
RUN_SETS = ["S1", "S2"]
JUDGE = ["fold2", "fold3"]
CS_TAG = "E4cstgt"
MIN_N, M_LO, M_HI = 10, 0.8, 1.2
TOL = 1.0                                            # 원. 로그 W와 같은지 판단
SEASON = {3: "봄", 4: "봄", 5: "봄", 6: "여름", 7: "여름", 8: "여름",
          9: "가을", 10: "가을", 11: "가을", 12: "겨울", 1: "겨울", 2: "겨울"}
OUT = f"{OUTD}/diag_psb.csv"


def bundle(raw: pd.DataFrame, fc: np.ndarray, mirror: pd.Series) -> pd.DataFrame:
    """발전소 예측 → mirror 묶음 [group, ts, actual, forecast]."""
    x = raw[["site_id", "ts", "energy"]].assign(group=raw.site_id.map(mirror), fc=fc)
    return x.groupby(["group", "ts"], as_index=False).agg(actual=("energy", "sum"), forecast=("fc", "sum"))


def w_split(g: pd.DataFrame, smp: pd.Series) -> dict:
    """묶음 프레임의 시간별 W를 k=3(11~15시) / 그 밖으로 나눈 합 (원)."""
    k = k_of(g.ts)
    w = PENALTY_RATE * g.ts.map(smp).to_numpy() * k * np.abs(g.forecast.to_numpy() - g.actual.to_numpy())
    return {"k3": float(w[k == 3].sum()), "other": float(w[k != 3].sum()), "all": float(w.sum())}


def shape_m(raw: pd.DataFrame, p: np.ndarray, clear: np.ndarray) -> tuple[np.ndarray, dict]:
    """칸별 m을 만들고 모든 행에 붙인 배열과 칸 통계를 돌려준다."""
    d = raw[["site_id"]].assign(hour=raw.ts.dt.hour.to_numpy(), season=raw.ts.dt.month.map(SEASON).to_numpy(), p=p)
    use = clear & (p > 0)
    c = d[use].assign(r=raw.energy.to_numpy()[use] / p[use])
    site_med = c.groupby("site_id").r.median()
    cell = c.groupby(["site_id", "hour", "season"]).r.agg(["median", "size"])
    base = cell.index.get_level_values("site_id").map(site_med).to_numpy()
    ok = (cell["size"].to_numpy() >= MIN_N) & (base > 0)
    raw_m = np.where(ok, cell["median"].to_numpy() / np.where(base > 0, base, 1.0), 1.0)
    cell["m"] = np.clip(raw_m, M_LO, M_HI)
    key = pd.MultiIndex.from_frame(d[["site_id", "hour", "season"]])
    m = cell.m.reindex(key).fillna(1.0).to_numpy()
    day = d[d.p > 0].groupby(["site_id", "hour", "season"]).p.sum()   # 낮 칸 = 예측 > 0인 행이 있는 칸
    mc = cell.m.reindex(day.index).fillna(1.0)
    ne = mc != 1.0
    q = cell.loc[ok, "m"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]) if ok.any() else pd.Series(dtype=float)
    st = {"clear_rows": int(clear.sum()), "clear_rows_p0": int((clear & ~(p > 0)).sum()),
          "sites_base_le0": int((site_med <= 0).sum()),
          "cells_day": len(day), "cells_clear": len(cell), "cells_n10": int(ok.sum()),
          "cells_m_ne1": int(ne.sum()), "share_cells_m_ne1": float(ne.mean()),
          "share_pred_m_ne1": float(day[ne.to_numpy()].sum() / day.sum()),
          "cells_clip_lo": int((ok & (raw_m < M_LO)).sum()), "cells_clip_hi": int((ok & (raw_m > M_HI)).sum()),
          **{f"m_q{int(k * 100):02d}": float(v) for k, v in q.items()},
          "m_mean_predw": float(np.average(m[p > 0], weights=p[p > 0]))}
    return m, st


def main() -> None:
    t0 = time.time()
    pd.set_option("display.width", 220)
    miss = [pred_path(CS_TAG, s, f) for s in RUN_SETS for f in JUDGE if not os.path.exists(pred_path(CS_TAG, s, f))]
    if miss:
        sys.exit(f"[중단] 저장된 cs 예측 없음 (학습하지 않음): {miss}")
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude"])
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen.merge(sites[["site_id", "capacity_kw", "lat", "lon"]], on="site_id", how="left")
    xall = clear_hours(sites)                        # slope_s는 안에서 장애 표시 행을 뺀다 (cv3csdg와 같은 입력)
    x = xall[~xall.exclude_run]
    print(f"맑은 시각 표 {len(x):,}행 (장애 표시 제외, 전 기간)", flush=True)

    rows = []
    for name, start, end in FOLDS:
        if name not in JUDGE:
            continue
        s_, n = slope_s(xall, start, cap)
        tb = t_bar(gen, start)
        print(f"\n{name}: s = {s_ * 100:+.3f} %/년 (대상 {n}곳), t̄ = {tb:.3f}년 ({(EPOCH + tb * YEAR).strftime('%Y-%m-%d')})",
              flush=True)
        if n < MIN_SITES:
            sys.exit(f"[중단] {name} 기울기 대상 {n}곳 < {MIN_SITES} (cv3csdg 판정 fold와 다름)")
        ck = x[(x.ts >= start) & (x.ts <= end)][["site_id", "ts"]]
        ck_idx = pd.MultiIndex.from_frame(ck)
        for st in RUN_SETS:
            raw = ensemble(load_saved(CS_TAG, st, name), SETS[st])
            fac = 1.0 + s_ * (years(raw.ts) - tb)
            p = np.clip(raw.kwh.to_numpy() * fac, 0, None)
            g0 = bundle(raw, p, mirror)
            r0 = settle(g0, smp_df)
            exp = f"cv3csdg:{st}:{name}"
            lw = float(log.loc[log.experiment == exp, "val_W"].iloc[-1])
            diff = r0["W"] - lw
            print(f"  [{st}] cs+DG W {r0['W'] / M:.6f}M vs 로그 {exp} {lw / M:.6f}M → 차이 {diff:+.3f}원", flush=True)
            if abs(diff) >= TOL:
                sys.exit(f"[중단] cs+DG W가 로그와 다름 ({exp}, 차이 {diff:+.3f}원)")
            clear = pd.MultiIndex.from_frame(raw[["site_id", "ts"]]).isin(ck_idx)
            m, cs_ = shape_m(raw, p, clear)
            g1 = bundle(raw, p * m, mirror)
            r1 = settle(g1, smp_df)
            w0, w1 = w_split(g0, smp), w_split(g1, smp)
            for a, b in ((w0["all"], r0["W"]), (w1["all"], r1["W"])):
                assert abs(a - b) < TOL, "시간별 W 합 ≠ settle W"
            rows.append({"세트": st, "fold": name, "s_pct_yr": s_ * 100, "t_bar": tb, "W_log": lw, "W_repro_diff": diff,
                         "W_csdg": r0["W"], "W_psb": r1["W"], "dW": r1["W"] - r0["W"],
                         "W_csdg_k3": w0["k3"], "W_psb_k3": w1["k3"], "dW_k3": w1["k3"] - w0["k3"],
                         "W_csdg_other": w0["other"], "W_psb_other": w1["other"], "dW_other": w1["other"] - w0["other"],
                         **cs_})
            print(f"  [{st}] 보정 후 W {r1['W'] / M:.3f}M, ΔW {(r1['W'] - r0['W']) / M:+.3f}M "
                  f"(k=3 {(w1['k3'] - w0['k3']) / M:+.3f}, 그 밖 {(w1['other'] - w0['other']) / M:+.3f}) | "
                  f"m ≠ 1 칸 {cs_['cells_m_ne1']}/{cs_['cells_day']} ({cs_['share_cells_m_ne1'] * 100:.1f}%), "
                  f"예측량 비중 {cs_['share_pred_m_ne1'] * 100:.1f}% | {time.time() - t0:.0f}초", flush=True)

    t = pd.DataFrame(rows)
    t.to_csv(OUT, index=False, encoding="utf-8-sig")
    show = t.set_index(["세트", "fold"])[["W_csdg", "W_psb", "dW", "dW_k3", "dW_other"]] / M
    print("\n=== W (백만 원) ===\n" + show.round(3).to_string())
    up = float(t.dW.mean())
    k3, ot = float(t.dW_k3.mean()), float(t.dW_other.mean())
    red = -up
    verdict = "실험 후보" if red >= 2 * M else ("보류" if red >= 1 * M else "제외")
    print(f"\n상한 (보정 후 W − cs+DG W, S1·S2·fold2·3 평균) = {up / M:+.3f} 백만 원 "
          f"(k=3 {k3 / M:+.3f}, 그 밖 {ot / M:+.3f}) → 감소 {red / M:.3f} 백만 원 → [DIAG] {verdict}")
    cols = ["cells_day", "cells_clear", "cells_n10", "cells_m_ne1", "share_cells_m_ne1", "share_pred_m_ne1",
            "cells_clip_lo", "cells_clip_hi", "sites_base_le0", "clear_rows", "clear_rows_p0",
            "m_q05", "m_q25", "m_q50", "m_q75", "m_q95", "m_mean_predw"]
    print("\n=== m 칸 통계 ===\n" + t.set_index(["세트", "fold"])[cols].T.round(4).to_string())
    print(f"\n저장: {OUT} | {time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
