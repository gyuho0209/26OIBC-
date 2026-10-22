"""편향 보정 후처리 BC2 — 맑은 날 11~15시 묶음×시각 편향 빼기 (학습 없음, E4 S1·S2 저장 예측 재사용, mirror).

    python src/cv3_seedsets.py        # 선행: E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet). 없으면 학습하지 않고 중단
    python src/cv3_bc.py              # 계산 → 판정 → experiment_log 기록 (이미 있는 행은 추가 안 함)
    python src/cv3_bc.py --no-log     # 표 출력만

판정 규칙: CLAUDE.md [BC] (2026-10-11 실행 전 고정). BC1(묶음×계절×시각)은 cv3_bias b)와 사실상 같아 실행 전에 제외.
BC2 (세트마다 그 세트의 E4 예측으로 따로):
  맑은 날 = 대상일 11~15시 A 예보 운량의 전국 평균 ≤ 임계값.
            예보 운량: round 17 (D-1 17:00 발행), 결측이면 round 10 (D-1 10:00 발행) → 예측 시점 D-1 17:00에 사용 가능.
            전국 평균: 관측소·대상일별 11~15시 평균을 sites.csv 설비용량(그 관측소를 쓰는 발전소 합, 정적 메타)으로 가중.
            실측 기상은 쓰지 않음.
  임계값  = 직전 fold 대상일들의 위 운량을 순위로 3등분한 하위 1/3의 최댓값 (예보만 사용, 대상 fold 시작 전에 확정).
  보정표  = 직전 fold 검증 구간의 맑은 날 11~15시 행에서 (묶음, 시각)별 오차율 중앙값.
            오차율 = (묶음 예측 − 묶음 실적) ÷ 그 시각 묶음 가동 설비용량.
            직전 fold의 실적·예측 = 대상 fold 시작 전에 확정된 정보. 단 적용 구간 첫 대상일의 전날(직전 fold 마지막 날)은 뺌.
  적용    = 대상 fold의 맑은 날 11~15시 행만: 보정 예측 = max(0, 묶음 예측 − 보정값 × 그 시각 묶음 가동 설비용량).
            나머지 행은 E4 그대로.
  가동 설비용량 = 그 시각 예측 행(저장 예측 프레임의 행)이 있는 발전소의 설비용량 합. 실적 값으로 정하지 않음.
            (평가 구간에서는 sites.csv의 묶음 설비용량 합)
  fold2 ← fold1 보정표, fold3 ← fold2 보정표. fold1은 직전 검증 오차가 없어 제외.
판정: 판정 v2 (rejudge_tiers.v2_stats·tier_v2)를 fold2·fold3 두 개로 계산 (v2_stats(folds=...): A·R·R_s는 2 fold 평균,
      부트스트랩도 2 fold). CAP → 최고 판정 리더보드 후보, 운영 모델 E4 유지.
참고 (판정에 안 씀): cv3_bias b) 시각×계절 (S0, 2026-10-05) 로그 ΔW.
로그: cv3bc:BC2:<세트>:<fold> (fold2·3), memo:BC2 판정.
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle, k_of, PENALTY_RATE
from validate import OUTD, log_experiment
from cv3_seedsets import SETS, FOLD_NAMES, ensemble, load_saved, pred_path
from rejudge_tiers import v2_stats, tier_v2, check_log

M = 1e6
RUN_SETS = ["S1", "S2"]
HOURS = list(range(11, 16))
APPLY = {"fold2": "fold1", "fold3": "fold2"}           # 적용 fold ← 보정표를 만드는 직전 fold
JUDGE_FOLDS = list(APPLY)
TAG = "BC2"
CAP_TIER = "리더보드 후보"
MEMO = "memo:BC2 판정"
REF_B = "cv3bias:b) 시각×계절"


def fc_cloud_nat(sites: pd.DataFrame) -> pd.Series:
    """대상일별 11~15시 A 예보 운량 전국 가중 평균 (%). round 17 (D-1 17:00), 결측이면 round 10 (D-1 10:00). 실측 미사용."""
    w = sites.groupby("wa_station").capacity_kw.sum()
    fc = pd.read_parquet(f"{P.RAW}/train/forecast_wa.parquet", columns=["wa_station", "round", "ts", "wa_cloud"])
    fc = fc[fc.ts.dt.hour.isin(HOURS) & fc.wa_station.isin(w.index) & fc["round"].isin(P.ROUNDS)]
    fc = fc.pivot_table(index=["wa_station", "ts"], columns="round", values="wa_cloud")
    f = fc[17].fillna(fc[10]).dropna().rename("fc").reset_index()
    f["d"] = P.target_date(f.ts)
    sd = f.groupby(["wa_station", "d"]).fc.mean().reset_index()
    sd["w"] = sd.wa_station.map(w)
    g = sd.assign(x=sd.fc * sd.w).groupby("d")[["x", "w"]].sum()
    return g.x / g.w


def bundles(s: str, f: str, mirror: pd.Series, cap: pd.Series, tag: str = "E4") -> pd.DataFrame:
    """세트 앙상블(기본 E4, tag = 저장 예측 이름) → 묶음별 [group, ts, actual, forecast, cap(가동 설비용량), d(대상일), hour]."""
    raw = ensemble(load_saved(tag, s, f), SETS[s])
    x = raw.assign(group=raw.site_id.map(mirror), cap=raw.site_id.map(cap))
    g = x.groupby(["group", "ts"], as_index=False).agg(actual=("energy", "sum"), forecast=("kwh", "sum"),
                                                       cap=("cap", "sum"))
    g["d"] = P.target_date(g.ts).to_numpy()
    g["hour"] = g.ts.dt.hour
    return g


def threshold(cl: pd.Series, days: pd.Index) -> float:
    """직전 fold 대상일의 예보 운량을 순위로 3등분한 하위 1/3의 최댓값."""
    x = cl.reindex(days)
    assert x.notna().all(), f"예보 운량 없는 날 {x.isna().sum()}"
    return float(x[pd.qcut(x.rank(method="first"), 3, labels=False) == 0].max())


def clear_rows(g: pd.DataFrame, cl: pd.Series, thr: float) -> np.ndarray:
    return ((g.d.map(cl) <= thr) & g.hour.isin(HOURS)).to_numpy()


def day_w(g: pd.DataFrame, fc: np.ndarray, smp: pd.Series) -> pd.Series:
    """일 단위 W (원). 대상일 = ts − 1h. cv3_seedsets.daily_W 와 같은 식 (묶음 프레임에서)."""
    w = PENALTY_RATE * g.ts.map(smp).to_numpy() * k_of(g.ts) * np.abs(fc - g.actual.to_numpy())
    return pd.Series(w).groupby(g.d.to_numpy()).sum()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-log", action="store_true", help="표 출력만 (experiment_log 기록 안 함)")
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    miss = [pred_path("E4", s, f) for s in RUN_SETS for f in FOLD_NAMES if not os.path.exists(pred_path("E4", s, f))]
    if miss:
        sys.exit(f"[중단] 저장된 E4 예측 없음 (학습하지 않음): {miss}")
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    cl = fc_cloud_nat(sites)

    G = {(s, f): bundles(s, f, mirror, cap) for s in RUN_SETS for f in FOLD_NAMES}
    Wb = {("base", s, f): settle(G[(s, f)][["group", "ts", "actual", "forecast"]], smp_df)["W"]
          for s in RUN_SETS for f in FOLD_NAMES}
    check_log(Wb, {("base", s, f): f"cv3seed:E4:{s}:{f}" for s in RUN_SETS for f in FOLD_NAMES}, log, "기준 E4")
    print("기준 E4 저장 예측의 fold W = 로그 cv3seed:E4 (1원 이내) 확인")

    W, D, res, info, tabs = {}, {}, {}, [], {}
    for f, prev in APPLY.items():
        days_prev = pd.Index(sorted(G[("S1", prev)].d.unique()))
        thr = threshold(cl, days_prev)
        drop_day = min(G[("S1", f)].d) - pd.Timedelta(days=1)            # 적용 구간 첫 대상일의 전날
        assert drop_day == max(days_prev), (drop_day, max(days_prev))
        days_f = pd.Index(sorted(G[("S1", f)].d.unique()))
        n_prev = int((cl.reindex(days_prev) <= thr).sum() - (cl[drop_day] <= thr))
        info.append({"적용 fold": f, "보정표 fold": prev, "임계값(예보 운량 %)": thr,
                     "보정표 맑은 날 수": n_prev, "제외한 전날": str(drop_day),
                     "적용 맑은 날 수": int((cl.reindex(days_f) <= thr).sum()), "적용 fold 일수": len(days_f)})
        for s in RUN_SETS:
            gp, g = G[(s, prev)], G[(s, f)]
            mp = clear_rows(gp, cl, thr) & (gp.d != drop_day).to_numpy()
            xp = gp[mp]
            tab = ((xp.forecast - xp.actual) / xp.cap).groupby([xp.group, xp.hour]).median().rename("b")
            tabs[(s, f)] = tab
            m = clear_rows(g, cl, thr)
            b = g[["group", "hour"]].merge(tab.reset_index(), on=["group", "hour"], how="left").b.to_numpy()
            assert not np.isnan(b[m]).any(), "보정표에 없는 셀"
            fc = g.forecast.to_numpy().copy()
            fc[m] = np.clip(fc[m] - b[m] * g.cap.to_numpy()[m], 0, None)
            res[(s, f)] = settle(g[["group", "ts", "actual"]].assign(forecast=fc), smp_df)
            W[("cand", s, f)] = res[(s, f)]["W"]
            W[("base", s, f)] = Wb[("base", s, f)]
            D[("cand", s, f)] = day_w(g, fc, smp)
            D[("base", s, f)] = day_w(g, g.forecast.to_numpy(), smp)
            for kind in ("cand", "base"):
                assert abs(D[(kind, s, f)].sum() - W[(kind, s, f)]) < 1.0, "일 단위 합계 ≠ fold W"
            e0 = ((g.forecast - g.actual) / g.cap).to_numpy()[m]
            e1 = ((fc - g.actual.to_numpy()) / g.cap.to_numpy())[m]
            info.append({"적용 fold": f, "세트": s, "적용 행 평균 오차율% 보정 전": e0.mean() * 100,
                         "보정 후": e1.mean() * 100, "적용 행 수": int(m.sum())})

    I = pd.DataFrame(info)
    for c in [c for c in I.columns if c.endswith("수")]:
        I[c] = I[c].astype("Int64")
    print("\n=== 맑은 날 임계값·일수 (예보만, 세트 무관) ===")
    print(I[I.세트.isna()].dropna(axis=1, how="all").to_string(index=False))
    print("\n=== 보정표: 맑은 날 11~15시 오차율 중앙값 (설비용량 대비 %, +면 그만큼 낮춤) ===")
    bt = pd.DataFrame({f"{s} {f}": tabs[(s, f)] * 100 for f in JUDGE_FOLDS for s in RUN_SETS})
    print(bt.round(2).to_string())
    print("\n=== 적용 행 평균 오차율 (설비용량 대비 %, 묶음·시각 평균) ===")
    print(I[I.세트.notna()].dropna(axis=1, how="all").round(2).to_string(index=False))

    print("\n=== W (원) ===")
    for s in RUN_SETS:
        t = pd.DataFrame({f: {"E4": W[("base", s, f)], "BC2": W[("cand", s, f)],
                              "ΔW": W[("cand", s, f)] - W[("base", s, f)]} for f in JUDGE_FOLDS})
        print(f"[{s}]\n" + t.apply(lambda c: c.map(lambda v: f"{v:,.0f}")).to_string())

    st = v2_stats(W, D, folds=JUDGE_FOLDS)
    raw_tier = tier_v2(st)
    final = CAP_TIER if raw_tier == "채택" else raw_tier
    bad = [f for f, v in st["guard_lo"].items() if v > 0]
    print("\n=== 판정 v2 (fold2·fold3 두 개로 계산, 후보 − E4) ===")
    print(f"A (두 세트 평균 ΔW의 2 fold 평균) = {st['A']:+.3f} 백만원")
    print(f"R = {st['R'] * 100:+.3f}%  (fold별 r: " + ", ".join(f"{f} {v * 100:+.3f}%" for f, v in st["r"].items()) + ")")
    print("R_S1 = {:+.3f}%, R_S2 = {:+.3f}%".format(st["R_set"]["S1"] * 100, st["R_set"]["S2"] * 100))
    print(f"R 80번째 백분위 = {st['R_q80'] * 100:+.3f}%, R 95번째 백분위 = {st['R_q95'] * 100:+.3f}%")
    print("fold 가드 하한 (두 세트 평균 ΔW 합의 부트스트랩 5번째 백분위, 백만원): "
          + ", ".join(f"{f} {v:+.3f}" for f, v in st["guard_lo"].items()) + f" → 위반 {','.join(bad) if bad else '없음'}")
    print(f"판정 v2 (규칙): {raw_tier} → 최종 (CAP 적용): {final}. 운영 모델 E4 유지.")

    ref = log.set_index("experiment").val_W
    rb = {f: (ref[f"{REF_B}:{f}"] - ref[f"cv3bias:보정 없음:{f}"]) / M for f in JUDGE_FOLDS}
    print("\n(참고, 판정에 안 씀) cv3_bias b) 시각×계절, 시드 세트 S0, 2026-10-05: ΔW "
          + ", ".join(f"{f} {v:+.3f}M" for f, v in rb.items()) + f", 평균 {np.mean(list(rb.values())):+.3f}M → 당시 판정 기각")

    if a.no_log:
        return
    names = [f"cv3bc:{TAG}:{s}:{f}" for s in RUN_SETS for f in JUDGE_FOLDS]
    if log.experiment.isin(names).any():
        print("\nexperiment_log에 cv3bc 행이 이미 있음 → 추가 안 함")
    else:
        log_experiment([(f"cv3bc:{TAG}:{s}:{f}",
                         f"3구간 {f} | E4 시드세트 {s} {SETS[s]} 중앙값 앙상블 + BC2 맑은 날 11~15시 편향 보정"
                         f"(보정표 {APPLY[f]}, 설비용량 %) | 구성 mirror",
                         res[(s, f)]["S"], res[(s, f)]["W"], res[(s, f)]["R"], res[(s, f)]["AE"])
                        for s in RUN_SETS for f in JUDGE_FOLDS])
        print("\nexperiment_log에 cv3bc 행 4개 추가")
    if (log.experiment == MEMO).any():
        print(f"experiment_log에 '{MEMO}' 행이 이미 있음 → 추가 안 함")
    else:
        dws = {s: "/".join(f"{(W[('cand', s, f)] - W[('base', s, f)]) / M:+.2f}" for f in JUDGE_FOLDS) for s in RUN_SETS}
        text = (f"BC2(맑은 날 11~15시 묶음×시각 편향 보정, 직전 fold 보정표, 설비용량 % 단위, src/cv3_bc.py): "
                f"판정 v2를 fold2·fold3 두 개로 계산 → {raw_tier}, 최종 {final}. A {st['A']:+.2f}M, R {st['R'] * 100:+.3f}%, "
                f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, "
                f"R_S1 {st['R_set']['S1'] * 100:+.3f}%, R_S2 {st['R_set']['S2'] * 100:+.3f}%, "
                f"가드 위반 {','.join(bad) if bad else '없음'}. ΔW(fold2/fold3) S1 {dws['S1']}, S2 {dws['S2']}. "
                f"판정 규칙은 CLAUDE.md [BC]에 실행 전 고정. BC1(묶음×계절×시각)은 cv3_bias b)와 사실상 같아 실행 전 제외. "
                f"채택 불가(CAP), 운영 모델 E4 유지.")
        log_experiment([(MEMO, text, "NA", "NA", "NA", "NA")])
        print(f"experiment_log에 '{MEMO}' 행 추가")


if __name__ == "__main__":
    main()
