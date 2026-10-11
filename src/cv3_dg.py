"""성능 감소 반영 후처리 [DG] (학습 없음, E4 S1·S2 저장 예측 재사용, mirror). 판정 규칙: CLAUDE.md [DG] (2026-10-11 실행 전 고정).

    python src/cv3_seedsets.py        # 선행: E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet). 없으면 학습하지 않고 중단
    python src/cv3_dg.py              # 계산 → 판정 → experiment_log 기록 (이미 있는 행은 추가 안 함)
    python src/cv3_dg.py --no-log     # 표 출력만

보정 예측 = 예측 × (1 + s × (t − t̄)), 0 미만은 0. 발전소·묶음 모두 같은 배율이라 묶음 합계에 곱함.
  s  = 그 fold 학습 구간(ts < fold 시작)의 실적과 A 실측 운량(맑은 시각 선택용)만으로 diag_pr_trend.py와 같은 방법
       (맑은 시각 = A 실측 운량 ≤ 10 · 태양고도 ≥ 30°, 장애 표시 행 제외, 분기 PR 중앙값(맑은 시각 20개 이상),
       분기 고정효과 OLS)으로 구한 발전소별 기울기의 설비용량 가중 중앙값 (1/년).
       대상 발전소 = 학습 구간 유효 분기 중 같은 분기(1~4)가 서로 다른 연도에 2번 이상 있는 발전소 (기준 b).
       생성 시각: 학습 구간 실적·실측 기상 → fold 시작 전에 확정된 고정값. 대상 fold(검증·평가 구간)의 실측은 쓰지 않음.
  t̄  = 그 fold 학습 행(태양고도 > 0, ts < fold 시작, exclude 아님 = 학습 마스크)의 설비용량 가중 평균 시점 (년).
  t  = 대상 시각 (년). 시점 기준 2020-01-01 00:00 KST, 1년 = 365.25일. 결정적 값.
  대상 발전소가 30곳 미만인 fold는 판정에서 제외. 남은 fold로 판정 v2 (rejudge_tiers.v2_stats(folds=...)·tier_v2).
  CAP → 최고 판정 리더보드 후보, 운영 모델 E4 유지. 남은 fold가 1개뿐이면 판정은 참고로만 기록.
참고 (판정에 안 씀): 보정 전후 맑은 날 11~15시 묶음 편향 중앙값 (맑은 날 = cv3_bc.fc_cloud_nat 지표가 그 fold 자기
  날짜의 하위 1/3 이하, 예보만. 편향 = (예측 − 실적) ÷ 가동 설비용량 × 100).
로그: cv3dg:DG:<세트>:<fold> (판정 fold), memo:DG 판정.
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import features as FT
from scoring import settle
from validate import OUTD, log_experiment
from cv3 import FOLDS
from cv3_seedsets import SETS, FOLD_NAMES, pred_path
from cv3_bc import bundles, day_w, fc_cloud_nat, threshold
from rejudge_tiers import v2_stats, tier_v2, check_log
from diag_pr_trend import clear_hours, quarterly, ols_season, MIN_H
from diag_overpred import wmedian

M = 1e6
RUN_SETS = ["S1", "S2"]
MIN_SITES = 30
MID = list(range(11, 16))
EPOCH = pd.Timestamp("2020-01-01 00:00", tz="Asia/Seoul")
YEAR = pd.Timedelta(days=365.25)
TAG = "DG"
CAP_TIER = "리더보드 후보"
MEMO = "memo:DG 판정"


def years(ts) -> np.ndarray:
    return ((pd.DatetimeIndex(ts) - EPOCH) / YEAR).to_numpy(dtype=float)


def slope_s(x: pd.DataFrame, start: pd.Timestamp, cap: pd.Series) -> tuple[float, int]:
    """학습 구간 맑은 시각 → 기준 (b) 발전소별 OLS+계절 기울기 → 설비용량 가중 중앙값 (1/년), 대상 발전소 수."""
    q = quarterly(x[(x.ts < start) & ~x.exclude_run], MIN_H)
    sl = {}
    for sid, d in q.groupby("site_id"):
        if (d.assign(y=d.qi // 4).groupby("qoy").y.nunique() >= 2).any():
            sl[sid] = ols_season(d.sort_values("qi"))
    v = pd.Series(sl)
    if v.empty:
        return float("nan"), 0
    return wmedian(v.to_numpy() / 100.0, cap[v.index].to_numpy()), len(v)


def t_bar(gen: pd.DataFrame, start: pd.Timestamp) -> float:
    """학습 마스크 행(ts < start, exclude 아님, 태양고도 > 0)의 설비용량 가중 평균 시점 (년)."""
    g = gen[(gen.ts < start) & ~gen.exclude]
    elev, _, _ = FT.solar(pd.DatetimeIndex(g.ts), g.lat.to_numpy(), g.lon.to_numpy())
    m = elev > 0
    return float(np.average(years(g.ts[m]), weights=g.capacity_kw.to_numpy()[m]))


def clear_bias(g: pd.DataFrame, fc: np.ndarray, clear: set) -> float:
    m = (g.d.isin(clear) & g.hour.isin(MID)).to_numpy()
    return float(np.median((fc[m] - g.actual.to_numpy()[m]) / g.cap.to_numpy()[m] * 100))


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
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude"])
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen.merge(sites[["site_id", "capacity_kw", "lat", "lon"]], on="site_id", how="left")
    x = clear_hours(sites)
    cl = fc_cloud_nat(sites)

    # ---- 보정값 (fold별 학습 구간 고정)
    par, judged = {}, []
    for name, start, end in FOLDS:
        s, n = slope_s(x, start, cap)
        tb = t_bar(gen, start)
        hrs = pd.date_range(start, end, freq="h")
        rate = s * (years(hrs) - tb) * 100
        par[name] = (s, tb)
        ok = n >= MIN_SITES
        if ok:
            judged.append(name)
        print(f"{name}: s = {s * 100:+.3f} %/년 (대상 {n}곳{'' if ok else f' < {MIN_SITES} → 판정 제외'}), "
              f"t̄ = {tb:.3f}년 ({(EPOCH + tb * YEAR).strftime('%Y-%m-%d')}), "
              f"적용 구간 보정률 평균 {rate.mean():+.3f}% (시작 {rate[0]:+.3f}%, 끝 {rate[-1]:+.3f}%)")
    if not judged:
        sys.exit("[중단] 판정할 fold 없음")

    # ---- W
    G = {(s, f): bundles(s, f, mirror, cap) for s in RUN_SETS for f in judged}
    Wb = {("base", s, f): settle(G[(s, f)][["group", "ts", "actual", "forecast"]], smp_df)["W"]
          for s in RUN_SETS for f in judged}
    check_log(Wb, {("base", s, f): f"cv3seed:E4:{s}:{f}" for s in RUN_SETS for f in judged}, log, "기준 E4")
    print("기준 E4 저장 예측의 fold W = 로그 cv3seed:E4 (1원 이내) 확인")
    W, D, res, bias = {}, {}, {}, []
    for f in judged:
        s_, tb = par[f]
        days = pd.Index(sorted(G[("S1", f)].d.unique()))
        thr = threshold(cl, days)
        clear = set(days[(cl.reindex(days) <= thr).to_numpy()])
        for s in RUN_SETS:
            g = G[(s, f)]
            fac = 1.0 + s_ * (years(g.ts) - tb)
            fc = np.clip(g.forecast.to_numpy() * fac, 0, None)
            res[(s, f)] = settle(g[["group", "ts", "actual"]].assign(forecast=fc), smp_df)
            W[("cand", s, f)], W[("base", s, f)] = res[(s, f)]["W"], Wb[("base", s, f)]
            D[("cand", s, f)] = day_w(g, fc, smp)
            D[("base", s, f)] = day_w(g, g.forecast.to_numpy(), smp)
            for kind in ("cand", "base"):
                assert abs(D[(kind, s, f)].sum() - W[(kind, s, f)]) < 1.0, "일 단위 합계 ≠ fold W"
            bias.append({"fold": f, "세트": s, "보정 전": clear_bias(g, g.forecast.to_numpy(), clear),
                         "보정 후": clear_bias(g, fc, clear)})

    print("\n=== W (원) ===")
    for s in RUN_SETS:
        t = pd.DataFrame({f: {"E4": W[("base", s, f)], "DG": W[("cand", s, f)],
                              "ΔW": W[("cand", s, f)] - W[("base", s, f)]} for f in judged})
        print(f"[{s}]\n" + t.apply(lambda c: c.map(lambda v: f"{v:,.0f}")).to_string())

    st = v2_stats(W, D, folds=judged)
    raw_tier = tier_v2(st)
    final = CAP_TIER if raw_tier == "채택" else raw_tier
    ref_only = len(judged) == 1
    bad = [f for f, v in st["guard_lo"].items() if v > 0]
    print(f"\n=== 판정 v2 ({'·'.join(judged)}, {len(judged)} fold로 계산, 후보 − E4) ===")
    print(f"A (두 세트 평균 ΔW의 {len(judged)} fold 평균) = {st['A']:+.3f} 백만원")
    print(f"R = {st['R'] * 100:+.3f}%  (fold별 r: " + ", ".join(f"{f} {v * 100:+.3f}%" for f, v in st["r"].items()) + ")")
    print("R_S1 = {:+.3f}%, R_S2 = {:+.3f}%".format(st["R_set"]["S1"] * 100, st["R_set"]["S2"] * 100))
    print(f"R 80번째 백분위 = {st['R_q80'] * 100:+.3f}%, R 95번째 백분위 = {st['R_q95'] * 100:+.3f}%")
    print("fold 가드 하한 (두 세트 평균 ΔW 합의 부트스트랩 5번째 백분위, 백만원): "
          + ", ".join(f"{f} {v:+.3f}" for f, v in st["guard_lo"].items()) + f" → 위반 {','.join(bad) if bad else '없음'}")
    print(f"판정 v2 (규칙): {raw_tier} → 최종 (CAP 적용): {final}{' (참고로만 기록)' if ref_only else ''}. 운영 모델 E4 유지.")
    print("\n(참고, 판정에 안 씀) 맑은 날 11~15시 묶음 편향 중앙값 (설비용량 대비 %)\n"
          + pd.DataFrame(bias).set_index(["fold", "세트"]).round(2).to_string())

    if a.no_log:
        return
    names = [f"cv3dg:{TAG}:{s}:{f}" for s in RUN_SETS for f in judged]
    if log.experiment.isin(names).any():
        print("\nexperiment_log에 cv3dg 행이 이미 있음 → 추가 안 함")
    else:
        log_experiment([(f"cv3dg:{TAG}:{s}:{f}",
                         f"3구간 {f} | E4 시드세트 {s} {SETS[s]} 중앙값 앙상블 × (1 + s(t − t̄)), "
                         f"s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror",
                         res[(s, f)]["S"], res[(s, f)]["W"], res[(s, f)]["R"], res[(s, f)]["AE"])
                        for s in RUN_SETS for f in judged])
        print(f"\nexperiment_log에 cv3dg 행 {len(names)}개 추가")
    if (log.experiment == MEMO).any():
        print(f"experiment_log에 '{MEMO}' 행이 이미 있음 → 추가 안 함")
    else:
        dws = {s: "/".join(f"{(W[('cand', s, f)] - W[('base', s, f)]) / M:+.2f}" for f in judged) for s in RUN_SETS}
        sv = ", ".join(f"{f} {par[f][0] * 100:+.2f}%/년" for f, *_ in FOLDS)
        text = (f"DG(예측 × (1 + s(t − t̄)), s = 학습 구간 발전소별 PR 기울기 설비용량 가중 중앙값, 기준 b, src/cv3_dg.py): "
                f"s {sv}. 판정 fold {'·'.join(judged)} (대상 30곳 미만 fold 제외). 판정 v2 → {raw_tier}, 최종 {final}"
                f"{' (참고로만 기록)' if ref_only else ''}. A {st['A']:+.2f}M, R {st['R'] * 100:+.3f}%, "
                f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, "
                f"R_S1 {st['R_set']['S1'] * 100:+.3f}%, R_S2 {st['R_set']['S2'] * 100:+.3f}%, "
                f"가드 위반 {','.join(bad) if bad else '없음'}. ΔW({'/'.join(judged)}) S1 {dws['S1']}, S2 {dws['S2']}. "
                f"판정 규칙은 CLAUDE.md [DG]에 실행 전 고정. 채택 불가(CAP), 운영 모델 E4 유지.")
        log_experiment([(MEMO, text, "NA", "NA", "NA", "NA")])
        print(f"experiment_log에 '{MEMO}' 행 추가")


if __name__ == "__main__":
    main()
