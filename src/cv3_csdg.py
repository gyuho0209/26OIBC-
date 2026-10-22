"""cs+DG 조합 확인 (학습 없음): 청천 기준 목표(cs) S1·S2 저장 예측에 [DG] 후처리를 곱해 cs 단독과 비교. mirror.

    python src/cv3_cstarget.py        # 선행: cs S1·S2 시드별 예측 (cv3_seedpred_E4cstgt_<세트>_<fold>.parquet). 없으면 중단
    python src/cv3_csdg.py            # 계산 → 판정 → experiment_log 기록 (이미 있는 행은 추가 안 함)
    python src/cv3_csdg.py --no-log   # 표 출력만

판정 규칙 (2026-10-23 계산 전 고정, experiment_log "memo:cs+DG 조합 판정 규칙"):
  후보 cs+DG = cs 세트 앙상블 묶음 합 × (1 + s(t − t̄)), 0 미만은 0.
       s·t̄ = cv3_dg.slope_s·t_bar 그대로 (fold별 학습 구간 실적·A 실측 운량, 기준 b) → 모델과 무관한 고정값.
  대상 발전소 30곳 미만 fold는 제외 (fold1). 기준 = cs 단독 (같은 저장 예측, 보정 없음).
  판정 v2 (rejudge_tiers.v2_stats(folds = 남은 fold)·tier_v2). CAP → 최고 판정 리더보드 후보, 운영 모델 E4 유지.
  메모: 이 조합은 cs 결과를 본 뒤 계획했다 (구성 요소 [DG]·cs는 각각 실행 전 고정된 규칙으로 판정됨).
참고 (판정에 안 씀): cs+DG vs E4+DG (E4+DG W = 로그 cv3dg:DG와 1원 이내), s·t̄가 cv3dg 행과 같은지,
  보정 배율이 cs·E4에서 같은지(같은 묶음·시각이면 같은 값), 실현 보정률(보정 후 묶음 합계 ÷ 보정 전 − 1), DG의 ΔW (cs 위 vs E4 위).
로그: cv3csdg:<세트>:<fold> (판정 fold), memo:cs+DG 조합 판정.
"""
from __future__ import annotations
import argparse, os, re, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle
from validate import OUTD, log_experiment
from cv3 import FOLDS
from cv3_seedsets import SETS, FOLD_NAMES, pred_path
from cv3_bc import bundles, day_w
from cv3_dg import slope_s, t_bar, years, EPOCH, YEAR, MIN_SITES
from rejudge_tiers import v2_stats, tier_v2, check_log
from diag_pr_trend import clear_hours

M = 1e6
RUN_SETS = ["S1", "S2"]
CS_TAG = "E4cstgt"
CAP_TIER = "리더보드 후보"
RULE_MEMO = "memo:cs+DG 조합 판정 규칙"
MEMO = "memo:cs+DG 조합 판정"
COLS = ["group", "ts", "actual", "forecast"]


def dg_stats(W: dict, D: dict, judged: list[str], label: str) -> dict:
    st = v2_stats(W, D, folds=judged)
    bad = [f for f, v in st["guard_lo"].items() if v > 0]
    ok_set = all(v < 0 for v in st["R_set"].values())
    print(f"\n=== {label} ({'·'.join(judged)}, {len(judged)} fold로 계산) ===")
    print(f"A (두 세트 평균 ΔW의 {len(judged)} fold 평균) = {st['A']:+.3f} 백만원")
    print(f"R = {st['R'] * 100:+.3f}%  (fold별 r: " + ", ".join(f"{f} {v * 100:+.3f}%" for f, v in st["r"].items()) + ")")
    print("R_S1 = {:+.3f}%, R_S2 = {:+.3f}%".format(st["R_set"]["S1"] * 100, st["R_set"]["S2"] * 100))
    print(f"R 80번째 백분위 = {st['R_q80'] * 100:+.3f}%, R 95번째 백분위 = {st['R_q95'] * 100:+.3f}%")
    print("fold 가드 하한 (두 세트 평균 ΔW의 부트스트랩 5번째 백분위, 백만원): "
          + ", ".join(f"{f} {v:+.3f}" for f, v in st["guard_lo"].items()) + f" → 위반 {','.join(bad) if bad else '없음'}")
    print("조건별 충족:")
    print(f"  [J1 채택] A ≤ −2M: {st['A'] <= -2} | R 95번째 < 0: {st['R_q95'] < 0} | R_S1·R_S2 < 0: {ok_set} "
          f"| 가드 위반 없음: {not bad}")
    print(f"  [J2 리더보드 후보] R 80번째 < 0: {st['R_q80'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    print(f"  [J3/J4] |A| < 2M: {abs(st['A']) < 2}")
    return {**st, "bad": bad}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-log", action="store_true", help="표 출력만 (experiment_log 기록 안 함)")
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    miss = [pred_path(t, s, f) for t in (CS_TAG, "E4") for s in RUN_SETS for f in FOLD_NAMES
            if not os.path.exists(pred_path(t, s, f))]
    if miss:
        sys.exit(f"[중단] 저장된 예측 없음 (학습하지 않음): {miss}")
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    if not (log.experiment == RULE_MEMO).any():
        sys.exit(f"[중단] 실험 로그에 '{RULE_MEMO}'가 없음 → 계산 전에 고정할 것")
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude"])
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen.merge(sites[["site_id", "capacity_kw", "lat", "lon"]], on="site_id", how="left")
    x = clear_hours(sites)

    # ---- s·t̄ (fold별 학습 구간, cv3_dg와 같은 계산) + cv3dg 행과 같은지
    par, judged = {}, []
    for name, start, end in FOLDS:
        s, n = slope_s(x, start, cap)
        tb = t_bar(gen, start)
        par[name] = (s, tb, n)
        ok = n >= MIN_SITES
        if ok:
            judged.append(name)
        print(f"{name}: s = {s * 100:+.3f} %/년 (대상 {n}곳{'' if ok else f' < {MIN_SITES} → 판정 제외'}), "
              f"t̄ = {tb:.3f}년 ({(EPOCH + tb * YEAR).strftime('%Y-%m-%d')})")
    if judged != ["fold2", "fold3"]:
        sys.exit(f"[중단] 판정 fold가 규칙 메모(fold2·fold3)와 다름: {judged}")
    for f in judged:
        for st in RUN_SETS:
            txt = log.loc[log.experiment == f"cv3dg:DG:{st}:{f}", "change"].iloc[-1]
            m = re.search(r"s ([+-]\d+\.\d+)%/년, t̄ (\d+\.\d+)년", txt)
            same = m and f"{par[f][0] * 100:+.3f}" == m.group(1) and f"{par[f][1]:.3f}" == m.group(2)
            print(f"  {f} {st}: cv3dg 행 s {m.group(1)}%/년, t̄ {m.group(2)}년 → 같음: {bool(same)}")
            if not same:
                sys.exit("[중단] s·t̄가 cv3dg 행과 다름 (학습 구간만으로 계산하므로 같아야 함)")

    # ---- W: cs 단독(기준), cs+DG(후보), E4 단독, E4+DG(참고)
    W = {k: {} for k in ("cs", "csdg", "e4", "e4dg")}
    D = {k: {} for k in W}
    res, rate = {}, []
    for f in judged:
        s_, tb, _ = par[f]
        for st in RUN_SETS:
            gc, ge = bundles(st, f, mirror, cap, tag=CS_TAG), bundles(st, f, mirror, cap)
            assert gc[["group", "ts"]].equals(ge[["group", "ts"]]) and np.array_equal(gc.actual, ge.actual), "묶음 행 다름"
            fac = 1.0 + s_ * (years(gc.ts) - tb)
            assert np.array_equal(fac, 1.0 + s_ * (years(ge.ts) - tb)), "보정 배율 다름"
            for k, g, fc in (("cs", gc, gc.forecast.to_numpy()), ("csdg", gc, np.clip(gc.forecast.to_numpy() * fac, 0, None)),
                             ("e4", ge, ge.forecast.to_numpy()), ("e4dg", ge, np.clip(ge.forecast.to_numpy() * fac, 0, None))):
                r = settle(g[["group", "ts", "actual"]].assign(forecast=fc), smp_df)
                W[k][(st, f)], D[k][(st, f)] = r["W"], day_w(g, fc, smp)
                assert abs(D[k][(st, f)].sum() - r["W"]) < 1.0, "일 단위 합계 ≠ fold W"
                if k == "csdg":
                    res[(st, f)] = r
            rate.append({"fold": f, "세트": st, "배율 평균": fac.mean(), "배율 최소": fac.min(), "배율 최대": fac.max(),
                         "실현 보정률 cs %": (np.clip(gc.forecast * fac, 0, None).sum() / gc.forecast.sum() - 1) * 100,
                         "실현 보정률 E4 %": (np.clip(ge.forecast * fac, 0, None).sum() / ge.forecast.sum() - 1) * 100})
    check_log({(st, f): W["cs"][(st, f)] for st in RUN_SETS for f in judged},
              {(st, f): f"cv3cstgt:{st}:{f}" for st in RUN_SETS for f in judged}, log, "기준 cs")
    check_log({(st, f): W["e4"][(st, f)] for st in RUN_SETS for f in judged},
              {(st, f): f"cv3seed:E4:{st}:{f}" for st in RUN_SETS for f in judged}, log, "E4")
    check_log({(st, f): W["e4dg"][(st, f)] for st in RUN_SETS for f in judged},
              {(st, f): f"cv3dg:DG:{st}:{f}" for st in RUN_SETS for f in judged}, log, "E4+DG")
    print("\n저장 예측의 fold W = 로그 (cs = cv3cstgt, E4 = cv3seed:E4, E4+DG = cv3dg:DG, 1원 이내) 확인")

    rows = []
    for st in RUN_SETS:
        for f in judged:
            k = (st, f)
            rows.append({"세트": st, "fold": f, "cs": W["cs"][k] / M, "cs+DG": W["csdg"][k] / M,
                         "ΔW(cs+DG − cs)": (W["csdg"][k] - W["cs"][k]) / M, "E4": W["e4"][k] / M,
                         "E4+DG": W["e4dg"][k] / M, "ΔW(E4+DG − E4)": (W["e4dg"][k] - W["e4"][k]) / M,
                         "cs+DG − E4+DG": (W["csdg"][k] - W["e4dg"][k]) / M})
    print("\n=== W (백만원) ===\n" + pd.DataFrame(rows).set_index(["세트", "fold"]).round(3).to_string())

    # ---- 판정 v2: cs+DG − cs
    pair = lambda kc, kb: ({("cand", st, f): W[kc][(st, f)] for st in RUN_SETS for f in judged}
                           | {("base", st, f): W[kb][(st, f)] for st in RUN_SETS for f in judged},
                           {("cand", st, f): D[kc][(st, f)] for st in RUN_SETS for f in judged}
                           | {("base", st, f): D[kb][(st, f)] for st in RUN_SETS for f in judged})
    st = dg_stats(*pair("csdg", "cs"), judged, "판정 v2: cs+DG − cs 단독")
    raw_tier = tier_v2(st)
    final = CAP_TIER if raw_tier == "채택" else raw_tier
    print(f"\n판정 v2 (규칙): {raw_tier} → 최종 (CAP 적용): {final}. 운영 모델 E4 유지.")

    # ---- 참고 (판정에 안 씀)
    ref = dg_stats(*pair("csdg", "e4dg"), judged, "(참고, 판정에 안 씀) 같은 계산으로 cs+DG − E4+DG")
    print(f"  (참고) tier_v2 계산값: {tier_v2(ref)} — 판정에 쓰지 않음")
    print("\n(참고) 보정 배율·실현 보정률 (배율은 묶음·시각마다 cs·E4가 같음을 확인)\n"
          + pd.DataFrame(rate).set_index(["fold", "세트"]).round(4).to_string())

    if a.no_log:
        return
    names = [f"cv3csdg:{s}:{f}" for s in RUN_SETS for f in judged]
    if log.experiment.isin(names).any():
        print("\nexperiment_log에 cv3csdg 행이 이미 있음 → 추가 안 함")
    else:
        log_experiment([(f"cv3csdg:{s}:{f}",
                         f"3구간 {f} | 청천 기준 목표(cs) 시드세트 {s} {SETS[s]} 중앙값 앙상블 × (1 + s(t − t̄)), "
                         f"s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror",
                         res[(s, f)]["S"], res[(s, f)]["W"], res[(s, f)]["R"], res[(s, f)]["AE"])
                        for s in RUN_SETS for f in judged])
        print(f"\nexperiment_log에 cv3csdg 행 {len(names)}개 추가")
    if (log.experiment == MEMO).any():
        print(f"experiment_log에 '{MEMO}' 행이 이미 있음 → 추가 안 함")
    else:
        dws = {s: "/".join(f"{(W['csdg'][(s, f)] - W['cs'][(s, f)]) / M:+.2f}" for f in judged) for s in RUN_SETS}
        ref_d = {s: "/".join(f"{(W['csdg'][(s, f)] - W['e4dg'][(s, f)]) / M:+.2f}" for f in judged) for s in RUN_SETS}
        text = (f"cs+DG(청천 기준 목표 저장 예측 × (1 + s(t − t̄)), s·t̄ = cv3dg와 같음, src/cv3_csdg.py) − cs 단독: "
                f"판정 fold {'·'.join(judged)}. 판정 v2 → {raw_tier}, 최종 {final}. A {st['A']:+.2f}M, "
                f"R {st['R'] * 100:+.3f}%, R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, "
                f"R_S1 {st['R_set']['S1'] * 100:+.3f}%, R_S2 {st['R_set']['S2'] * 100:+.3f}%, "
                f"가드 위반 {','.join(st['bad']) if st['bad'] else '없음'}. ΔW({'/'.join(judged)}) S1 {dws['S1']}, S2 {dws['S2']}. "
                f"참고(판정에 안 씀) cs+DG − E4+DG: S1 {ref_d['S1']}, S2 {ref_d['S2']}, A {ref['A']:+.2f}M. "
                f"판정 규칙은 실행 전 고정({RULE_MEMO}, cs 결과를 본 뒤 계획한 조합). 채택 불가(CAP), 운영 모델 E4 유지.")
        log_experiment([(MEMO, text, "NA", "NA", "NA", "NA")])
        print(f"experiment_log에 '{MEMO}' 행 추가")


if __name__ == "__main__":
    main()
