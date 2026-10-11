"""판정 단계 규칙(2026-10-07 추가)으로 기존 시드 세트 실험 재분류 (학습 없음, 저장된 예측만 읽음).

    python src/rejudge_tiers.py              # 계산 → 표 출력 → 저장
    python src/rejudge_tiers.py --no-save    # 표 출력만 (파일·로그 기록 안 함)

대상 (S1·S2 결과가 있는 실험): c) 주변 불확실성(cv3_seedsets), 블렌드 50:50(cv3_blend_seedsets),
  최근 가중치 반감기 365일(cv3_recency), A·B 전용 결합(cv3_ab_split).
fold W·날짜 부트스트랩은 원래 스크립트 report()와 같은 계산·같은 rng 순서(시드 42, 세트 순서 포함)로 다시 구함
  → 기존 판정 때와 같은 수치. fold W는 experiment_log.csv의 해당 행과 1원 이내로 같은지 확인, 다르면 중단.
기존 기록은 고치지 않음. 결과: outputs/rejudge_tiers.csv (이미 있으면 덮어쓰지 않음),
  experiment_log.csv 에 memo 행 1개 추가 (이미 있으면 추가 안 함).

판정 단계 (CLAUDE.md, 위에서부터 차례로):
  1) 채택: S1·S2 모두 시드 세트 규칙 충족 + 두 세트 평균 ΔW ≤ −2백만 원
     시드 세트 규칙 = 3개 fold 중 2개 이상 W 감소 + 3 fold 평균 ΔW < 0 + 부트스트랩 90% 상한 < 0
  2) 리더보드 후보: 1)이 아니고, S1·S2 각각 평균 ΔW < 0 이고 3개 fold 중 2개 이상 W 감소
  3) |두 세트 평균 ΔW| < 2백만 원 → 차이 없음(유지), 그 외 → 기각

판정 v2 (2026-10-08 승인, 이전 실험 결과를 본 뒤 정한 규칙. CLAUDE.md "판정 단계 v2"):
    python src/rejudge_tiers.py --v2             # 후보 5개(위 4개 + A 중심)를 v2로 재분류 → 표 출력 → 저장
    python src/rejudge_tiers.py --v2 --no-save   # 표 출력만
  r_f = (S1·S2 평균 ΔW_f) / (S1·S2 평균 E4 W_f), R = r_f의 3 fold 평균, R_s = 세트 s의 ΔW_f / E4 W_f 평균,
  A = S1·S2 평균 ΔW의 3 fold 평균 (백만원). 부트스트랩: fold별 날짜 복원추출, 두 세트 평균 일별 ΔW로 R, 1000회, 시드 42.
  fold 가드 위반 = 어느 fold든 두 세트 평균 ΔW 합의 부트스트랩 5번째 백분위 > 0.
  1) 채택: A ≤ −2백만 원 + R 95번째 백분위 < 0 + R_S1·R_S2 < 0 + 가드 위반 없음
  2) 리더보드 후보: 1)이 아니고 R 80번째 백분위 < 0 + R_S1·R_S2 < 0 + 가드 위반 없음
  3) |A| < 2백만 원 → 차이 없음(유지), 그 외 → 기각
  이미 결과를 본 후보 5개는 최고 판정을 리더보드 후보로 제한 (V2_SEEN_CAP).
  결과: outputs/rejudge_tiers_v2.csv (이미 있으면 덮어쓰지 않음), experiment_log.csv 에 memo 행 1개 (이미 있으면 추가 안 함).
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle
from validate import OUTD, aggregate, log_experiment
from cv3_seedsets import SETS, N_BOOT, BOOT_SEED, FOLD_NAMES, ensemble, load_saved, load_ens, daily_W

M = 1e6
NO_DIFF_M = 2.0                                      # 백만원
RUN_SETS = ["S1", "S2"]
TOL = 1.0                                            # 원. 로그 W와 같은지 판단
OUT = f"{OUTD}/rejudge_tiers.csv"
MEMO = "memo:판정 단계 재분류"


def seed_rule(dW: list[float], hi: float) -> bool:
    """한 시드 세트: 2개 이상 fold W 감소 + 평균 ΔW < 0 + 부트스트랩 90% 상한 < 0."""
    return sum(d < 0 for d in dW) >= 2 and float(np.mean(dW)) < 0 and hi < 0


def tier(sets: dict) -> str:
    """sets = {세트: {"dW": fold별 ΔW(백만원) 리스트, "hi": 평균 ΔW 부트스트랩 90% 상한}} (S1·S2). 판정 단계 규칙."""
    avg = float(np.mean([np.mean(v["dW"]) for v in sets.values()]))
    if all(seed_rule(v["dW"], v["hi"]) for v in sets.values()) and avg <= -NO_DIFF_M:
        return "채택"
    if all(np.mean(v["dW"]) < 0 and sum(d < 0 for d in v["dW"]) >= 2 for v in sets.values()):
        return "리더보드 후보"
    return "차이 없음(유지)" if abs(avg) < NO_DIFF_M else "기각"


def boot(order: list[str], D: dict) -> dict:
    """원래 report()와 같은 순서: rng 하나로 세트 → fold 차례로 날짜 복원추출. {세트: (5%, 95%)} 백만원."""
    rng = np.random.default_rng(BOOT_SEED)
    out = {}
    for s in order:
        reps = np.zeros(N_BOOT)
        for f in FOLD_NAMES:
            a, b = D[("cand", s, f)], D[("base", s, f)]
            assert a.index.equals(b.index)
            dd = (a - b).to_numpy() / M
            fr = dd[rng.integers(0, len(dd), size=(N_BOOT, len(dd)))].sum(axis=1)
            reps += fr / len(FOLD_NAMES)
        out[s] = tuple(np.percentile(reps, [5, 95]))
    return out


# ---------------------------------------------------------------- 실험별 (원래 report()와 같은 계산)
def exp_unc(smp, smp_df, mirror, cap):
    """c) 주변 불확실성. 원래 순서 S0 → S1 → S2 (S0는 rng 순서 맞추기용)."""
    W, D = {}, {}
    for s in SETS:
        for f in FOLD_NAMES:
            for kind, c in (("cand", "uncC"), ("base", "E4")):
                pv = load_ens(c, s, f)
                W[(kind, s, f)] = settle(aggregate(pv, mirror), smp_df)["W"]
                D[(kind, s, f)] = daily_W(pv, mirror, smp)
    logs = {("cand", s, f): f"cv3seed:uncC:{s}:{f}" for s in SETS for f in FOLD_NAMES}
    logs.update({("base", s, f): f"cv3seed:E4:{s}:{f}" for s in RUN_SETS for f in FOLD_NAMES})
    return W, D, list(SETS), logs


def exp_blend(smp, smp_df, mirror, cap):
    """블렌드 50:50 (0.5·E4 + 0.5·묶음 모델). 원래 순서 S0 → S1 → S2."""
    import cv3_blend_seedsets as BL
    W, D = {}, {}
    for s in SETS:
        for f in FOLD_NAMES:
            g = BL.blend_table(s, f, BL.load_group(s, f), mirror, cap)
            for kind, col in (("cand", "blend"), ("base", "e4")):
                W[(kind, s, f)] = BL.settle_col(g, col, smp_df)["W"]
                D[(kind, s, f)] = BL.daily_W(g, col, smp)
    logs = {("cand", s, f): f"cv3blend:블렌드:{s}:{f}" for s in SETS for f in FOLD_NAMES}
    logs.update({("base", s, f): f"cv3seed:E4:{s}:{f}" for s in RUN_SETS for f in FOLD_NAMES})
    return W, D, list(SETS), logs


def exp_recency(smp, smp_df, mirror, cap):
    """최근 데이터 가중치 (반감기 365일). 원래 순서 S1 → S2."""
    W, D = {}, {}
    for s in RUN_SETS:
        for f in FOLD_NAMES:
            for kind, c in (("cand", "E4rec365"), ("base", "E4")):
                pv = ensemble(load_saved(c, s, f), SETS[s])
                W[(kind, s, f)] = settle(aggregate(pv, mirror), smp_df)["W"]
                D[(kind, s, f)] = daily_W(pv, mirror, smp)
    logs = {("cand", s, f): f"cv3rec:{s}:{f}" for s in RUN_SETS for f in FOLD_NAMES}
    logs.update({("base", s, f): f"cv3seed:E4:{s}:{f}" for s in RUN_SETS for f in FOLD_NAMES})
    return W, D, RUN_SETS, logs


def exp_ab(smp, smp_df, mirror, cap):
    """A·B 전용 결합 (0.5·E4 + 0.25·A′ + 0.25·B′). 원래 순서 S1 → S2."""
    import cv3_ab_split as AB
    W, D = {}, {}
    for s in RUN_SETS:
        for f in FOLD_NAMES:
            pr = AB.fold_preds(s, f)
            for kind, k in (("cand", "결합"), ("base", "E4")):
                W[(kind, s, f)] = settle(aggregate(pr[k], mirror), smp_df)["W"]
                D[(kind, s, f)] = daily_W(pr[k], mirror, smp)
    logs = {("cand", s, f): f"cv3ab:결합:{s}:{f}" for s in RUN_SETS for f in FOLD_NAMES}
    logs.update({("base", s, f): f"cv3seed:E4:{s}:{f}" for s in RUN_SETS for f in FOLD_NAMES})
    return W, D, RUN_SETS, logs


def exp_acen(smp, smp_df, mirror, cap):
    """A 중심 (B 예보는 wb_cloud·wb_precip_prob 계열만, cv3_acenter). 원래 순서 S1 → S2. 판정 v2 재분류용."""
    W, D = {}, {}
    for s in RUN_SETS:
        for f in FOLD_NAMES:
            for kind, c in (("cand", "E4acen"), ("base", "E4")):
                pv = ensemble(load_saved(c, s, f), SETS[s])
                W[(kind, s, f)] = settle(aggregate(pv, mirror), smp_df)["W"]
                D[(kind, s, f)] = daily_W(pv, mirror, smp)
    logs = {("cand", s, f): f"cv3acen:{s}:{f}" for s in RUN_SETS for f in FOLD_NAMES}
    logs.update({("base", s, f): f"cv3seed:E4:{s}:{f}" for s in RUN_SETS for f in FOLD_NAMES})
    return W, D, RUN_SETS, logs


# (이름, 함수, 기존 판정 — experiment_log memo·스크립트 출력 기록 그대로)
EXPS = [("c) 주변 불확실성", exp_unc, "차이 없음 (S1 채택 후보, S2 차이 없음)"),
        ("블렌드 50:50", exp_blend, "차이 없음 (리더보드 비교용 후보로 보관 메모)"),
        ("최근 가중치(반감기 365일)", exp_recency, "차이 없음(유지)"),
        ("A·B 전용 결합", exp_ab, "차이 없음(유지)")]


def check_log(W: dict, logs: dict, log: pd.DataFrame, name: str) -> None:
    for key, exp in logs.items():
        rows = log.loc[log.experiment == exp, "val_W"]
        if rows.empty:
            sys.exit(f"[중단] {name}: 로그 행 없음 {exp}")
        d = W[key] - float(rows.iloc[-1])
        if abs(d) >= TOL:
            sys.exit(f"[중단] {name}: 다시 계산한 W가 로그와 다름 {exp} 차이 {d:+,.1f}원")


# ---------------------------------------------------------------- 판정 v2 (2026-10-08 승인)
V2_ADOPT_PCT, V2_CAND_PCT, V2_GUARD_PCT = 95, 80, 5    # R 백분위 (채택 / 리더보드 후보), fold 가드 하한
V2_SEEN_CAP = "리더보드 후보"                           # 이미 결과를 본 후보의 최고 판정
OUT_V2 = f"{OUTD}/rejudge_tiers_v2.csv"
MEMO_V2 = "memo:판정 v2 재분류"
EXPS_V2 = [(name, fn) for name, fn, _ in EXPS] + [("A 중심", exp_acen)]


def v2_stats(W: dict, D: dict, sets=RUN_SETS, folds=FOLD_NAMES) -> dict:
    """판정 v2 통계. W[(kind, s, f)] = fold W(원), D[(kind, s, f)] = 일 단위 W(원) Series, kind = "cand"/"base".
    folds: 판정에 쓰는 fold (기본 3개. 일부 fold만 쓰면 R·A·R_s는 그 fold들의 평균).
    반환 (R은 비율, A·가드 하한은 백만원): A, R, R_q95, R_q80, R_set{세트: R_s}, r{fold: r_f}, guard_lo{fold}, guard."""
    rng = np.random.default_rng(BOOT_SEED)
    reps = np.zeros(N_BOOT)
    r, guard_lo, dbar = {}, {}, {}
    for f in folds:
        base_w = float(np.mean([W[("base", s, f)] for s in sets]))
        dbar[f] = float(np.mean([W[("cand", s, f)] - W[("base", s, f)] for s in sets]))
        r[f] = dbar[f] / base_w
        dd = [D[("cand", s, f)] - D[("base", s, f)] for s in sets]
        assert all(D[("cand", s, f)].index.equals(D[("base", s, f)].index) for s in sets)
        assert all(x.index.equals(dd[0].index) for x in dd)
        x = np.mean([v.to_numpy() for v in dd], axis=0)                 # 두 세트 평균 일별 ΔW (원)
        fr = x[rng.integers(0, len(x), size=(N_BOOT, len(x)))].sum(axis=1)
        reps += fr / base_w / len(folds)
        guard_lo[f] = float(np.percentile(fr, V2_GUARD_PCT)) / M
    R_set = {s: float(np.mean([(W[("cand", s, f)] - W[("base", s, f)]) / W[("base", s, f)] for f in folds]))
             for s in sets}
    q95, q80 = np.percentile(reps, [V2_ADOPT_PCT, V2_CAND_PCT])
    return {"A": float(np.mean(list(dbar.values()))) / M, "R": float(np.mean(list(r.values()))),
            "R_q95": float(q95), "R_q80": float(q80), "R_set": R_set, "r": r, "guard_lo": guard_lo,
            "guard": any(v > 0 for v in guard_lo.values())}


def tier_v2(st: dict) -> str:
    """판정 v2 (CLAUDE.md "판정 단계 v2"). st = v2_stats() 결과. 위에서부터 차례로."""
    ok = all(v < 0 for v in st["R_set"].values()) and not st["guard"]
    if ok and st["A"] <= -NO_DIFF_M and st["R_q95"] < 0:
        return "채택"
    if ok and st["R_q80"] < 0:
        return "리더보드 후보"
    return "차이 없음(유지)" if abs(st["A"]) < NO_DIFF_M else "기각"


def main_v2(no_save: bool) -> None:
    """후보 5개를 v2로 재분류. 이미 결과를 본 후보라 최고 판정은 V2_SEEN_CAP. v1 판정(tier)도 같은 계산으로 다시 구해 나란히 표시."""
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    pct = 100.0
    rows = []
    for name, fn in EXPS_V2:
        W, D, order, logs = fn(smp, smp_df, mirror, cap)
        check_log(W, logs, log, name)
        bs = boot(order, D)
        v1 = tier({s: {"dW": [(W[("cand", s, f)] - W[("base", s, f)]) / M for f in FOLD_NAMES], "hi": bs[s][1]}
                   for s in RUN_SETS})
        st = v2_stats(W, D)
        raw = tier_v2(st)
        final = V2_SEEN_CAP if raw == "채택" else raw
        bad = [f for f, v in st["guard_lo"].items() if v > 0]
        rows.append({"실험": name, "v1 판정(재계산)": v1, "A(백만원)": st["A"], "R(%)": st["R"] * pct,
                     "R 80번째(%)": st["R_q80"] * pct, "R 95번째(%)": st["R_q95"] * pct,
                     **{f"R_{s}(%)": v * pct for s, v in st["R_set"].items()},
                     **{f"r {f}(%)": v * pct for f, v in st["r"].items()},
                     **{f"가드 하한 {f}(백만원)": v for f, v in st["guard_lo"].items()},
                     "가드 위반 fold": ",".join(bad) if bad else "없음",
                     "v2 판정(규칙)": raw, "v2 최종(상한 적용)": final,
                     "운영 모델": "E4 유지"})
        print(f"  {name}: 로그 W 일치 확인, v1 {v1} / v2 {raw} → 최종 {final}", flush=True)

    t = pd.DataFrame(rows)
    show = ["실험", "v1 판정(재계산)", "A(백만원)", "R(%)", "R 80번째(%)", "R 95번째(%)"] + \
           [f"R_{s}(%)" for s in RUN_SETS] + ["가드 위반 fold", "v2 판정(규칙)", "v2 최종(상한 적용)"]
    print("\n=== 판정 v2로 재분류 (후보 − E4, S1·S2. 최고 판정 '리더보드 후보') ===\n"
          + t[show].round(3).to_string(index=False))
    print("\n(fold별 변화율 r %, fold 가드 하한 = 두 세트 평균 ΔW 부트스트랩 5번째 백분위, 백만원)\n"
          + t.set_index("실험")[[f"r {f}(%)" for f in FOLD_NAMES] + [f"가드 하한 {f}(백만원)" for f in FOLD_NAMES]]
          .round(3).to_string())

    if no_save:
        return
    if os.path.exists(OUT_V2):
        print(f"\n{OUT_V2} 이미 있음 → 덮어쓰지 않음")
    else:
        t.to_csv(OUT_V2, index=False, encoding="utf-8-sig")
        print(f"\n저장: {OUT_V2}")
    if (log.experiment == MEMO_V2).any():
        print(f"experiment_log.csv에 '{MEMO_V2}' 행이 이미 있음 → 추가 안 함")
    else:
        text = "판정 v2(2026-10-08 승인, 이전 실험 결과를 본 뒤 정한 규칙: fold별 W 변화율 통합, 후보 = R 80번째 백분위 < 0)로 재분류, " + \
               "이미 결과를 본 후보라 최고 판정은 리더보드 후보: " + \
               "; ".join(f"{r['실험']} → {r['v2 최종(상한 적용)']} (v1 {r['v1 판정(재계산)']}, A {r['A(백만원)']:+.2f}, "
                         f"R {r['R(%)']:+.2f}%, 80번째 {r['R 80번째(%)']:+.2f}%, 가드 위반 {r['가드 위반 fold']})"
                         for r in rows) + \
               ". 기존 판정 기록은 그대로 둠. 표: outputs/rejudge_tiers_v2.csv"
        log_experiment([(MEMO_V2, text, "NA", "NA", "NA", "NA")])
        print(f"experiment_log.csv에 '{MEMO_V2}' 행 추가")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-save", action="store_true", help="표 출력만 (파일·로그 기록 안 함)")
    ap.add_argument("--v2", action="store_true", help="판정 v2로 후보 5개 재분류")
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    if a.v2:
        pd.set_option("display.max_columns", 40)
        main_v2(a.no_save)
        return
    pd.set_option("display.max_columns", 30)
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")

    rows = []
    for name, fn, old in EXPS:
        W, D, order, logs = fn(smp, smp_df, mirror, cap)
        check_log(W, logs, log, name)
        bs = boot(order, D)
        sets = {}
        r = {"실험": name, "기존 판정(기록)": old}
        for s in RUN_SETS:
            dW = [(W[("cand", s, f)] - W[("base", s, f)]) / M for f in FOLD_NAMES]
            sets[s] = {"dW": dW, "hi": bs[s][1]}
            r.update({f"{s} ΔW {f}": v for f, v in zip(FOLD_NAMES, dW)})
            r.update({f"{s} 감소 fold": sum(d < 0 for d in dW), f"{s} 평균 ΔW": float(np.mean(dW)),
                      f"{s} 90% 상한": bs[s][1], f"{s} 시드 세트 규칙": seed_rule(dW, bs[s][1])})
        r["두 세트 평균 ΔW"] = float(np.mean([np.mean(v["dW"]) for v in sets.values()]))
        r["새 판정"] = tier(sets)
        r["운영 모델"] = "교체" if r["새 판정"] == "채택" else "E4 유지"
        rows.append(r)
        print(f"  {name}: 로그 W 일치 확인, 새 판정 {r['새 판정']}", flush=True)

    t = pd.DataFrame(rows)
    show = ["실험", "기존 판정(기록)"] + [c for s in RUN_SETS for c in
                                       (f"{s} 감소 fold", f"{s} 평균 ΔW", f"{s} 90% 상한", f"{s} 시드 세트 규칙")] \
           + ["두 세트 평균 ΔW", "새 판정", "운영 모델"]
    print("\n=== 판정 단계 규칙으로 재분류 (ΔW 백만원, 후보 − E4, 같은 시드 세트) ===\n"
          + t[show].round(3).to_string(index=False))
    print("\n(fold별 ΔW)\n" + t.set_index("실험")[[f"{s} ΔW {f}" for s in RUN_SETS for f in FOLD_NAMES]]
          .round(3).to_string())

    if a.no_save:
        return
    if os.path.exists(OUT):
        print(f"\n{OUT} 이미 있음 → 덮어쓰지 않음")
    else:
        t.to_csv(OUT, index=False, encoding="utf-8-sig")
        print(f"\n저장: {OUT}")
    if (log.experiment == MEMO).any():
        print(f"experiment_log.csv에 '{MEMO}' 행이 이미 있음 → 추가 안 함")
    else:
        text = "판정 단계 규칙(2026-10-07 추가, 블렌드·A·B 결합 결과를 본 뒤 정한 규칙)으로 재분류: " + \
               "; ".join(f"{r['실험']} → {r['새 판정']} (두 세트 평균 ΔW {r['두 세트 평균 ΔW']:+.2f})" for r in rows) + \
               ". 기존 판정 기록은 그대로 둠. 표: outputs/rejudge_tiers.csv"
        log_experiment([(MEMO, text, "NA", "NA", "NA", "NA")])
        print(f"experiment_log.csv에 '{MEMO}' 행 추가")


if __name__ == "__main__":
    main()
