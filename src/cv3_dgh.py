"""DG 시간대별 기울기 후처리 [DGH] (학습 없음): 청천 기준 목표(cs) S1·S2 저장 예측에 시간대별 기울기 보정을 곱해
cs+DG와 비교. mirror. 판정 규칙: CLAUDE.md [DGH] (2026-10-24 실행 전 고정, 커밋 c2f245d).

    python src/cv3_cstarget.py        # 선행: cs S1·S2 시드별 예측 (cv3_seedpred_E4cstgt_<세트>_<fold>.parquet). 없으면 중단
    python src/cv3_dgh.py             # 계산 → 판정 → experiment_log 기록 (이미 있는 행은 추가 안 함)
    python src/cv3_dgh.py --no-log    # 표 출력만

후보 cs+DGH = cs 세트 앙상블 묶음 합 × (1 + s_b × (t − t̄)), 0 미만은 0. 배율은 시각에만 의존 → 묶음 합계에 곱함.
  b   = 대상 시각 ts 시의 시간대: 아침 7~10, 한낮 11~15, 오후 16~19. 그 밖의 시각은 [DG]의 단일 s.
  s_b = cv3_dg.slope_s에 그 fold 학습 구간 맑은 시각 중 시간대 b(diag_pr_trend.clear_hours의 hour = ts 시)만 넣은 값
        ([DG]와 같은 방법·기준 b, 분기 최소 맑은 시각 20개 그대로). 발전소별 기울기의 설비용량 가중 중앙값 (1/년).
        s_b가 −3%/년~0%/년 밖(make_dg_submission의 S_MIN ≤ s ≤ S_MAX와 같은 닫힌 구간)이거나 대상 30곳 미만이면 단일 s.
        생성 시각: 학습 구간(ts < fold 시작) 실적·A 실측 운량 → fold 시작 전에 확정된 고정값. 대상 fold 실측은 쓰지 않음.
  t̄   = cv3_dg.t_bar ([DG]와 같음).
  기준 = cs+DG (cv3_csdg와 같은 계산: cs 묶음 합 × (1 + s(t − t̄)), W = 로그 cv3csdg:<세트>:<fold>와 1원 이내 확인).
  ΔW = (cs+DGH) − (cs+DG), 시드 세트 S1·S2, fold2·3. 판정 v2 (rejudge_tiers.v2_stats(folds=[fold2, fold3])·tier_v2).
  CAP → 최고 판정 리더보드 후보, 운영 모델 E4 유지.
참고 (판정에 안 씀): 시간대별 ΔW 분해, 시간대별 기울기 원값(대상 발전소 수), cs+DGH − cs 단독.
로그: cv3dgh:<세트>:<fold>, memo:DGH 판정.
"""
from __future__ import annotations
import argparse, os, re, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle, k_of, PENALTY_RATE
from validate import OUTD, log_experiment
from cv3 import FOLDS
from cv3_seedsets import SETS, FOLD_NAMES, pred_path
from cv3_bc import bundles, day_w
from cv3_dg import slope_s, t_bar, years, EPOCH, YEAR, MIN_SITES
from cv3_csdg import dg_stats, CS_TAG
from rejudge_tiers import tier_v2, check_log
from diag_pr_trend import clear_hours

M = 1e6
RUN_SETS = ["S1", "S2"]
JUDGE = ["fold2", "fold3"]
BANDS = {"아침": [7, 8, 9, 10], "한낮": [11, 12, 13, 14, 15], "오후": [16, 17, 18, 19]}
OTHER = "그 밖"
S_MIN, S_MAX = -0.03, 0.0                       # make_dg_submission [DG-final]과 같은 범위 (닫힌 구간)
CAP_TIER = "리더보드 후보"
RULE = "\\- [DGH] DG 시간대별 기울기 후처리 판정 (2026-10-24 실행 전 고정)"
MEMO = "memo:DGH 판정"


def band_of(hour: np.ndarray) -> np.ndarray:
    out = np.full(len(hour), OTHER, dtype=object)
    for b, hrs in BANDS.items():
        out[np.isin(hour, hrs)] = b
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-log", action="store_true", help="표 출력만 (experiment_log 기록 안 함)")
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    miss = [pred_path(CS_TAG, s, f) for s in RUN_SETS for f in FOLD_NAMES if not os.path.exists(pred_path(CS_TAG, s, f))]
    if miss:
        sys.exit(f"[중단] 저장된 cs 예측 없음 (학습하지 않음): {miss}")
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        if RULE not in fh.read():
            sys.exit("[중단] CLAUDE.md에 [DGH] 판정 규칙이 없음 → 계산 전에 고정할 것")
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude"])
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen.merge(sites[["site_id", "capacity_kw", "lat", "lon"]], on="site_id", how="left")
    x = clear_hours(sites)

    # ---- 단일 s·t̄ ([DG], cv3csdg 행과 같은지) + 시간대별 s_b
    par, judged, srow = {}, [], []
    for name, start, end in FOLDS:
        s, n = slope_s(x, start, cap)
        tb = t_bar(gen, start)
        par[name] = {"s": s, "tb": tb, "n": n, "use": {}}
        if n >= MIN_SITES:
            judged.append(name)
        print(f"{name}: 단일 s = {s * 100:+.3f} %/년 (대상 {n}곳{'' if n >= MIN_SITES else f' < {MIN_SITES}'}), "
              f"t̄ = {tb:.3f}년 ({(EPOCH + tb * YEAR).strftime('%Y-%m-%d')})")
    if judged != JUDGE:
        sys.exit(f"[중단] 단일 s 대상 fold가 규칙([DGH] fold2·3)과 다름: {judged}")
    for f in JUDGE:
        for st in RUN_SETS:
            txt = log.loc[log.experiment == f"cv3csdg:{st}:{f}", "change"].iloc[-1]
            m = re.search(r"s ([+-]\d+\.\d+)%/년, t̄ (\d+\.\d+)년", txt)
            same = m and f"{par[f]['s'] * 100:+.3f}" == m.group(1) and f"{par[f]['tb']:.3f}" == m.group(2)
            if not same:
                sys.exit(f"[중단] {f} {st}: 단일 s·t̄가 cv3csdg 행과 다름 ({txt})")
        print(f"  {f}: 단일 s·t̄ = cv3csdg 행 (S1·S2) 같음")
        start = dict((n_, s_) for n_, s_, _ in FOLDS)[f]
        for b, hrs in BANDS.items():
            sb, nb = slope_s(x[x.hour.isin(hrs)], start, cap)
            ok_n, ok_r = nb >= MIN_SITES, bool(S_MIN <= sb <= S_MAX)
            use = sb if (ok_n and ok_r) else par[f]["s"]
            par[f]["use"][b] = use
            srow.append({"fold": f, "시간대": b, "ts 시": f"{hrs[0]}~{hrs[-1]}", "s_b %/년": sb * 100, "대상 곳": nb,
                         "30곳 이상": ok_n, "−3~0% 안": ok_r, "사용 %/년": use * 100,
                         "사용": "s_b" if (ok_n and ok_r) else "단일 s"})
    print("\n=== 시간대별 기울기 (학습 구간 고정값) ===\n" + pd.DataFrame(srow).set_index(["fold", "시간대"]).round(3).to_string())

    # ---- W: cs 단독, cs+DG(기준), cs+DGH(후보)
    W = {k: {} for k in ("cs", "dg", "dgh")}
    D = {k: {} for k in W}
    res, dec, rate = {}, [], []
    for f in JUDGE:
        s_, tb = par[f]["s"], par[f]["tb"]
        for st in RUN_SETS:
            g = bundles(st, f, mirror, cap, tag=CS_TAG)
            yr = years(g.ts) - tb
            bnd = band_of(g.hour.to_numpy())
            slope = np.array([par[f]["use"].get(b, s_) for b in bnd], dtype=float)
            fc0 = g.forecast.to_numpy()
            fcs = {"cs": fc0, "dg": np.clip(fc0 * (1.0 + s_ * yr), 0, None),
                   "dgh": np.clip(fc0 * (1.0 + slope * yr), 0, None)}
            pen = {}
            for k, fc in fcs.items():
                r = settle(g[["group", "ts", "actual"]].assign(forecast=fc), smp_df)
                W[k][(st, f)], D[k][(st, f)] = r["W"], day_w(g, fc, smp)
                assert abs(D[k][(st, f)].sum() - r["W"]) < 1.0, "일 단위 합계 ≠ fold W"
                pen[k] = PENALTY_RATE * g.ts.map(smp).to_numpy() * k_of(g.ts) * np.abs(fc - g.actual.to_numpy())
                assert abs(pen[k].sum() - r["W"]) < 1.0, "행 단위 합계 ≠ fold W"
                if k == "dgh":
                    res[(st, f)] = r
            for b in list(BANDS) + [OTHER]:
                m = bnd == b
                dec.append({"fold": f, "세트": st, "시간대": b, "행": int(m.sum()),
                            "ΔW(DGH − DG)": (pen["dgh"][m] - pen["dg"][m]).sum() / M,
                            "ΔW(DG − cs)": (pen["dg"][m] - pen["cs"][m]).sum() / M})
            rate.append({"fold": f, "세트": st,
                         "실현 보정률 DG %": (fcs["dg"].sum() / fc0.sum() - 1) * 100,
                         "실현 보정률 DGH %": (fcs["dgh"].sum() / fc0.sum() - 1) * 100})
    check_log({(st, f): W["cs"][(st, f)] for st in RUN_SETS for f in JUDGE},
              {(st, f): f"cv3cstgt:{st}:{f}" for st in RUN_SETS for f in JUDGE}, log, "cs 단독")
    check_log({(st, f): W["dg"][(st, f)] for st in RUN_SETS for f in JUDGE},
              {(st, f): f"cv3csdg:{st}:{f}" for st in RUN_SETS for f in JUDGE}, log, "기준 cs+DG")
    print("\n저장 예측의 fold W = 로그 (cs = cv3cstgt, 기준 cs+DG = cv3csdg, 1원 이내) 확인")

    rows = [{"세트": st, "fold": f, "cs": W["cs"][(st, f)] / M, "cs+DG": W["dg"][(st, f)] / M,
             "cs+DGH": W["dgh"][(st, f)] / M, "ΔW(DGH − DG)": (W["dgh"][(st, f)] - W["dg"][(st, f)]) / M,
             "ΔW(DGH − cs)": (W["dgh"][(st, f)] - W["cs"][(st, f)]) / M} for st in RUN_SETS for f in JUDGE]
    print("\n=== W (백만원) ===\n" + pd.DataFrame(rows).set_index(["세트", "fold"]).round(3).to_string())
    dd = pd.DataFrame(dec)
    print("\n(참고, 판정에 안 씀) 시간대별 ΔW 분해 (백만원, 두 세트 평균)\n"
          + dd.groupby(["fold", "시간대"], sort=False)[["행", "ΔW(DGH − DG)", "ΔW(DG − cs)"]].mean().round(3).to_string())
    print("\n(참고) 실현 보정률 (보정 후 묶음 합계 ÷ 보정 전 − 1)\n" + pd.DataFrame(rate).set_index(["fold", "세트"]).round(4).to_string())

    # ---- 판정 v2: cs+DGH − cs+DG
    pair = lambda kc, kb: ({("cand", st, f): W[kc][(st, f)] for st in RUN_SETS for f in JUDGE}
                           | {("base", st, f): W[kb][(st, f)] for st in RUN_SETS for f in JUDGE},
                           {("cand", st, f): D[kc][(st, f)] for st in RUN_SETS for f in JUDGE}
                           | {("base", st, f): D[kb][(st, f)] for st in RUN_SETS for f in JUDGE})
    st = dg_stats(*pair("dgh", "dg"), JUDGE, "판정 v2: cs+DGH − cs+DG")
    raw_tier = tier_v2(st)
    final = CAP_TIER if raw_tier == "채택" else raw_tier
    print(f"\n판정 v2 (규칙): {raw_tier} → 최종 (CAP 적용): {final}. 운영 모델 E4 유지.")
    ref = dg_stats(*pair("dgh", "cs"), JUDGE, "(참고, 판정에 안 씀) 같은 계산으로 cs+DGH − cs 단독")
    print(f"  (참고) tier_v2 계산값: {tier_v2(ref)} — 판정에 쓰지 않음")

    if a.no_log:
        return
    use_txt = {f: "/".join(f"{b} {par[f]['use'][b] * 100:+.3f}" for b in BANDS) for f in JUDGE}
    names = [f"cv3dgh:{s}:{f}" for s in RUN_SETS for f in JUDGE]
    if log.experiment.isin(names).any():
        print("\nexperiment_log에 cv3dgh 행이 이미 있음 → 추가 안 함")
    else:
        log_experiment([(f"cv3dgh:{s}:{f}",
                         f"3구간 {f} | 청천 기준 목표(cs) 시드세트 {s} {SETS[s]} 중앙값 앙상블 × (1 + s_b(t − t̄)), "
                         f"s_b(사용값) {use_txt[f]}%/년, 그 밖 시각 단일 s {par[f]['s'] * 100:+.3f}%/년, "
                         f"t̄ {par[f]['tb']:.3f}년 | 구성 mirror",
                         res[(s, f)]["S"], res[(s, f)]["W"], res[(s, f)]["R"], res[(s, f)]["AE"])
                        for s in RUN_SETS for f in JUDGE])
        print(f"\nexperiment_log에 cv3dgh 행 {len(names)}개 추가")
    if (log.experiment == MEMO).any():
        print(f"experiment_log에 '{MEMO}' 행이 이미 있음 → 추가 안 함")
    else:
        dws = {s: "/".join(f"{(W['dgh'][(s, f)] - W['dg'][(s, f)]) / M:+.2f}" for f in JUDGE) for s in RUN_SETS}
        sb_txt = "; ".join(f"{r['fold']} {r['시간대']} {r['s_b %/년']:+.2f}%/년 {r['대상 곳']}곳 → {r['사용']}" for r in srow)
        bd_txt = ", ".join(f"{b} {v:+.2f}" for b, v in
                           (dd.groupby(["시간대"], sort=False)["ΔW(DGH − DG)"].sum() / len(RUN_SETS) / len(JUDGE)).items())
        text = (f"DGH(cs 저장 예측 × (1 + s_b(t − t̄)), 시간대 아침 7~10/한낮 11~15/오후 16~19, 그 밖 단일 s, src/cv3_dgh.py) "
                f"− cs+DG: 판정 fold {'·'.join(JUDGE)}. 시간대 기울기 {sb_txt}. 판정 v2 → {raw_tier}, 최종 {final}. "
                f"A {st['A']:+.2f}M, R {st['R'] * 100:+.3f}%, R 80번째 {st['R_q80'] * 100:+.3f}%, "
                f"R 95번째 {st['R_q95'] * 100:+.3f}%, R_S1 {st['R_set']['S1'] * 100:+.3f}%, "
                f"R_S2 {st['R_set']['S2'] * 100:+.3f}%, 가드 위반 {','.join(st['bad']) if st['bad'] else '없음'}. "
                f"ΔW({'/'.join(JUDGE)}) S1 {dws['S1']}, S2 {dws['S2']}. 시간대별 ΔW(두 세트·두 fold 평균, 백만원) {bd_txt}. "
                f"참고(판정에 안 씀) cs+DGH − cs 단독 A {ref['A']:+.2f}M. "
                f"판정 규칙은 CLAUDE.md [DGH]에 실행 전 고정(커밋 c2f245d). 채택 불가(CAP), 운영 모델 E4 유지.")
        log_experiment([(MEMO, text, "NA", "NA", "NA", "NA")])
        print(f"experiment_log에 '{MEMO}' 행 추가")


if __name__ == "__main__":
    main()
