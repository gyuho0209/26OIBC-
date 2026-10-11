"""진단 (학습 없음, 읽기 전용): 맑은 날 한낮 과대예측의 원인 — E4 S1·S2 저장 예측 재사용.

    python src/cv3_seedsets.py         # 선행: E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet). 없으면 학습하지 않고 중단
    python src/diag_overpred.py

맑은 날 = cv3_bc.fc_cloud_nat 지표(대상일 11~15시 A 예보 운량, round 17 = D-1 17:00 발행, 결측 시 round 10 = D-1 10:00 발행;
  관측소별 값을 sites.csv 설비용량으로 가중한 전국 평균)가 fold별 임계값 이하인 날.
  임계값 = 그 fold 대상일을 순위로 3등분한 하위 1/3의 최댓값 (cv3_bc.threshold, 예보만, 실측 기상 미사용).
  cv3_bc는 적용 fold에 직전 fold 임계값을 썼음. 여기서는 fold1도 보려고 각 fold 자기 임계값을 씀.
편향(%) = (예측 − 실적) ÷ 가동 설비용량 × 100, +면 과대예측. 가동 설비용량 = 그 시각 예측 행이 있는 발전소 설비용량 합.
값은 세트(S1·S2)별로 계산해 평균. 실적은 진단에만 사용 (피처·학습 미사용).
1. 묶음 중앙값 편향: 맑은 날 11~15시 묶음×시각 행(G1·G2 함께)의 편향 중앙값 — fold별, 월별(대상일),
   요일별(ts 기준 월~금 / 토·일, 공휴일 달력 미사용)
2. 시간대 모양: 맑은 날 9~17시 시각별 (실적 ÷ 예측) 중앙값 — 묶음×시각 행, (참고) 발전소×시각 행. 예측 > 0 행만.
3. 동시 꺾임: 맑은 날 발전소별 11~15시 실적 합 ÷ 예측 합 < 0.7 = 꺾임 (예측 합 > 0 발전소만).
   꺾임 발전소 비율 ≥ 30%인 날 = 동시 꺾임 날. fold·월·요일별 일수, 맑은 날 11~15시 과대예측 W 중 비중
   (과대예측 W = 묶음×시각 행 중 예측 > 실적인 행의 0.1 × SMP × k × (예측 − 실적)).
   권역: 동시 꺾임 날 꺾인 발전소-일의 위경도 구간 비중 vs 맑은 날 전체 발전소-일 비중.
   구간 = 위도 35.5·36.5, 경도 128 기준 6개. sites.csv 좌표는 최대 2 km 이동된 값(README)이고 구간 단위로만 봄.
4. 합산 효과: 맑은 날 11~15시 발전소×시각 행 편향의 설비용량 가중 중앙값·평균 vs 묶음×시각 행 편향의 중앙값·평균
5. 집중도: 발전소별 맑은 날 11~15시 과대예측 W (0.1 × SMP × k × max(예측 − 실적, 0)) 상위 10% 발전소의 비중
6. 같은 발전소 비교: 집단별 시각 합계 편향(집단 예측 합 − 실적 합, ÷ 집단 가동 설비용량)의 중앙값·평균, 맑은 날 11~15시.
   집단 = fold1 검증 구간에 행이 있는 발전소(fold1 가동) / 그 외(이후 추가). (참고) 첫 발전 기록이 fold1 시작 전인 발전소만.
판정 없음 (원인 파악용). 결과: outputs/diag_overpred.csv [항목, 구분, fold, 세트(S1·S2·평균), 지표, 값].
experiment_log 기록 없음.
"""
from __future__ import annotations
import math, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE
from validate import OUTD
from cv3 import FOLDS
from cv3_seedsets import SETS, FOLD_NAMES, ensemble, load_saved, pred_path
from cv3_bc import fc_cloud_nat, threshold

SET_NAMES = ("S1", "S2")
MID = list(range(11, 16))
SHAPE_H = list(range(9, 18))
DROP_RATIO, DROP_SHARE = 0.7, 0.30
TOP = 0.10
OUT = f"{OUTD}/diag_overpred.csv"
WK = ["평일(월~금)", "주말(토·일)"]
MONTHS = [6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5]
REGIONS = [f"{a}·{b}" for a in ("남(위도<35.5)", "중(35.5~36.5)", "북(≥36.5)") for b in ("서(경도<128)", "동(≥128)")]


def wmedian(x: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, 0.5 * cw[-1])])


def region(sites: pd.DataFrame) -> pd.Series:
    la = np.select([sites.lat < 35.5, sites.lat < 36.5], ["남(위도<35.5)", "중(35.5~36.5)"], "북(≥36.5)")
    lo = np.where(sites.lon < 128.0, "서(경도<128)", "동(≥128)")
    return pd.Series([f"{a}·{b}" for a, b in zip(la, lo)], index=sites.index)


def wk_of(dates) -> np.ndarray:
    return np.where(pd.to_datetime(pd.Series(list(dates))).dt.dayofweek.to_numpy() < 5, WK[0], WK[1])


def main() -> None:
    t0 = time.time()
    miss = [pred_path("E4", s, f) for s in SET_NAMES for f in FOLD_NAMES if not os.path.exists(pred_path("E4", s, f))]
    if miss:
        sys.exit(f"[중단] 저장된 E4 예측 없음 (학습하지 않음): {miss}")
    sites = pd.read_csv(f"{P.RAW}/sites.csv").set_index("site_id")
    cap, reg = sites.capacity_kw, region(sites)
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    cl = fc_cloud_nat(sites.reset_index())
    gp = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude_run"])
    first = gp.groupby("site_id").ts.min()
    strict = set(first[first <= FOLDS[0][1]].index)                        # fold1 시작 전에 첫 발전 기록
    bad = gp[gp.exclude_run].assign(d=lambda v: P.target_date(v.ts))[["site_id", "d"]].drop_duplicates()
    bad = set(zip(bad.site_id, bad.d))
    f1_sites = set(pd.read_parquet(pred_path("E4", "S1", "fold1"), columns=["site_id"]).site_id)

    R = []

    def rec(item, lvl, f, s, metric, v):
        R.append({"항목": item, "구분": str(lvl), "fold": f, "세트": s, "지표": metric, "값": float(v)})

    for s in SET_NAMES:
        for f in FOLD_NAMES:
            x = ensemble(load_saved("E4", s, f), SETS[s])
            assert x.energy.notna().all()
            x["d"] = P.target_date(x.ts).to_numpy()
            x["hour"] = x.ts.dt.hour
            x["cap"] = x.site_id.map(cap)
            x["group"] = x.site_id.map(mirror)
            days = pd.Index(sorted(x.d.unique()))
            thr = threshold(cl, days)
            clear = list(days[(cl.reindex(days) <= thr).to_numpy()])
            x["clear"] = x.d.isin(clear)
            x["c"] = PENALTY_RATE * x.ts.map(smp).to_numpy() * k_of(x.ts)
            g = x.groupby(["group", "ts"], as_index=False).agg(actual=("energy", "sum"), forecast=("kwh", "sum"),
                                                               cap=("cap", "sum"))
            g["d"] = P.target_date(g.ts).to_numpy()
            g["hour"] = g.ts.dt.hour
            g["clear"] = g.d.isin(clear)
            g["e"] = g.forecast - g.actual
            g["err"] = g.e / g.cap * 100
            g["c"] = PENALTY_RATE * g.ts.map(smp).to_numpy() * k_of(g.ts)
            gm = g[g.clear & g.hour.isin(MID)]
            xm = x[x.clear & x.hour.isin(MID)]
            rec("0 맑은 날", "임계값(예보 운량 %)", f, s, "값", thr)
            rec("0 맑은 날", "맑은 날 수", f, s, "값", len(clear))

            # ---- 1. 묶음 중앙값 편향
            rec("1 묶음 편향", "전체", f, s, "중앙값%", gm.err.median())
            rec("1 묶음 편향", "전체", f, s, "평균%", gm.err.mean())
            mon = np.array([d.month for d in gm.d])
            for m, v in gm.err.groupby(mon).median().items():
                rec("1 월별", m, f, s, "중앙값%", v)
            for m, n in pd.Series([d.month for d in clear]).value_counts().items():
                rec("1 월별", m, f, s, "맑은 날 수", n)
            wk = np.where(gm.ts.dt.dayofweek.to_numpy() < 5, WK[0], WK[1])
            for w, v in gm.err.groupby(wk).median().items():
                rec("1 요일별", w, f, s, "중앙값%", v)
            for w, n in pd.Series(wk_of(clear)).value_counts().items():
                rec("1 요일별", w, f, s, "맑은 날 수", n)

            # ---- 2. 시간대 모양
            gs = g[g.clear & g.hour.isin(SHAPE_H) & (g.forecast > 0)]
            for h, v in (gs.actual / gs.forecast).groupby(gs.hour).median().items():
                rec("2 모양 묶음", h, f, s, "실적/예측 중앙값", v)
            xs = x[x.clear & x.hour.isin(SHAPE_H) & (x.kwh > 0)]
            for h, v in (xs.energy / xs.kwh).groupby(xs.hour).median().items():
                rec("2 모양 발전소", h, f, s, "실적/예측 중앙값", v)

            # ---- 3. 동시 꺾임
            sd = xm.groupby(["d", "site_id"]).agg(A=("energy", "sum"), F=("kwh", "sum"))
            sd = sd[sd.F > 0].reset_index()
            sd["dn"] = sd.A / sd.F < DROP_RATIO
            share = sd.groupby("d").dn.mean()
            dd = list(share[share >= DROP_SHARE].index)
            rec("3 동시 꺾임", "일수", f, s, "값", len(dd))
            rec("3 동시 꺾임", "맑은 날 중 비중%", f, s, "값", len(dd) / len(clear) * 100)
            rec("3 동시 꺾임", "그날 꺾인 발전소 비율 평균%", f, s, "값", share[dd].mean() * 100 if dd else np.nan)
            go = gm[gm.e > 0]
            wo = go.c * go.e
            rec("3 동시 꺾임", "맑은 날 11~15시 과대예측 W 중 비중%", f, s, "값",
                wo[go.d.isin(dd)].sum() / wo.sum() * 100)
            ga = g[g.e > 0]
            wa = ga.c * ga.e
            rec("3 동시 꺾임", "fold 전체 과대예측 W 중 비중%", f, s, "값",
                wo[go.d.isin(dd)].sum() / wa.sum() * 100)
            for m in MONTHS:
                rec("3 월별 일수", m, f, s, "일수", sum(d.month == m for d in dd))
            wd = wk_of(dd) if dd else np.array([])
            for w in WK:
                rec("3 요일별 일수", w, f, s, "일수", int((wd == w).sum()))
            dsd = sd[sd.dn & sd.d.isin(dd)]
            if len(dsd):
                rd = dsd.site_id.map(reg).value_counts(normalize=True)
                rb = sd.site_id.map(reg).value_counts(normalize=True)
                for r in REGIONS:
                    rec("3 권역", r, f, s, "꺾인 발전소-일 비중%", rd.get(r, 0.0) * 100)
                    rec("3 권역", r, f, s, "맑은 날 전체 발전소-일 비중%", rb.get(r, 0.0) * 100)
                rec("3 동시 꺾임", "꺾인 발전소-일 위도 중앙값", f, s, "값", dsd.site_id.map(sites.lat).median())
                rec("3 동시 꺾임", "꺾인 발전소-일 경도 중앙값", f, s, "값", dsd.site_id.map(sites.lon).median())
                rec("3 동시 꺾임", "꺾인 발전소-일 중 장애 표시(exclude_run)%", f, s, "값",
                    np.mean([(a, b) in bad for a, b in zip(dsd.site_id, dsd.d)]) * 100)
                rec("3 동시 꺾임", "꺾인 발전소-일 중 fold1 이후 추가 발전소%", f, s, "값",
                    (~dsd.site_id.isin(f1_sites)).mean() * 100)
            rec("3 동시 꺾임", "맑은 날 전체 발전소-일 위도 중앙값", f, s, "값", sd.site_id.map(sites.lat).median())
            rec("3 동시 꺾임", "맑은 날 전체 발전소-일 경도 중앙값", f, s, "값", sd.site_id.map(sites.lon).median())

            # ---- 4. 합산 효과
            es = ((xm.kwh - xm.energy) / xm.cap * 100).to_numpy()
            rec("4 합산 효과", "발전소 설비용량 가중 중앙값", f, s, "편향%", wmedian(es, xm.cap.to_numpy()))
            rec("4 합산 효과", "발전소 설비용량 가중 평균", f, s, "편향%",
                (xm.kwh - xm.energy).sum() / xm.cap.sum() * 100)
            rec("4 합산 효과", "(참고) 발전소 단순 중앙값", f, s, "편향%", float(np.median(es)))
            rec("4 합산 효과", "묶음 중앙값", f, s, "편향%", gm.err.median())
            rec("4 합산 효과", "묶음 평균", f, s, "편향%", gm.err.mean())

            # ---- 5. 집중도
            ow = (xm.c * (xm.kwh - xm.energy).clip(lower=0)).groupby(xm.site_id).sum()
            n_top = math.ceil(TOP * len(ow))
            top = ow.nlargest(n_top)
            rec("5 집중도", "발전소 수", f, s, "값", len(ow))
            rec("5 집중도", "상위 10% 발전소 수", f, s, "값", n_top)
            rec("5 집중도", "상위 10% 과대예측 W 비중%", f, s, "값", top.sum() / ow.sum() * 100)
            rec("5 집중도", "상위 10% 설비용량 비중%", f, s, "값", cap[top.index].sum() / cap[ow.index].sum() * 100)
            rec("5 집중도", "상위 10% 중 fold1 이후 추가 발전소 수", f, s, "값", (~top.index.isin(f1_sites)).sum())
            rate = ow / cap[ow.index]
            top_r = rate.nlargest(n_top).index
            rec("5 집중도", "(참고) 설비용량당 상위 10% 과대예측 W 비중%", f, s, "값", ow[top_r].sum() / ow.sum() * 100)

            # ---- 6. 같은 발전소 비교
            cohorts = {"전체": np.ones(len(xm), bool), "fold1 가동": xm.site_id.isin(f1_sites).to_numpy(),
                       "이후 추가": (~xm.site_id.isin(f1_sites)).to_numpy(),
                       "(참고) fold1 시작 전 가동": xm.site_id.isin(strict).to_numpy()}
            tot_cap = xm.groupby("ts").cap.sum()
            for name, m in cohorts.items():
                if not m.any():
                    continue
                c = xm[m].groupby("ts").agg(e=("kwh", "sum"), a=("energy", "sum"), cap=("cap", "sum"))
                b = (c.e - c.a) / c.cap * 100
                rec("6 같은 발전소", name, f, s, "중앙값%", b.median())
                rec("6 같은 발전소", name, f, s, "평균%", b.mean())
                rec("6 같은 발전소", name, f, s, "발전소 수", xm[m].site_id.nunique())
                rec("6 같은 발전소", name, f, s, "설비용량 비중%", (c.cap / tot_cap.reindex(c.index)).mean() * 100)
            print(f"  {s} {f}: 맑은 날 {len(clear)}일, 동시 꺾임 {len(dd)}일 | {time.time() - t0:.0f}초", flush=True)

    D = pd.DataFrame(R)
    avg = D.groupby(["항목", "구분", "fold", "지표"], sort=False).값.mean().reset_index().assign(세트="평균")
    D = pd.concat([D, avg], ignore_index=True)[["항목", "구분", "fold", "세트", "지표", "값"]]
    D.to_csv(OUT, index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 160)

    def tab(item, metric, order=None, nd=2):
        x = D[(D.항목 == item) & (D.지표 == metric) & (D.세트 == "평균")]
        t = x.pivot_table(index="구분", columns="fold", values="값", sort=False)
        t = t.reindex(columns=FOLD_NAMES)
        if order is not None:
            t = t.reindex([str(o) for o in order])
        return t.round(nd).to_string()

    def tab_rows(item, nd=2):
        x = D[(D.항목 == item) & (D.세트 == "평균")]
        t = x.pivot_table(index=["구분", "지표"], columns="fold", values="값", sort=False).reindex(columns=FOLD_NAMES)
        return t.round(nd).to_string()

    print("\n=== 0. 맑은 날 (fold 자기 임계값, 예보만) ===\n" + tab_rows("0 맑은 날", 1))
    print("\n=== 1. 묶음 편향 (설비용량 대비 %, 맑은 날 11~15시, S1·S2 평균) ===\n" + tab_rows("1 묶음 편향"))
    print("\n[1] 월별 중앙값 편향 %\n" + tab("1 월별", "중앙값%", MONTHS))
    print("\n[1] 월별 맑은 날 수\n" + tab("1 월별", "맑은 날 수", MONTHS, 0))
    print("\n[1] 요일별 중앙값 편향 %\n" + tab("1 요일별", "중앙값%", WK))
    print("\n[1] 요일별 맑은 날 수\n" + tab("1 요일별", "맑은 날 수", WK, 0))
    print("\n=== 2. 시간대 모양: 맑은 날 시각별 실적/예측 중앙값 ===")
    print("[묶음]\n" + tab("2 모양 묶음", "실적/예측 중앙값", SHAPE_H, 3))
    print("\n[(참고) 발전소]\n" + tab("2 모양 발전소", "실적/예측 중앙값", SHAPE_H, 3))
    print("\n=== 3. 동시 꺾임 (꺾임 = 11~15시 실적/예측 < 0.7, 그런 발전소 ≥ 30%인 날) ===\n" + tab_rows("3 동시 꺾임"))
    print("\n[3] 월별 동시 꺾임 일수\n" + tab("3 월별 일수", "일수", MONTHS, 1))
    print("\n[3] 요일별 동시 꺾임 일수\n" + tab("3 요일별 일수", "일수", WK, 1))
    print("\n[3] 권역: 꺾인 발전소-일 비중 %\n" + tab("3 권역", "꺾인 발전소-일 비중%", REGIONS, 1))
    print("\n[3] 권역: 맑은 날 전체 발전소-일 비중 % (기준)\n" + tab("3 권역", "맑은 날 전체 발전소-일 비중%", REGIONS, 1))
    print("\n=== 4. 합산 효과 (편향 %, 맑은 날 11~15시) ===\n" + tab("4 합산 효과", "편향%"))
    print("\n=== 5. 집중도 (발전소별 맑은 날 11~15시 과대예측 W) ===\n" + tab_rows("5 집중도", 1))
    print("\n=== 6. 같은 발전소 비교 (집단 시각 합계 편향 %, 맑은 날 11~15시) ===\n" + tab_rows("6 같은 발전소"))
    print(f"\n저장: {OUT} ({len(D)}행) | {time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
