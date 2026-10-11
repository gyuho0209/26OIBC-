"""진단 (학습 없음): E4 W 요인 분해 — 시간대·오차 방향·날짜 유형, 예보 몫 vs 모델 몫, 편향 보정 상한(오라클).

    python src/cv3_seedsets.py        # 선행: E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet). 없으면 학습하지 않고 중단
    python src/diag_w_factors.py

공통: E4 세트(S1·S2) 앙상블(시드 3개 중앙값), mirror 2묶음, train SMP. W = 0.1 × SMP × k × |묶음 예측 − 묶음 실적| (원).
세트별로 계산해 S1·S2 평균. "3fold 평균" = fold 값의 단순 평균 (비중도 fold별 비중의 평균).
A. 기본 분해: (1) 11~15시(k=3) / 그 외  (2) 묶음 시간별 오차 + 과대예측 / − 과소예측
   (3) 전국 같은 방향 오류일 / 그 외 — diag_distance_daytype·diag_sameday_split 와 같은 정의 (관측소별 그날 평균 오차
       부호가 80% 이상 한쪽 = 같은 방향, 그 외 = 지역별로 다름 + 분류 불가)
B. 예보 몫 vs 모델 몫
   예보: A 예보 운량 round 17 (D-1 17:00 발행, 결측 시 round 10 = D-1 10:00 발행)
   실측: A 실측 운량 observed_wa.wa_cloud (대상일 당일 관측 = 예측 시점 이후 정보 → 이 진단에만 사용, 피처·학습 미사용 R5)
   척도: 둘 다 운량 % (0~100), 학습 구간 11~15시 표준편차 41.6 / 41.2 → 변환 없음.
   관측소·대상일별 11~15시 평균의 |예보 − 실측|을 설비용량(그 관측소를 쓰는 발전소 합) 가중 평균 = 그날 예보 오차.
   fold 안 날짜를 3등분: 예보 적중 / 중간 / 예보 실패. (참고) 전국 가중 평균 운량끼리 뺀 |예보 − 실측| 기준도 함께.
   구간별 예보 운량 평균(C2와 같은 전국 가중 평균)도 같이 낸다 (구간 구성 확인용).
C. 편향 보정 상한 (검증 구간을 보고 만든 상한, 오라클)
   C1 묶음 × 월(대상일) × 시각 셀마다 검증 구간 묶음 오차(예측 − 실적) 중앙값을 예측에서 빼고(0 미만은 0) 다시 계산한 W와의 차이.
   C2 같은 계산을 "17시 A 예보 운량(11~15시, 설비용량 가중 전국 평균)이 fold 하위 1/3인 맑은 날"의 11~15시 행에만 적용
      (중앙값도 그 행으로만 계산, 나머지 행은 그대로).
   (참고, 판정에 안 씀) 잡음 기준선: 셀 안 오차 부호를 무작위로 뒤집어(편향 0) 같은 계산을 20회(rng 시드 42) →
      편향이 없어도 셀별 중앙값 맞춤만으로 생기는 W 감소 크기.
D. [DIAG] 판정 (CLAUDE.md, 2026-10-11 실행 전 고정): 개선 상한(3fold 평균, S1·S2 평균) ≥ 2백만 원 실험 후보,
   1~2백만 원 보류, < 1백만 원 제외. 개선 상한이 있는 요인은 C1·C2. A·B는 W 구성 비중이라 판정 대상 아님.
결과: outputs/diag_w_factors.csv [구역, 항목, 구간, 세트(S1·S2·평균), fold(…·3fold평균), 지표, 값]. experiment_log 기록 없음.
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE
from validate import OUTD, aggregate
from cv3_seedsets import FOLD_NAMES, pred_path
from diag_distance_daytype import SAME_DAY_SHARE
from diag_sameday_split import load_clean, bad_rows

SET_NAMES = ("S1", "S2")
HOURS = list(range(11, 16))
TER = ["예보 적중", "중간", "예보 실패"]
UB_HI, UB_LO = 2e6, 1e6
OUT = f"{OUTD}/diag_w_factors.csv"
AVG = "3fold평균"
N_NULL, NULL_SEED = 20, 42


def cloud_daily(sites: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """대상일별 11~15시 A 운량 지표 (설비용량 가중).
    fc_abs : 관측소별 |예보 평균 − 실측 평균|의 가중 평균 (B 기준)
    nat_abs: |가중 평균 예보 − 가중 평균 실측| (B 참고)
    fc_nat : 가중 평균 예보 운량 (C2 맑은 날 기준, 예보만 사용)"""
    w = sites.groupby("wa_station").capacity_kw.sum()
    fc = pd.read_parquet(f"{P.RAW}/train/forecast_wa.parquet", columns=["wa_station", "round", "ts", "wa_cloud"])
    fc = fc[fc.ts.dt.hour.isin(HOURS) & fc.wa_station.isin(w.index) & fc["round"].isin(P.ROUNDS)]
    fc = fc.pivot_table(index=["wa_station", "ts"], columns="round", values="wa_cloud")
    f = fc[17].fillna(fc[10]).dropna().rename("fc")
    ob = pd.read_parquet(f"{P.RAW}/train/observed_wa.parquet", columns=["wa_station", "ts", "wa_cloud"])
    ob = ob[ob.ts.dt.hour.isin(HOURS) & ob.wa_station.isin(w.index)]
    o = ob.groupby(["wa_station", "ts"]).wa_cloud.mean().rename("ob")          # 실측 중복 키는 평균

    def sd_mean(s: pd.Series) -> pd.Series:                                    # (관측소, ts) → (관측소, 대상일) 평균
        d = s.reset_index()
        d["d"] = P.target_date(d.ts)
        return d.groupby(["wa_station", "d"])[s.name].mean()

    fs, os_ = sd_mean(f), sd_mean(o)
    x = pd.concat([fs, os_], axis=1, join="inner").dropna()
    x["w"] = x.index.get_level_values("wa_station").map(w).to_numpy()
    g = x.assign(a=(x.fc - x.ob).abs() * x.w, f=x.fc * x.w, o=x.ob * x.w).groupby(level="d")[["a", "f", "o", "w"]].sum()
    fw = fs.to_frame().assign(w=fs.index.get_level_values("wa_station").map(w).to_numpy())
    fn = fw.assign(f=fw.fc * fw.w).groupby(level="d")[["f", "w"]].sum()
    out = pd.DataFrame({"fc_abs": g.a / g.w, "nat_abs": (g.f - g.o).abs() / g.w}).join(
        (fn.f / fn.w).rename("fc_nat"), how="outer")
    pair = f.to_frame().join(o, how="inner")
    info = {"r17 결측→r10 행": int((fc[17].isna() & fc[10].notna()).sum()),
            "예보 행": len(f), "실측 행": len(o), "짝 행": len(pair),
            "예보 평균": f.mean(), "예보 SD": f.std(), "실측 평균": o.mean(), "실측 SD": o.std(),
            "짝 상관": pair.fc.corr(pair.ob), "짝 평균차(예보−실측)": (pair.fc - pair.ob).mean()}
    return out, info


def same_dir_days(pv: pd.DataFrame, sta: pd.Series, cap: pd.Series) -> pd.Series:
    """전국 같은 방향 오류일 (diag_sameday_split 과 같은 정의). 반환: 대상일 → bool (분류된 날만)."""
    x = pv.assign(d=P.target_date(pv.ts), st=pv.site_id.map(sta), cap=pv.site_id.map(cap), ek=pv.kwh - pv.energy)
    sd = x.groupby(["d", "st"]).agg(ek=("ek", "sum"), cap=("cap", "sum"))
    m = sd.ek / sd.cap
    sg = np.sign(m[m != 0])
    pos = (sg > 0).groupby(level="d").mean()
    neg = (sg < 0).groupby(level="d").mean()
    return np.maximum(pos, neg) >= SAME_DAY_SHARE


def oracle_gain(g: pd.DataFrame, mask: np.ndarray) -> tuple[float, float, float]:
    """mask 행에서 (묶음, 월, 시각) 셀별 오차 중앙값을 빼고(0 미만은 0) 다시 계산한 W 개선. (전체, 11~15시, 그 외)."""
    sub = g[mask]
    bias = sub.groupby(["group", "mon", "hour"]).e.transform("median")
    fc = g.forecast.to_numpy().copy()
    fc[mask] = np.clip(sub.forecast.to_numpy() - bias.to_numpy(), 0, None)
    gain = g.W.to_numpy() - g.c.to_numpy() * np.abs(fc - g.actual.to_numpy())
    pk = g.k.to_numpy() == 3
    return float(gain.sum()), float(gain[pk].sum()), float(gain[~pk].sum())


def null_gain(g: pd.DataFrame, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """(참고) 잡음 기준선: 셀 안 오차 부호를 무작위로 뒤집어 편향을 없앤 뒤 같은 중앙값 빼기를 했을 때의 W 개선, N_NULL회.
    편향이 0이어도 셀마다 중앙값을 맞추면 W가 줄어드는 몫(검증 구간 맞춤 낙관). 0 미만 자르기는 하지 않음. 판정에 안 씀."""
    sub = g[mask]
    e, c = sub.e.to_numpy(), sub.c.to_numpy()
    keys = sub.groupby(["group", "mon", "hour"]).ngroup().to_numpy()
    out = np.empty(N_NULL)
    for i in range(N_NULL):
        ef = e * rng.choice([-1.0, 1.0], size=len(e))
        med = pd.Series(ef).groupby(keys).transform("median").to_numpy()
        out[i] = (c * (np.abs(ef) - np.abs(ef - med))).sum()
    return out


def main() -> None:
    t0 = time.time()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    miss = [pred_path("E4", s, f) for s in SET_NAMES for f in FOLD_NAMES if not os.path.exists(pred_path("E4", s, f))]
    if miss:
        sys.exit(f"[중단] 저장된 E4 예측 없음 (학습하지 않음): {miss}")
    sites = pd.read_csv(f"{P.RAW}/sites.csv").set_index("site_id")
    cap, sta = sites.capacity_kw, sites.wa_station
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv").set_index("experiment").val_W
    bad = bad_rows()
    cl, info = cloud_daily(sites.reset_index())
    print("=== B 입력 확인: A 예보(r17, 결측 시 r10) vs A 실측 운량, 학습 구간 11~15시, 관측소 61곳 ===")
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()})

    R = []
    rng = np.random.default_rng(NULL_SEED)

    def rec(sec, item, lvl, s, f, metric, v):
        R.append({"구역": sec, "항목": item, "구간": lvl, "세트": s, "fold": f, "지표": metric, "값": float(v)})

    for s in SET_NAMES:
        for f in FOLD_NAMES:
            raw, pv = load_clean(s, f, bad)
            g = aggregate(raw, mirror)
            g["d"] = P.target_date(g.ts).to_numpy()
            g["mon"] = [d.month for d in g.d]
            g["hour"] = g.ts.dt.hour
            g["k"] = k_of(g.ts)
            g["e"] = g.forecast - g.actual
            g["c"] = PENALTY_RATE * g.ts.map(smp).to_numpy() * g.k
            g["W"] = g.c * g.e.abs()
            Wt = g.W.sum()
            ref = log[f"cv3seed:E4:{s}:{f}"]
            assert abs(Wt - ref) < 1.0, f"{s} {f} W {Wt} ≠ 로그 {ref}"
            days = pd.Index(sorted(g.d.unique()))
            nd = len(days)
            rec("전체", "W", "전체", s, f, "W", Wt)
            rec("전체", "W", "전체", s, f, "일수", nd)

            # ---- A. 기본 분해
            def part(item, lab):
                for lvl in pd.unique(lab):
                    w = g.W[lab == lvl].sum()
                    rec("A", item, lvl, s, f, "W", w)
                    rec("A", item, lvl, s, f, "W 비중%", w / Wt * 100)
            part("시간대", np.where(g.k == 3, "11~15시", "그 외"))
            part("오차 방향", np.where(g.e > 0, "과대예측", np.where(g.e < 0, "과소예측", "오차 0")))
            same = same_dir_days(pv, sta, cap).reindex(days, fill_value=False).astype(bool)
            dl = np.where(g.d.map(same).to_numpy(dtype=bool), "전국 같은 방향", "그 외")
            part("날짜 유형", dl)
            for lvl, n in (("전국 같은 방향", same.sum()), ("그 외", (~same).sum())):
                rec("A", "날짜 유형", lvl, s, f, "일수", n)
                rec("A", "날짜 유형", lvl, s, f, "일수 비중%", n / nd * 100)

            # ---- B. 예보 몫 vs 모델 몫
            Wd = g.groupby("d").W.sum().reindex(days)
            for item, col in (("예보 오차 3등분", "fc_abs"), ("(참고) 전국 평균 기준 3등분", "nat_abs")):
                idx = cl[col].reindex(days)
                assert idx.notna().all(), f"{f} 예보 오차 지표 없는 날 {idx.isna().sum()}"
                ter = pd.qcut(idx.rank(method="first"), 3, labels=TER)
                for lvl in TER:
                    m = (ter == lvl).to_numpy()
                    w = Wd[m].sum()
                    rec("B", item, lvl, s, f, "일수 비중%", m.sum() / nd * 100)
                    rec("B", item, lvl, s, f, "W 비중%", w / Wt * 100)
                    rec("B", item, lvl, s, f, "하루당 W", w / m.sum())
                    rec("B", item, lvl, s, f, "|예보−실측| 평균(%p)", idx[m].mean())
                    rec("B", item, lvl, s, f, "|예보−실측| 최대(%p)", idx[m].max())
                    rec("B", item, lvl, s, f, "예보 운량 평균(%)", cl.fc_nat.reindex(days)[m].mean())

            # ---- C. 편향 보정 상한 (오라클)
            all_rows = np.ones(len(g), dtype=bool)
            fcn = cl.fc_nat.reindex(days)
            assert fcn.notna().all(), f"{f} 예보 운량 없는 날 {fcn.isna().sum()}"
            clear = days[(pd.qcut(fcn.rank(method="first"), 3, labels=False) == 0).to_numpy()]
            m2 = g.d.isin(set(clear)).to_numpy() & (g.k.to_numpy() == 3)
            for item, mask in (("C1 월×시각 편향 보정", all_rows), ("C2 맑은 날 11~15시 편향 보정", m2)):
                tot, pk, rest = oracle_gain(g, mask)
                rec("C", item, "전체", s, f, "개선 상한", tot)
                rec("C", item, "11~15시 몫", s, f, "개선 상한", pk)
                rec("C", item, "그 외 몫", s, f, "개선 상한", rest)
                nl = null_gain(g, mask, rng)
                rec("C", item, f"(참고) 잡음 기준선 {N_NULL}회 평균", s, f, "개선 상한", nl.mean())
                rec("C", item, f"(참고) 잡음 기준선 {N_NULL}회 최대", s, f, "개선 상한", nl.max())
                rec("C", item, "대상 행 W", s, f, "W", g.W[mask].sum())
                rec("C", item, "대상 행 W", s, f, "W 비중%", g.W[mask].sum() / Wt * 100)
            rec("C", "C2 맑은 날 11~15시 편향 보정", "맑은 날 예보 운량 최대(%)", s, f, "값", fcn[clear].max())
            print(f"  {s} {f}: W={Wt:,.0f}원 (로그 일치) | {time.time() - t0:.0f}초", flush=True)

    D = pd.DataFrame(R)
    key = ["구역", "항목", "구간", "fold", "지표"]
    avg = D.groupby(key, sort=False).값.mean().reset_index().assign(세트="평균")
    D = pd.concat([D, avg], ignore_index=True)
    f3 = D.groupby(["구역", "항목", "구간", "세트", "지표"], sort=False).값.mean().reset_index().assign(fold=AVG)
    D = pd.concat([D, f3], ignore_index=True)[["구역", "항목", "구간", "세트", "fold", "지표", "값"]]
    D.to_csv(OUT, index=False, encoding="utf-8-sig")

    cols = FOLD_NAMES + [AVG]

    def tab(sec, metrics, item=None):
        x = D[(D.구역 == sec) & (D.세트 == "평균") & D.지표.isin(metrics)]
        if item is not None:
            x = x[x.항목 == item]
        t = x.pivot_table(index=["항목", "구간", "지표"], columns="fold", values="값", sort=False)[cols]
        return t

    def show(t):
        return t.apply(lambda r: r.map(lambda v: f"{v:,.0f}" if r.name[-1] in ("W", "하루당 W", "개선 상한", "일수")
                                       else f"{v:,.1f}"), axis=1).to_string()

    print("\n=== 전체 W (원, S1·S2 평균) ===\n" + show(tab("전체", ["W", "일수"])))
    print("\n=== A. 기본 분해 (원·%, S1·S2 평균) ===\n" + show(tab("A", ["W", "W 비중%", "일수", "일수 비중%"])))
    print("\n=== B. 예보 몫 vs 모델 몫 (S1·S2 평균; 날짜 3등분은 fold별) ===\n"
          + show(tab("B", ["일수 비중%", "W 비중%", "하루당 W", "|예보−실측| 평균(%p)", "|예보−실측| 최대(%p)",
                           "예보 운량 평균(%)"], "예보 오차 3등분")))
    print("\n(참고) 전국 가중 평균 운량 기준 3등분\n"
          + show(tab("B", ["W 비중%", "하루당 W"], "(참고) 전국 평균 기준 3등분")))
    print("\n=== C. 편향 보정 상한 — 검증 구간을 보고 만든 상한 (원, S1·S2 평균) ===\n"
          + show(tab("C", ["개선 상한", "W", "W 비중%", "값"])))
    ub = D[(D.구역 == "C") & (D.구간 == "전체") & (D.지표 == "개선 상한")]
    ub = ub[ub.fold.isin(FOLD_NAMES)].pivot_table(index=["항목", "세트"], columns="fold", values="값")
    print("\nS1·S2 간 개선 상한 차이 (원, fold별 최대): "
          + ", ".join(f"{i}: {ub.xs(i).diff().abs().max().max():,.0f}" for i in ub.index.get_level_values(0).unique()))

    # ---- D. [DIAG] 판정
    rows = []
    for item in ("C1 월×시각 편향 보정", "C2 맑은 날 11~15시 편향 보정"):
        v = D[(D.항목 == item) & (D.구간 == "전체") & (D.지표 == "개선 상한") & (D.fold == AVG)].set_index("세트").값
        u = v["평균"]
        nl = D[(D.항목 == item) & (D.구간 == f"(참고) 잡음 기준선 {N_NULL}회 평균") & (D.세트 == "평균")
               & (D.fold == AVG)].값.iloc[0]
        rows.append({"요인": item, "개선 상한 S1": v["S1"], "개선 상한 S2": v["S2"], "개선 상한 (S1·S2 평균)": u,
                     "판정": "실험 후보" if u >= UB_HI else ("보류" if u >= UB_LO else "제외"),
                     "(참고) 잡음 기준선": nl, "(참고) 상한−기준선": u - nl})
    for item in ("A 시간대·오차 방향·날짜 유형", "B 예보 오차 3등분"):
        rows.append({"요인": item, "판정": "판정 대상 아님 (W 구성 비중, 개선 상한 정의 없음)"})
    t = pd.DataFrame(rows).set_index("요인")
    for c in [c for c in t.columns if c != "판정"]:
        t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:,.0f}")
    print("\n=== D. [DIAG] 판정 (개선 상한 = 3fold 평균, 원; ≥2백만 실험 후보 / 1~2백만 보류 / <1백만 제외) ===\n"
          + t.to_string())
    print(f"\n저장: {OUT} ({len(D)}행) | {time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
