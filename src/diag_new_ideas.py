"""진단 (학습 없음, 읽기 전용): 새 개선 후보 2가지 — 장애 손실 감액, 발전소별 상대 배율. [DIAG] 분류 + DG 겹침.

    python src/cv3_seedsets.py        # 선행: E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet). 없으면 학습하지 않고 중단
    python src/diag_new_ideas.py

공통: E4 세트(S1·S2) 앙상블, mirror, train SMP. W = 0.1 × SMP × k × |묶음 예측 − 묶음 실적| (원). 값은 S1·S2 평균.
  cv3 검증 W는 실적 행이 있는 (발전소, 시각)만 채점하고 장애 표시 행도 포함한다 (diag_missing_rows.py: 운영 중 결측 0).
  장애 표시 = data/processed/generation.parquet 의 exclude_run (맑은 날 종일 0 ∪ 연속 종일 0, 발전소-일 단위).
  맑은 시각 = diag_pr_trend.clear_hours (A 실측 운량 ≤ 10, 태양고도 ≥ 30°). 실측 기상은 진단에만 사용 (R5).
1. 장애 손실 감액
  - 장애 표시 묶음·시각 = 그 시각 그 묶음에 장애 표시 행이 하나라도 있는 묶음×시각. 그 W와 비중.
  - 기대 발전량 E = 설비용량 × ghi_cs ÷ 1000 × PR_ref (ghi_cs > 0인 행).
    PR_ref = 같은 기간·같은 발전소·같은 분기의 맑은 시각 PR 중앙값 (장애 표시 행 제외, 맑은 시각 20개 이상인 분기).
    없으면 그 발전소 분기 중앙값들의 중앙값 → 같은 분기 전체 발전소 중앙값 → 그 기간 전체 중앙값 순으로 채움.
  - 장애 손실률 L = Σ max(E − 실적, 0) [장애 표시 행] ÷ Σ E [모든 행]. 설비용량은 E에 들어 있어 설비용량 가중.
  - 오라클 상한(분류용): 그 fold 검증 구간 L로 모든 예측 × (1 − L). 정직한 버전(참고): 그 fold 학습 구간(ts < 시작) L (fold2·3).
2. 발전소별 상대 배율 (규칙은 실행 전 고정)
  - r_i = (Σ 실적_i ÷ Σ 예측_i) ÷ (Σ 실적 ÷ Σ 예측). 합은 그 기간 맑은 시각 행(장애 표시 행 제외).
    [0.8, 1.2]로 자르고, 맑은 시각 200개 미만(또는 예측 합 0) 발전소는 1. 발전소 예측 × r_i (모든 시각) → 묶음 합.
  - 오라클 상한(분류용): 검증 구간으로 구한 r (3 fold).
  - 정직한 버전(참고): 직전 fold 검증 구간으로 구한 r (fold2 ← fold1, fold3 ← fold2, 같은 세트의 E4 예측). 직전 fold에 없던 발전소는 1.
  - 잡음 기준선: 각 발전소의 행별 오차 부호를 무작위로 뒤집은 가상 실적 a' = 예측 − σ(예측 − 실적), σ = ±1
    (발전소별 체계적 편향을 없앰)으로 같은 오라클 계산, 20회 (rng 시드 42). 개선 = 가상 실적 기준 W 감소.
3. [DIAG] 분류 (CLAUDE.md): 오라클 상한 3 fold 평균(S1·S2 평균) ≥ 2백만 원 후보 / 1~2백만 원 보류 / < 1백만 원 제외.
   DG 겹침(참고): fold2·3에서 cv3_dg와 같은 s·t̄로 보정한 예측을 기준으로 1·2 오라클 상한을 다시 계산해 E4 기준과 나란히.
결과: outputs/diag_new_ideas.csv [항목, 구분, fold, 세트, 지표, 값]. experiment_log 기록 없음.
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE
from validate import OUTD
from cv3 import FOLDS
from cv3_seedsets import SETS, FOLD_NAMES, ensemble, load_saved, pred_path
from rejudge_tiers import check_log
from diag_pr_trend import clear_hours, quarterly, MIN_H
from cv3_dg import slope_s, t_bar, years

SET_NAMES = ("S1", "S2")
MIN_CLEAR = 200
R_LO, R_HI = 0.8, 1.2
N_NULL, NULL_SEED = 20, 42
UB_HI, UB_LO = 2e6, 1e6
APPLY = {"fold2": "fold1", "fold3": "fold2"}
OUT = f"{OUTD}/diag_new_ideas.csv"
AVG = "3fold평균"
I1, I2 = "1 장애 손실 감액", "2 발전소별 상대 배율"


class Bundle:
    """발전소 행 → 묶음×시각 합계로 W를 빠르게 계산."""
    def __init__(self, xs: pd.DataFrame, smp: pd.Series):
        gid, uniq = pd.factorize(pd.MultiIndex.from_arrays([xs.group, xs.ts]))
        self.gid, self.n = gid, len(uniq)
        ts = pd.DatetimeIndex(uniq.get_level_values(1)).as_unit("us")
        self.c = PENALTY_RATE * smp.reindex(ts).to_numpy() * k_of(ts)
        self.A = np.bincount(gid, xs.energy.to_numpy(), minlength=self.n)

    def wvec(self, kwh: np.ndarray, act: np.ndarray | None = None) -> np.ndarray:
        F = np.bincount(self.gid, kwh, minlength=self.n)
        A = self.A if act is None else np.bincount(self.gid, act, minlength=self.n)
        return self.c * np.abs(F - A)

    def W(self, kwh, act=None) -> float:
        return float(self.wvec(kwh, act).sum())


def loss_rate(gd: pd.DataFrame, x: pd.DataFrame) -> tuple[float, float]:
    """장애 손실률 L과 PR_ref를 채움값으로 정한 E 비중. gd = 그 기간 발전 행(ghi > 0), x = 그 기간 맑은 시각 행."""
    q = quarterly(x[~x.exclude_run], MIN_H)
    ref = gd[["site_id", "qi"]].merge(q[["site_id", "qi", "pr"]], on=["site_id", "qi"], how="left").pr.to_numpy()
    filled = np.isnan(ref)
    for fb in (gd.site_id.map(q.groupby("site_id").pr.median()), gd.qi.map(q.groupby("qi").pr.median())):
        ref = np.where(np.isnan(ref), fb.to_numpy(dtype=float), ref)
    ref = np.where(np.isnan(ref), q.pr.median(), ref)
    E = gd.cap.to_numpy() * gd.ghi.to_numpy() / 1000.0 * ref
    lost = np.clip(E - gd.energy.to_numpy(), 0, None) * gd.exclude_run.to_numpy()
    return float(lost.sum() / E.sum()), float(E[filled].sum() / E.sum())


def ratios(site: np.ndarray, act: np.ndarray, kwh: np.ndarray, m: np.ndarray) -> pd.Series:
    """발전소 상대 배율 r (맑은 시각·장애 표시 제외 행 m으로 계산)."""
    d = pd.DataFrame({"s": site[m], "a": act[m], "f": kwh[m]}).groupby("s").agg(
        a=("a", "sum"), f=("f", "sum"), n=("a", "size"))
    tot = d.a.sum() / d.f.sum()
    r = (d.a / d.f.where(d.f > 0)) / tot
    r[(d.n < MIN_CLEAR) | ~(d.f > 0)] = 1.0
    return r.clip(R_LO, R_HI)


def apply_r(site: pd.Series, r: pd.Series) -> np.ndarray:
    return site.map(r).fillna(1.0).to_numpy()


def main() -> None:
    t0 = time.time()
    pd.set_option("display.width", 200)
    miss = [pred_path("E4", s, f) for s in SET_NAMES for f in FOLD_NAMES if not os.path.exists(pred_path("E4", s, f))]
    if miss:
        sys.exit(f"[중단] 저장된 E4 예측 없음 (학습하지 않음): {miss}")
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    x = clear_hours(sites)                                             # 맑은 시각 (전 기간)
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen.merge(sites[["site_id", "capacity_kw", "lat", "lon"]], on="site_id", how="left")
    gen["cap"] = gen.capacity_kw
    gen["ghi"] = P.ghi_clear_hourly(pd.DatetimeIndex(gen.ts), gen.lat.to_numpy(), gen.lon.to_numpy())
    gd_all = gen[gen.ghi > 0].copy()
    gd_all["qi"] = gd_all.ts.dt.year * 4 + gd_all.ts.dt.quarter - 1
    flags = gen[["site_id", "ts", "exclude_run"]]
    clr = x[["site_id", "ts"]].assign(clear=True)
    print(f"준비 {time.time() - t0:.0f}초", flush=True)

    # ---- 손실률 L (세트 무관), DG s·t̄
    L, info = {}, []
    for name, start, end in FOLDS:
        va_g, va_x = gd_all[(gd_all.ts >= start) & (gd_all.ts <= end)], x[(x.ts >= start) & (x.ts <= end)]
        tr_g, tr_x = gd_all[gd_all.ts < start], x[x.ts < start]
        L[(name, "val")], fb_v = loss_rate(va_g, va_x)
        L[(name, "tr")], fb_t = loss_rate(tr_g, tr_x)
        info.append({"fold": name, "검증 구간 L%": L[(name, "val")] * 100, "학습 구간 L%": L[(name, "tr")] * 100,
                     "검증 PR_ref 채움값 E 비중%": fb_v * 100, "학습 PR_ref 채움값 E 비중%": fb_t * 100})
    dg = {}
    for name, start, end in FOLDS:
        if name in APPLY:
            s_, _ = slope_s(x, start, cap)
            dg[name] = (s_, t_bar(gen, start))

    R = []

    def rec(item, lvl, f, s, metric, v):
        R.append({"항목": item, "구분": lvl, "fold": f, "세트": s, "지표": metric, "값": float(v)})

    rng = np.random.default_rng(NULL_SEED)
    prev_r = {}
    for s in SET_NAMES:
        for name, start, end in FOLDS:
            xs = ensemble(load_saved("E4", s, name), SETS[s])
            xs["group"] = xs.site_id.map(mirror)
            xs = xs.merge(flags, on=["site_id", "ts"], how="left").merge(clr, on=["site_id", "ts"], how="left")
            xs["exclude_run"] = xs.exclude_run.fillna(False).astype(bool)
            xs["clear"] = xs.clear.fillna(False).astype(bool)
            B = Bundle(xs, smp)
            kwh, act = xs.kwh.to_numpy(), xs.energy.to_numpy()
            site = xs.site_id.to_numpy()
            W0 = B.W(kwh)
            check_log({("base", s, name): W0}, {("base", s, name): f"cv3seed:E4:{s}:{name}"}, log, "기준 E4")
            rec("0 기준", "E4 W", name, s, "W", W0)

            # ---- 1. 장애 손실 감액
            fl = np.bincount(B.gid, xs.exclude_run.to_numpy().astype(float), minlength=B.n) > 0
            wv = B.wvec(kwh)
            rec(I1, "장애 표시 묶음·시각", name, s, "W", wv[fl].sum())
            rec(I1, "장애 표시 묶음·시각", name, s, "W 비중%", wv[fl].sum() / W0 * 100)
            rec(I1, "장애 표시 묶음·시각", name, s, "묶음·시각 수", fl.sum())
            rec(I1, "오라클(검증 구간 L)", name, s, "개선 상한", W0 - B.W(kwh * (1 - L[(name, "val")])))
            if name in APPLY:
                rec(I1, "정직(학습 구간 L)", name, s, "개선", W0 - B.W(kwh * (1 - L[(name, "tr")])))

            # ---- 2. 발전소별 상대 배율
            m = (xs.clear & ~xs.exclude_run).to_numpy()
            r = ratios(site, act, kwh, m)
            rec(I2, "오라클(검증 구간 r)", name, s, "개선 상한", W0 - B.W(kwh * apply_r(xs.site_id, r)))
            n_ok = int(((r != 1.0)).sum())
            rec(I2, "r 분포", name, s, "r≠1 발전소 수", n_ok)
            rec(I2, "r 분포", name, s, "자름(0.8·1.2) 발전소 수", int(((r == R_LO) | (r == R_HI)).sum()))
            rr = r[r != 1.0]
            if len(rr):
                rec(I2, "r 분포", name, s, "r 중앙값", rr.median())
                rec(I2, "r 분포", name, s, "r 25%", rr.quantile(0.25))
                rec(I2, "r 분포", name, s, "r 75%", rr.quantile(0.75))
            if name in APPLY:
                rp = prev_r[(s, APPLY[name])]
                rec(I2, "정직(직전 fold r)", name, s, "개선", W0 - B.W(kwh * apply_r(xs.site_id, rp)))
            prev_r[(s, name)] = r
            nl = []
            for _ in range(N_NULL):
                a2 = kwh - rng.choice([-1.0, 1.0], size=len(kwh)) * (kwh - act)
                r2 = ratios(site, a2, kwh, m)
                nl.append(B.W(kwh, a2) - B.W(kwh * apply_r(xs.site_id, r2), a2))
            rec(I2, f"(참고) 잡음 기준선 {N_NULL}회 평균", name, s, "개선 상한", np.mean(nl))
            rec(I2, f"(참고) 잡음 기준선 {N_NULL}회 최대", name, s, "개선 상한", np.max(nl))

            # ---- 3. DG 겹침 (fold2·3)
            if name in APPLY:
                s_dg, tb = dg[name]
                kd = np.clip(kwh * (1.0 + s_dg * (years(xs.ts) - tb)), 0, None)
                Wd = B.W(kd)
                rec("3 DG 겹침", "DG 보정 후 W", name, s, "W", Wd)
                rec("3 DG 겹침", f"{I1} 오라클 (DG 기준)", name, s, "개선 상한",
                    Wd - B.W(kd * (1 - L[(name, "val")])))
                rd = ratios(site, act, kd, m)
                rec("3 DG 겹침", f"{I2} 오라클 (DG 기준)", name, s, "개선 상한", Wd - B.W(kd * apply_r(xs.site_id, rd)))
                rec("3 DG 겹침", f"{I1} 오라클 (E4 기준)", name, s, "개선 상한",
                    W0 - B.W(kwh * (1 - L[(name, "val")])))
                rec("3 DG 겹침", f"{I2} 오라클 (E4 기준)", name, s, "개선 상한",
                    W0 - B.W(kwh * apply_r(xs.site_id, r)))
            print(f"  {s} {name}: W {W0:,.0f}원 (로그 일치) | {time.time() - t0:.0f}초", flush=True)

    D = pd.DataFrame(R)
    key = ["항목", "구분", "fold", "지표"]
    D = pd.concat([D, D.groupby(key, sort=False).값.mean().reset_index().assign(세트="평균")], ignore_index=True)
    folds_of = D.groupby(["항목", "구분", "세트", "지표"], sort=False).fold.nunique()
    fm = D.groupby(["항목", "구분", "세트", "지표"], sort=False).값.mean().reset_index()
    fm["fold"] = [AVG if folds_of[tuple(r)] == 3 else "fold2·3 평균"
                  for r in fm[["항목", "구분", "세트", "지표"]].itertuples(index=False)]
    D = pd.concat([D, fm], ignore_index=True)[["항목", "구분", "fold", "세트", "지표", "값"]]
    I = pd.DataFrame(info)
    D = pd.concat([D, I.melt(id_vars="fold", var_name="지표", value_name="값").assign(
        항목=I1, 구분="장애 손실률", 세트="공통")], ignore_index=True)
    D.to_csv(OUT, index=False, encoding="utf-8-sig")

    def tab(item, metrics, cols, nd=0):
        x_ = D[(D.항목 == item) & (D.세트 == "평균") & D.지표.isin(metrics)]
        t = x_.pivot_table(index=["구분", "지표"], columns="fold", values="값", sort=False)
        t = t[[c for c in cols if c in t.columns]]
        return t.apply(lambda c: c.map(lambda v: "" if pd.isna(v) else
                                       (f"{v:,.0f}" if nd == 0 else f"{v:,.{nd}f}"))).to_string()

    cols3 = FOLD_NAMES + [AVG, "fold2·3 평균"]
    print("\n=== 1. 장애 손실률 (세트 무관, %) ===\n" + I.set_index("fold").round(3).to_string())
    print("\n=== 1. 장애 손실 감액 (원, S1·S2 평균) ===\n"
          + tab(I1, ["W", "W 비중%", "묶음·시각 수", "개선 상한", "개선"], cols3))
    print("(W 비중% 행은 반올림 전 값의 정수 표시 → CSV 참고)")
    t1 = D[(D.항목 == I1) & (D.세트 == "평균") & (D.지표 == "W 비중%")].pivot_table(
        index="구분", columns="fold", values="값")
    print("장애 표시 묶음·시각 W 비중% (소수): " + t1.round(2).to_string())
    print("\n=== 2. 발전소별 상대 배율 (원, S1·S2 평균) ===\n" + tab(I2, ["개선 상한", "개선"], cols3))
    print("\n[2] r 분포 (S1·S2 평균)\n" + tab(I2, ["r≠1 발전소 수", "자름(0.8·1.2) 발전소 수", "r 중앙값", "r 25%", "r 75%"],
                                       FOLD_NAMES, 3))

    rows = []
    for item, lvl in ((I1, "오라클(검증 구간 L)"), (I2, "오라클(검증 구간 r)")):
        v = D[(D.항목 == item) & (D.구분 == lvl) & (D.지표 == "개선 상한") & (D.fold == AVG)].set_index("세트").값
        u = v["평균"]
        row = {"요인": item, "오라클 S1": v["S1"], "오라클 S2": v["S2"], "오라클 (S1·S2 평균)": u,
               "분류": "후보" if u >= UB_HI else ("보류" if u >= UB_LO else "제외")}
        if item == I2:
            nl = D[(D.항목 == I2) & (D.구분 == f"(참고) 잡음 기준선 {N_NULL}회 평균") & (D.세트 == "평균")
                   & (D.fold == AVG)].값.iloc[0]
            row.update({"(참고) 잡음 기준선": nl, "(참고) 오라클−기준선": u - nl})
        rows.append(row)
    t3 = pd.DataFrame(rows).set_index("요인")
    for c in [c for c in t3.columns if c != "분류"]:
        t3[c] = t3[c].map(lambda v: "" if pd.isna(v) else f"{v:,.0f}")
    print("\n=== 3. [DIAG] 분류 (오라클 상한 3 fold 평균, 원; ≥2백만 후보 / 1~2백만 보류 / <1백만 제외) ===\n"
          + t3.to_string())
    print("\n=== 3. DG 겹침 (참고, fold2·3, 원, S1·S2 평균) ===\n"
          + tab("3 DG 겹침", ["W", "개선 상한"], ["fold2", "fold3", "fold2·3 평균"]))
    print("DG s·t̄: " + ", ".join(f"{f} s {v[0] * 100:+.3f}%/년, t̄ {v[1]:.3f}년" for f, v in dg.items()))
    print(f"\n저장: {OUT} ({len(D)}행) | {time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
