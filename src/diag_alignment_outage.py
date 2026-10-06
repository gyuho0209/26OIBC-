"""진단 (학습 없음): ① 발전량·예보 시각 정렬, ② 장애 제외 행이 W에서 차지하는 비중.

    python src/cv3_seedsets.py              # 선행(②): E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet)
    python src/diag_alignment_outage.py

① 시각 규약은 README:32 "KST, 1시간, 우측닫힘"이고 코드는 이를 전제로 한다 (features.solar 구간 중앙,
   pipeline.ghi_clear_hourly ts로 끝나는 1시간 평균, _m2 = ts·ts−1 평균). 이 진단은 그 전제를 데이터로 확인한다.
   맑은 날(diag_sameday_split.day_cloud < 30), 학습 구간 전처리 실적, 장애 제외, 5~20시가 모두 있는 발전소-일만.
   - 최대 시각 차 = 실적 최대 시각 − ghi_cs(청천일사) 최대 시각 (−3 이하·+3 이상은 묶음)
   - 중심 시각 차 = 발전량 가중 평균 시각 − ghi_cs 가중 평균 시각 (출력 제한으로 꼭대기가 평평해도 덜 흔들림)
② E4 S1·S2 세트 앙상블, mirror. 장애 제외 행 = generation.parquet 의 exclude | exclude_run.
   (i) 묶음 W 차이: 장애 제외 행을 예측·실적 양쪽에서 뺐을 때 W 감소량 (벌금이 묶음 단위 절댓값이라 근사)
   (ii) 발전소별 가중 절대오차(0.1·SMP·k·|오차|) 합계 중 장애 제외 행의 비중
파일은 쓰지 않는다.
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE
from cv3_seedsets import SETS, FOLD_NAMES, ensemble
from diag_sameday_split import day_cloud

M = 1e6


def alignment(sites: pd.DataFrame, cloud: pd.Series) -> None:
    g = pd.read_parquet(f"{P.PROC}/generation.parquet")
    g["ts"] = g.ts.dt.as_unit("us")
    g = g[~(g.exclude | g.exclude_run)]
    g["d"] = P.target_date(g.ts)
    g = g[g.d.map(cloud).to_numpy() < 30]
    g = g[g.ts.dt.hour.between(5, 20)]
    lat, lon = g.site_id.map(sites.lat).to_numpy(), g.site_id.map(sites.lon).to_numpy()
    g["ghi"] = P.ghi_clear_hourly(pd.DatetimeIndex(g.ts), lat, lon)
    g["h"] = g.ts.dt.hour + 0.0
    g = g[g.groupby(["site_id", "d"]).h.transform("size") == 16]         # 5~20시 16개 시각이 모두 있는 발전소-일
    key = ["site_id", "d"]
    grp = g.groupby(key)
    pk_e = g.loc[grp.energy.idxmax(), key + ["h"]].set_index(key).h
    pk_g = g.loc[grp.ghi.idxmax(), key + ["h"]].set_index(key).h
    ok = grp.energy.sum() > 0
    c_e = (g.energy * g.h).groupby([g.site_id, g.d]).sum() / grp.energy.sum()
    c_g = (g.ghi * g.h).groupby([g.site_id, g.d]).sum() / grp.ghi.sum()
    dpk, dc = (pk_e - pk_g)[ok], (c_e - c_g)[ok]
    print(f"=== ① 맑은 날 발전소-일 {int(ok.sum()):,}개 (발전소 {dpk.index.get_level_values(0).nunique()}곳, "
          f"장애 제외, 5~20시 모두 있는 날) ===")
    print("실적 최대 시각 − ghi_cs 최대 시각 (시간) 분포 %:")
    lab = lambda v: f"{int(v):+d}" if abs(v) < 3 else f"{'≤' if v < 0 else '≥'}{int(v):+d}"
    print((dpk.clip(-3, 3).value_counts(normalize=True).sort_index() * 100).round(1).rename(lab).to_string())
    print(f"중심 시각 차(실적 − ghi_cs, 시간): 평균 {dc.mean():+.3f}, 중앙값 {dc.median():+.3f}, "
          f"10~90% [{dc.quantile(.1):+.3f}, {dc.quantile(.9):+.3f}]")
    sm = dc.groupby(level=0).median()
    print(f"발전소별 중심 시각 차 중앙값의 분포: 최소 {sm.min():+.3f}, 25% {sm.quantile(.25):+.3f}, "
          f"중앙 {sm.median():+.3f}, 75% {sm.quantile(.75):+.3f}, 최대 {sm.max():+.3f}")
    yr = dc.groupby(pd.to_datetime(dc.index.get_level_values(1)).year).agg(["mean", "median", "size"])
    print("연도별 중심 시각 차:\n" + yr.round(3).to_string())


def outage_share() -> None:
    gp = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude", "exclude_run"])
    gp["ts"] = gp.ts.dt.as_unit("us")
    gp["bad"] = gp.exclude | gp.exclude_run
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    w = lambda t: PENALTY_RATE * t.map(smp).to_numpy() * k_of(t)

    def bundle_W(x: pd.DataFrame) -> float:
        a = x.groupby(["g", "ts"]).err.sum().abs().reset_index()
        return float((w(a.ts) * a.err).sum())

    rows = []
    for s in ("S1", "S2"):
        for f in FOLD_NAMES:
            pv = ensemble(pd.read_parquet(f"{P.PROC}/cv3_seedpred_E4_{s}_{f}.parquet"), SETS[s])
            pv["ts"] = pv.ts.dt.as_unit("us")
            pv = pv.merge(gp[["site_id", "ts", "bad"]], on=["site_id", "ts"], how="left")
            pv["bad"] = pv.bad.fillna(False).astype(bool)
            pv["g"] = pv.site_id.map(mirror)
            pv["err"] = pv.kwh - pv.energy
            W_all, W_clean = bundle_W(pv), bundle_W(pv[~pv.bad])
            site_w = w(pv.ts) * pv.err.abs().to_numpy()
            b = pv[pv.bad]
            rows.append({"세트": s, "fold": f, "장애 제외 행": len(b), "행 비중%": len(b) / len(pv) * 100,
                         "발전소-일": b.assign(d=P.target_date(b.ts)).groupby(["site_id", "d"]).ngroups,
                         "날짜 수": P.target_date(b.ts).nunique(),
                         "W 전체": W_all / M, "W 제외 후": W_clean / M, "(i) W 차이": (W_all - W_clean) / M,
                         "(i) 비중%": (W_all - W_clean) / W_all * 100,
                         "(ii) 발전소별 가중 절대오차 비중%": site_w[pv.bad.to_numpy()].sum() / site_w.sum() * 100})
    t = pd.DataFrame(rows)
    print("\n=== ② 장애 제외 행(exclude·exclude_run)과 W (백만원), S1·S2 평균 ===")
    print(t.groupby("fold")[["장애 제외 행", "행 비중%", "발전소-일", "날짜 수", "W 전체", "W 제외 후", "(i) W 차이",
                             "(i) 비중%", "(ii) 발전소별 가중 절대오차 비중%"]].mean().round(3).to_string())
    print("S1·S2 간 (i) 비중 최대 차이(%p):",
          round(float(t.groupby("fold")["(i) 비중%"].agg(lambda v: v.max() - v.min()).max()), 3))


def main() -> None:
    t0 = time.time()
    pd.set_option("display.width", 250)
    sites = pd.read_csv(f"{P.RAW}/sites.csv").set_index("site_id")
    alignment(sites, day_cloud())
    outage_share()
    print(f"\n{time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
