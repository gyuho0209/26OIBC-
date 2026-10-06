"""진단 (학습 없음): mirror 전제의 원인 나누기 — 거리 효과 vs 같은 예보 효과, 날짜 유형별 구성 손실.

    python src/cv3_seedsets.py                 # 선행: E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet)
    python src/diag_distance_daytype.py

공통: E4 세트(S1·S2) 앙상블(시드 3개 중앙값) 예측, mirror 구성, train SMP.
(1) 거리 구간별 오차 상관
    오차 = (예측 − 실적) ÷ 설비용량, 낮 시간(E4 예측 > 0), 장애 제외일(exclude·exclude_run) 행 제외.
    발전소 쌍 상관은 diag_mirror_premise.pair_stats 와 같음 (공통 시각 10개 이상).
    거리 = sites.csv 위경도의 대원거리(km). 좌표는 발전소마다 최대 2 km 이동된 값(README:73)이라 ±수 km 오차가 있다.
    구간 0~10, 10~50, 50~150, 150 km 이상. 구간 안에서 같은 A 관측소 쌍과 다른 관측소 쌍을 따로 평균.
(2) 날짜 유형별 W
    관측소별 그날 평균 오차 = 낮 시간·장애 제외 행의 (예측 − 실적) 합 ÷ 설비용량 합.
    관측소 평균 오차의 부호가 한쪽으로 80% 이상 몰린 날 = "전국 같은 방향", 그 외 = "지역별로 다름".
    W는 채점과 같이 모든 행으로 계산 (0.1 × SMP × k × |예측 합계 − 실적 합계|), mirror 2묶음과 한 묶음 비교.
결과는 S1·S2 평균으로 출력 (세트 간 차이도 함께). 파일은 쓰지 않는다.
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE
from cv3_seedsets import SETS, FOLD_NAMES, ensemble
from diag_mirror_premise import pair_stats

BINS, LAB = [0, 10, 50, 150, np.inf], ["0~10km", "10~50km", "50~150km", "150km 이상"]
SAME_DAY_SHARE = 0.8
M = 1e6


def haversine_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la, lo = np.radians(lat), np.radians(lon)
    dla, dlo = la[:, None] - la[None, :], lo[:, None] - lo[None, :]
    a = np.sin(dla / 2) ** 2 + np.cos(la[:, None]) * np.cos(la[None, :]) * np.sin(dlo / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def day_W(raw: pd.DataFrame, comp: pd.Series | None, smp: pd.Series) -> pd.Series:
    """대상일별 W (원). comp=None 이면 253곳 한 묶음."""
    x = raw.assign(g=raw.site_id.map(comp) if comp is not None else "ALL", err=raw.kwh - raw.energy)
    g = x.groupby(["g", "ts"]).err.sum().abs().reset_index()
    g["W"] = PENALTY_RATE * g.ts.map(smp).to_numpy() * k_of(g.ts) * g.err
    return g.groupby(P.target_date(g.ts).to_numpy()).W.sum()


def main() -> None:
    t0 = time.time()
    pd.set_option("display.width", 250)
    sites = pd.read_csv(f"{P.RAW}/sites.csv").set_index("site_id")    # 위경도는 sites.csv 값만 사용
    cap, sta = sites.capacity_kw, sites.wa_station
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    gp = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude", "exclude_run"])
    gp["ts"] = gp.ts.dt.as_unit("us")
    bad = gp[gp.exclude | gp.exclude_run][["site_id", "ts"]].assign(drop=True)

    r1, r2 = [], []
    for s in ("S1", "S2"):
        for f in FOLD_NAMES:
            raw = ensemble(pd.read_parquet(f"{P.PROC}/cv3_seedpred_E4_{s}_{f}.parquet"), SETS[s])
            raw["ts"] = raw.ts.dt.as_unit("us")
            pv = raw.merge(bad, on=["site_id", "ts"], how="left")
            pv = pv[pv["drop"].isna() & (pv.kwh > 0)].copy()
            pv["e"] = (pv.kwh - pv.energy) / pv.site_id.map(cap)

            # ---- (1) 거리 구간별 상관 (낮 전체)
            E = pv.pivot_table(index="ts", columns="site_id", values="e")
            ids = E.columns
            corr, _ = pair_stats(E)
            D = haversine_km(sites.lat.reindex(ids).to_numpy(), sites.lon.reindex(ids).to_numpy())
            iu = np.triu_indices(len(ids), 1)
            st = sta.reindex(ids).to_numpy()
            same = st[iu[0]] == st[iu[1]]
            df = pd.DataFrame({"구간": pd.cut(D[iu], BINS, labels=LAB, right=False), "same": same, "c": corr[iu]})
            for lab in LAB:
                x = df[df.구간 == lab]
                r1.append({"세트": s, "fold": f, "거리": lab, "쌍": len(x), "상관 전체": x.c.mean(),
                           "같은 관측소 쌍": int(x.same.sum()), "상관(같은)": x.c[x.same].mean(),
                           "다른 관측소 쌍": int((~x.same).sum()), "상관(다른)": x.c[~x.same].mean()})

            # ---- (2) 날짜 분류: 관측소별 그날 평균 오차(설비용량 가중)의 부호 일치율
            pv["d"] = P.target_date(pv.ts)
            pv["st"] = pv.site_id.map(sta)
            pv["cap"] = pv.site_id.map(cap)
            pv["ek"] = pv.kwh - pv.energy
            sd = pv.groupby(["d", "st"]).agg(ek=("ek", "sum"), cap=("cap", "sum"))
            m = sd.ek / sd.cap
            agree = np.sign(m[m != 0]).groupby(level="d").apply(lambda x: max((x > 0).mean(), (x < 0).mean()))
            dcls = pd.Series(np.where(agree >= SAME_DAY_SHARE, "전국 같은 방향", "지역별로 다름"), index=agree.index)
            dd = pd.DataFrame({"Wm": day_W(raw, mirror, smp), "W1": day_W(raw, None, smp)})
            dd = dd.join(dcls.rename("cls"), how="left").fillna({"cls": "분류 불가"})
            tot_m, tot_gap = dd.Wm.sum(), (dd.Wm - dd.W1).sum()
            for c, x in dd.groupby("cls"):
                r2.append({"세트": s, "fold": f, "날짜 유형": c, "일수": len(x), "일수 비중%": len(x) / len(dd) * 100,
                           "W(mirror)": x.Wm.sum() / M, "W 비중%": x.Wm.sum() / tot_m * 100,
                           "W(한 묶음)": x.W1.sum() / M, "mirror−한묶음": (x.Wm - x.W1).sum() / M,
                           "차이 비중%": (x.Wm - x.W1).sum() / tot_gap * 100,
                           "일평균 차이": (x.Wm - x.W1).mean() / M})

    t1, t2 = pd.DataFrame(r1), pd.DataFrame(r2)
    key = ["fold", "거리"]
    a = t1.groupby(key, sort=False)[["쌍", "상관 전체", "같은 관측소 쌍", "상관(같은)", "다른 관측소 쌍", "상관(다른)"]].mean()
    print("=== (1) 거리 구간별 오차 상관 (낮 전체, S1·S2 평균) ===\n" + a.round(3).to_string())
    print("S1·S2 간 상관 최대 차이:", round(float(t1.groupby(key)[["상관 전체", "상관(같은)", "상관(다른)"]]
                                            .agg(lambda x: x.max() - x.min()).max().max()), 4))
    b = t2.groupby(["fold", "날짜 유형"], sort=False)[["일수", "일수 비중%", "W(mirror)", "W 비중%", "W(한 묶음)",
                                                    "mirror−한묶음", "차이 비중%", "일평균 차이"]].mean()
    print("\n=== (2) 날짜 유형별 W와 mirror−한 묶음 (백만원, S1·S2 평균) ===\n" + b.round(3).to_string())
    print("S1·S2 간 일수 차이:", t2.pivot_table(index=["fold", "날짜 유형"], columns="세트", values="일수")
          .diff(axis=1).iloc[:, -1].abs().max())
    print(f"\n{time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
