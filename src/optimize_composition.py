"""3단계: 집합 구성 최적화.

    python src/optimize_composition.py [--pred data/processed/val_pred_best_stage1.parquet]

검증 구간 발전소별 예측(1단계 모델, 2024-06 이전 데이터로 학습)의 오차 e_it = 예측 − 실적으로
    W(구성) = 0.1 × Σ_t SMP_t·k_t·( |Σ_{i∈G1} e_it| + |Σ_{i∈G2} e_it| )
를 최소화한다. SMP는 train/smp.csv (검증 구간도 학습 구간 안).
제약: 두 묶음 각각 설비용량 ≥ 20,000 kW.

과적합 확인: 구성은 앞 6개월(H1: 2024-06 ~ 2024-11)로 정하고 뒤 6개월(H2: 2024-12 ~ 2025-05)로 평가.
비교 대상
  current : sites.csv current_group
  mirror  : 오차를 보지 않는 구조적 분할 — 같은 A 관측소 발전소를 용량순으로 번갈아 배정 (각 묶음이 전체의 축소판)
  opt_H1  : H1 오차로 국소탐색 (이동 + 교환), 여러 시작점 중 H1 최선
  opt_H1(mirror 시작) 등 시작점별 결과도 함께 출력
출력: data/processed/composition_<이름>.csv
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE
from validate import log_experiment
from validators import validate_groups, print_result

MIN_CAP = 20_000.0
H1 = (pd.Timestamp("2024-06-01 01:00", tz="Asia/Seoul"), pd.Timestamp("2024-12-01 00:00", tz="Asia/Seoul"))
H2 = (pd.Timestamp("2024-12-01 01:00", tz="Asia/Seoul"), pd.Timestamp("2025-06-01 00:00", tz="Asia/Seoul"))
N_RANDOM_STARTS = 8
TOP_K_SWAP = 30


def error_matrix(pv: pd.DataFrame, site_ids, smp: pd.Series, lo, hi):
    """(발전소 × 시각) 오차 행렬과 시각 가중치. 가중치·오차가 모두 0인 시각은 제외."""
    x = pv[(pv.ts >= lo) & (pv.ts <= hi)]
    e = (x.assign(err=x.kwh - x.energy)
          .pivot_table(index="site_id", columns="ts", values="err", aggfunc="sum")
          .reindex(site_ids).fillna(0.0))
    ts = pd.DatetimeIndex(e.columns)
    w = PENALTY_RATE * ts.map(smp).to_numpy() * k_of(ts)
    E = e.to_numpy()
    keep = (w > 0) & (np.abs(E).sum(axis=0) > 0)
    return E[:, keep], w[keep]


def W_of(s: np.ndarray, E: np.ndarray, w: np.ndarray) -> float:
    S1 = s.astype(float) @ E
    S2 = E.sum(axis=0) - S1
    return float((w * (np.abs(S1) + np.abs(S2))).sum())


def feasible(s, cap, total):
    c1 = cap[s].sum()
    return c1 >= MIN_CAP and total - c1 >= MIN_CAP


def repair(s, cap, total, rng):
    s = s.copy()
    while not feasible(s, cap, total):
        c1 = cap[s].sum()
        src = np.flatnonzero(~s) if c1 < MIN_CAP else np.flatnonzero(s)
        i = rng.choice(src)
        s[i] = ~s[i]
    return s


def local_search(s, E, w, cap, total, max_iter=2000):
    """최선 개선 이동/교환 반복. s: bool (True=G1)."""
    s = s.copy()
    tot = E.sum(axis=0)
    S1 = s.astype(float) @ E
    cur = float((w * (np.abs(S1) + np.abs(tot - S1))).sum())
    for _ in range(max_iter):
        d = np.where(s, -1.0, 1.0)                       # 이동 시 G1 합계 변화 부호
        A = S1[None, :] + d[:, None] * E
        delta = (w * (np.abs(A) + np.abs(tot - A))).sum(axis=1) - cur
        c1 = cap[s].sum()
        c1_new = c1 + d * cap
        ok = (c1_new >= MIN_CAP) & (total - c1_new >= MIN_CAP)
        delta_m = np.where(ok, delta, np.inf)
        i = int(np.argmin(delta_m))
        best = (delta_m[i], ("move", i))
        # 교환: 단독 이동 이득 상위 후보끼리
        g1, g2 = np.flatnonzero(s), np.flatnonzero(~s)
        c1_cand = g1[np.argsort(delta[g1])[:TOP_K_SWAP]]
        c2_cand = g2[np.argsort(delta[g2])[:TOP_K_SWAP]]
        for a in c1_cand:
            nc = c1 - cap[a] + cap[c2_cand]
            okb = (nc >= MIN_CAP) & (total - nc >= MIN_CAP)
            if not okb.any():
                continue
            B = S1[None, :] - E[a][None, :] + E[c2_cand]
            dv = (w * (np.abs(B) + np.abs(tot - B))).sum(axis=1) - cur
            dv = np.where(okb, dv, np.inf)
            j = int(np.argmin(dv))
            if dv[j] < best[0]:
                best = (dv[j], ("swap", a, int(c2_cand[j])))
        if best[0] >= -1e-6:
            break
        if best[1][0] == "move":
            i = best[1][1]
            S1 = S1 + (-E[i] if s[i] else E[i])
            s[i] = ~s[i]
        else:
            _, a, b = best[1]
            S1 = S1 - E[a] + E[b]
            s[a], s[b] = False, True
        cur += best[0]
    return s, cur


def mirror_split(sites: pd.DataFrame, total: float, rng) -> np.ndarray:
    """오차를 쓰지 않는 구조적 분할: A 관측소별로 용량 내림차순 정렬 후 묶음 용량이 작은 쪽에 배정."""
    s = np.zeros(len(sites), bool)
    c = [0.0, 0.0]
    order = sites.assign(i=np.arange(len(sites))).sort_values(["wa_station", "capacity_kw"],
                                                             ascending=[True, False])
    for st, grp in order.groupby("wa_station", sort=True):
        for i, cap in zip(grp.i, grp.capacity_kw):
            g = 0 if c[0] <= c[1] else 1
            s[i] = g == 0
            c[g] += cap
    return repair(s, sites.capacity_kw.to_numpy(), total, rng)


def region_table(sites: pd.DataFrame, s: np.ndarray) -> pd.DataFrame:
    lat_m, lon_m = sites.lat.median(), sites.lon.median()
    reg = (np.where(sites.lat >= lat_m, "북", "남") + np.where(sites.lon >= lon_m, "동", "서"))
    t = (sites.assign(group=np.where(s, "G1", "G2"), region=reg)
              .pivot_table(index="region", columns="group", values="capacity_kw", aggfunc="sum")
              .fillna(0))
    return (t / t.sum() * 100).round(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=f"{P.PROC}/val_pred_best_stage1.parquet")
    a = ap.parse_args()
    rng = np.random.default_rng(P.SEED)

    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    ids = sites.site_id.to_numpy()
    cap = sites.capacity_kw.to_numpy()
    total = cap.sum()
    smp = P.load_smp_train()
    pv = pd.read_parquet(a.pred)
    pv["ts"] = pv.ts.dt.as_unit("us")
    print(f"예측: {a.pred}")
    E1, w1 = error_matrix(pv, ids, smp, *H1)
    E2, w2 = error_matrix(pv, ids, smp, *H2)
    EA, wA = error_matrix(pv, ids, smp, H1[0], H2[1])
    print(f"H1 {E1.shape[1]}시각 / H2 {E2.shape[1]}시각 / 전체 {EA.shape[1]}시각 (가중치·오차 0인 시각 제외)")
    print(f"H1에 실적이 있는 발전소 {int((np.abs(E1).sum(1) > 0).sum())}곳, H2 {int((np.abs(E2).sum(1) > 0).sum())}곳")

    one = lambda E, w: float((w * np.abs(E.sum(axis=0))).sum())
    cur = sites.current_group.eq("A").to_numpy()
    cands = {"current": cur, "mirror": mirror_split(sites, total, rng)}

    starts = {"cur": cur, "mirror": cands["mirror"]}
    for k in range(N_RANDOM_STARTS):
        starts[f"rnd{k}"] = repair(rng.random(len(ids)) < 0.5, cap, total, rng)
    best_name, best_s, best_v = None, None, np.inf
    print("\n국소탐색 (H1 기준, 단위 백만원)")
    for name, s0 in starts.items():
        s, v = local_search(s0, E1, w1, cap, total)
        print(f"  시작={name:7s} H1 W {W_of(s0, E1, w1)/1e6:7.2f} → {v/1e6:7.2f}   H2 W {W_of(s, E2, w2)/1e6:7.2f}   "
              f"이동 발전소 {int((s != s0).sum())}곳")
        cands[f"opt_H1[{name}]"] = s
        if v < best_v:
            best_name, best_s, best_v = name, s, v
    cands["opt_H1"] = best_s
    s_full, _ = local_search(best_s, EA, wA, cap, total)
    cands["opt_full(참고)"] = s_full

    rows = []
    for name, s in cands.items():
        if name.startswith("opt_H1[") and name != f"opt_H1[{best_name}]":
            continue
        rows.append({"구성": name, "G1 kW": cap[s].sum(), "G2 kW": total - cap[s].sum(),
                     "G1 수": int(s.sum()),
                     "W_H1": W_of(s, E1, w1) / 1e6, "W_H2": W_of(s, E2, w2) / 1e6,
                     "W_1년": W_of(s, EA, wA) / 1e6})
    rows.append({"구성": "한 묶음(참고 기준)", "W_H1": one(E1, w1) / 1e6, "W_H2": one(E2, w2) / 1e6,
                 "W_1년": one(EA, wA) / 1e6})
    t = pd.DataFrame(rows).set_index("구성")
    base = t.loc["current"]
    for c in ("W_H1", "W_H2", "W_1년"):
        t["Δ" + c[1:]] = t[c] - base[c]
    print("\n(W 단위 백만원, Δ = current 대비)\n" + t.round(2).to_string())
    R = float((pv.energy * pv.ts.map(smp)).sum())        # 매전수익 (검증 1년, 구성과 무관)
    log_experiment([(f"comp:{n}", f"구성 {n} | H1 W {r['W_H1']:.2f}M, H2 W {r['W_H2']:.2f}M (백만원)",
                     R - r["W_1년"] * 1e6, r["W_1년"] * 1e6, R, "NA")
                    for n, r in t.iterrows() if not n.startswith("opt_H1[")])

    for name in ("mirror", "opt_H1", "opt_full(참고)"):
        s = cands[name]
        comp = pd.DataFrame({"site_id": ids, "group": np.where(s, "G1", "G2")})
        res = validate_groups(comp, sites)               # 저장 전 검사 (253곳 전부·G1/G2·각 ≥ 20,000 kW)
        if not res.ok:
            print_result(res, f"구성 {name} 검사 실패 → 저장하지 않음")
            raise SystemExit(1)
        fn = name.replace("(참고)", "").replace("[", "_").replace("]", "")
        comp.to_csv(f"{P.PROC}/composition_{fn}.csv", index=False)
    print("\n지역별 설비용량 비중(%, 위도·경도 중앙값으로 4분할, 각 묶음 합계=100)")
    for name in ("current", "mirror", "opt_H1"):
        print(f"[{name}]\n{region_table(sites, cands[name]).to_string()}")
    for name in ("current", "mirror", "opt_H1"):
        s = cands[name]
        both = sites.assign(g=s).groupby("wa_station").g.agg(lambda x: x.any() and not x.all()).mean()
        e1, e2 = s.astype(float) @ E2, (~s).astype(float) @ E2
        m = w2 > 0
        sign_same = float((np.sign(e1[m]) == np.sign(e2[m])).mean())
        print(f"  {name:8s} 두 묶음에 모두 속한 A관측소 비율 {both*100:.0f}% | H2 오차 부호 일치율 {sign_same*100:.1f}% "
              f"| 오차 상관 {np.corrcoef(e1[m], e2[m])[0,1]:.3f}")


if __name__ == "__main__":
    main()
