"""판정 도구 정밀도 진단 (학습 없음, 저장된 예측만 읽음). 2026-10-08 판정 v2의 근거 분석을 재현한다.

    python src/diag_judge_power.py cache        # 저장 예측 → 일 단위 W 캐시 + experiment_log W와 일치 확인
    python src/diag_judge_power.py components   # 흔들림 분해 (시드 세트 / 날짜 표본), 반년 분할, 시드 수별 분산, 부트스트랩 근사 확인
    python src/diag_judge_power.py power        # 판정 설계 비교 + 판정 v2 변형 비교 + 같은 오탐률 검출 확률 (가상 후보, 수 분)
    python src/diag_judge_power.py all          # 위 세 단계 차례로 (캐시가 이미 있으면 그대로 사용)
    --out DIR                                   # 표 CSV 저장 폴더 (기본: 저장 안 함)

입력 (읽기만): data/processed/cv3_pred_E4ens3_*, cv3_pred_E4_*, cv3_seedpred_{E4,uncC,E4rec365,E4acen,E4srcA,E4srcB}_*,
  cv3_grouppred_*, composition_mirror.csv, data/raw/train/smp.csv (W 계산용. 평가 구간 smp.csv는 쓰지 않음).
피처를 만들지 않으므로 생성 시각 문제 없음 (저장된 검증 예측과 실적으로 W만 다시 계산).

캐시: data/processed/judge_daily_<fold>.npz (이미 있으면 덮어쓰지 않음). 값 = mirror 2묶음 합의 일 단위 W (원, 대상일 = ts − 1h).
  "<모델>|<세트>|<시드>"  : 단일 시드        "<모델>|<세트>|med" : 세트 안 시드 중앙값 (발전소별 → 묶음 합)
  "<모델>|P6|k<3·5>|<시드들>" : S1∪S2 6개 시드 중 k개 중앙값 (E4·uncC·E4rec365·E4acen)
  "comb|<세트>|med" : A·B 결합 0.5·E4 + 0.25·A′ + 0.25·B′ (빈 행은 E4)   "blend|<세트>|med" : 블렌드 50:50
  "E4|S0|med" = cv3_pred_E4ens3, "E4|S0|42" = cv3_pred_E4 (시드 42)
  합계는 experiment_log.csv의 fold W와 1원 이내로 같아야 함 (다르면 중단).

흔들림 분해 (fold 합 ΔW = 후보 − E4, 같은 시드 세트, 백만원):
  시드(a) = 같은 후보의 세트 간 ΔW 분산 / 부트 = 세트별 날짜 부트스트랩 분산 (해석식 n·var)
  iid = 세트 간 일별 ΔW 차이로 본, 부트스트랩 안에 섞인 시드 몫 / 날짜(b) = 부트 − iid
모의실험: X[s,h] = μ·a_h + τ_h + D_h + E[s,h]  (h = fold 또는 반년 6~11월·12~5월)
  a_h 효과 배분 (E4 W 비례 기본, 균등·fold3 집중 민감도), τ_h fold별 효과 차이 (관측 이질성, 평균 0),
  D_h 날짜 잡음 (세트 공통), E 시드 잡음 (세트별 독립, 시드 k개 → 정규 중앙값 분산비 v(k)/v(3)).
  분산은 후보 5개(c·블렌드·최근 가중치·A·B 결합·A 중심) 풀링. 부트스트랩 상한은 정규 근사 (components에서 확인).
  판정 v2 = "80% 상한<0" + fold 가드 행 (fold 가드는 정규 근사).
"""
from __future__ import annotations
import argparse, itertools, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE
from validate import OUTD
from cv3_seedsets import SETS, FOLD_NAMES

M = 1e6
FOLDS = list(FOLD_NAMES)
P6 = SETS["S1"] + SETS["S2"]                         # 6개 시드 (부분집합 중앙값용)
S_OF = {sd: ("S1" if sd in SETS["S1"] else "S2") for sd in P6}
SEED_MODELS = [("E4", ["S1", "S2"]), ("uncC", ["S0", "S1", "S2"]), ("E4rec365", ["S1", "S2"]),
               ("E4acen", ["S1", "S2"]), ("E4srcA", ["S1", "S2"]), ("E4srcB", ["S1", "S2"])]
STAND = ["E4", "uncC", "E4rec365", "E4acen"]          # 6시드 부분집합 계산 대상 (같은 시드로 짝지음)
CANDS = {"c": ("uncC", ["S0", "S1", "S2"]), "blend": ("blend", ["S0", "S1", "S2"]),
         "rec": ("E4rec365", ["S1", "S2"]), "ab": ("comb", ["S1", "S2"]), "acen": ("E4acen", ["S1", "S2"])}
NAMES_KO = {"c": "c) 주변 불확실성", "blend": "블렌드 50:50", "rec": "최근 가중치", "ab": "A·B 결합", "acen": "A 중심"}
PROFILES = {"전체": list(CANDS), "독립형": ["c", "rec", "acen"], "결합형": ["blend", "ab"]}
PROFILES_KO = {"전체 5개": list(CANDS), "독립 모델형(c·최근·A중심)": ["c", "rec", "acen"],
               "결합형(블렌드·A·B 결합)": ["blend", "ab"]}
LOG_CHECK = {"E4|S1|med": "cv3seed:E4:S1:{f}", "E4|S2|med": "cv3seed:E4:S2:{f}", "uncC|S0|med": "cv3seed:uncC:S0:{f}",
             "uncC|S2|med": "cv3seed:uncC:S2:{f}", "E4rec365|S1|med": "cv3rec:S1:{f}", "E4acen|S2|med": "cv3acen:S2:{f}",
             "comb|S1|med": "cv3ab:결합:S1:{f}", "comb|S2|med": "cv3ab:결합:S2:{f}",
             "blend|S0|med": "cv3blend:블렌드:S0:{f}", "blend|S2|med": "cv3blend:블렌드:S2:{f}",
             "E4|S0|42": "cv3:E4:mirror:{f}"}
Z90, Z80 = 1.6449, 0.8416
VMED = {1: 1.0, 3: 0.4487, 5: 0.2868}                # 정규 중앙값 분산 (관측 V3/V1 = 0.458로 확인)
N_SIM = 200_000
Z, DATES = {}, {}                                    # fold → 캐시 / 대상일


def cache_path(f: str) -> str:
    return f"{P.PROC}/judge_daily_{f}.npz"


# ---------------------------------------------------------------- 캐시
def read(name: str) -> pd.DataFrame:
    d = pd.read_parquet(f"{P.PROC}/{name}.parquet")
    d["ts"] = d.ts.dt.as_unit("us")
    return d


def build_cache() -> None:
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    for f in FOLDS:
        base = read(f"cv3_pred_E4ens3_{f}")
        gl = base.site_id.map(mirror)
        assert gl.notna().all()
        gcode = (gl == "G2").to_numpy().astype(int)
        tsu = np.sort(base.ts.unique())
        tcode = np.searchsorted(tsu, base.ts.to_numpy())
        nT = len(tsu)
        code = gcode * nT + tcode
        tsi = pd.DatetimeIndex(tsu)
        smp_h = smp.reindex(tsi).to_numpy()
        assert not np.isnan(smp_h).any()
        k_h = k_of(tsi).astype(float)
        dates = P.target_date(pd.Series(tsi))
        dcode, dlab = pd.factorize(dates, sort=True)
        A = np.bincount(code, weights=base.energy.to_numpy(), minlength=2 * nT).reshape(2, nT)

        def agg(kwh):
            return np.bincount(code, weights=kwh, minlength=2 * nT).reshape(2, nT)

        def daily_from_agg(Pg):
            w = PENALTY_RATE * smp_h * k_h * np.abs(Pg - A).sum(axis=0)
            return np.bincount(dcode, weights=w, minlength=len(dlab))

        def same_rows(d):
            assert (d.site_id.values == base.site_id.values).all() and (d.ts.values == base.ts.values).all()
            assert np.allclose(d.energy.values, base.energy.values)

        out = {"E4|S0|med": daily_from_agg(agg(base.kwh.to_numpy()))}
        s42 = read(f"cv3_pred_E4_{f}"); same_rows(s42)
        out["E4|S0|42"] = daily_from_agg(agg(s42.kwh.to_numpy()))

        site_med = {}                                  # (모델, 세트) → 발전소별 중앙값 (결합용)
        for m, sets in SEED_MODELS:
            cols = {}
            for s in sets:
                d = read(f"cv3_seedpred_{m}_{s}_{f}"); same_rows(d)
                X = d[[f"kwh_{sd}" for sd in SETS[s]]].to_numpy()
                for j, sd in enumerate(SETS[s]):
                    cols[sd] = X[:, j]
                    out[f"{m}|{s}|{sd}"] = daily_from_agg(agg(X[:, j]))
                med = np.median(X, axis=1)
                site_med[(m, s)] = med
                out[f"{m}|{s}|med"] = daily_from_agg(agg(med))
                if "src_missing" in d:
                    site_med[(m, s, "miss")] = d.src_missing.to_numpy()
            if m in STAND:
                M6 = np.column_stack([cols[sd] for sd in P6])
                for k in (3, 5):
                    for sub in itertools.combinations(range(6), k):
                        key = f"{m}|P6|k{k}|" + "-".join(str(P6[i]) for i in sub)
                        out[key] = daily_from_agg(agg(np.median(M6[:, list(sub)], axis=1)))
            print(f, m, "완료", flush=True)

        for s in ["S1", "S2"]:                         # A·B 결합 (0.5·E4 + 0.25·A′ + 0.25·B′, 빈 행은 E4)
            e4, a, b = site_med[("E4", s)], site_med[("E4srcA", s)], site_med[("E4srcB", s)]
            am, bm = site_med[("E4srcA", s, "miss")], site_med[("E4srcB", s, "miss")]
            comb = 0.5 * e4 + 0.25 * np.where(am, e4, a) + 0.25 * np.where(bm, e4, b)
            out[f"comb|{s}|med"] = daily_from_agg(agg(comb))

        for s in ["S0", "S1", "S2"]:                   # 블렌드 50:50 (묶음 모델 없는 시각은 E4)
            e4agg = agg(base.kwh.to_numpy()) if s == "S0" else agg(site_med[("E4", s)])
            gp = read(f"cv3_grouppred_{s}_{f}")
            G = np.full((2, nT), np.nan)
            gi = (gp.group == "G2").to_numpy().astype(int)
            ti = np.searchsorted(tsu, gp.ts.to_numpy())
            ok = (ti < nT) & (tsu[np.minimum(ti, nT - 1)] == gp.ts.to_numpy())
            G[gi[ok], ti[ok]] = gp.fc_group.to_numpy()[ok]
            G = np.where(np.isnan(G), e4agg, G)
            out[f"blend|{s}|med"] = daily_from_agg(0.5 * e4agg + 0.5 * G)

        np.savez_compressed(cache_path(f), dates=np.array([str(x) for x in dlab]), **out)
        print(f, "저장", cache_path(f), len(out), "키", flush=True)


def load_cache() -> None:
    for f in FOLDS:
        Z[f] = np.load(cache_path(f))
        DATES[f] = pd.to_datetime(Z[f]["dates"])


def check_cache_log() -> None:
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    mx = 0.0
    for f in FOLDS:
        for k, e in LOG_CHECK.items():
            rows = log.loc[log.experiment == e.format(f=f), "val_W"]
            if rows.empty:
                sys.exit(f"[중단] 로그 행 없음 {e.format(f=f)}")
            d = Z[f][k].sum() - float(rows.iloc[-1])
            mx = max(mx, abs(d))
            if abs(d) >= 1.0:
                sys.exit(f"[중단] 캐시 W가 로그와 다름 {f} {k} 차이 {d:+,.1f}원")
    print(f"캐시 W = experiment_log W 확인 (최대 |차이| {mx:.3f}원)", flush=True)


# ---------------------------------------------------------------- 흔들림 분해
def dx(c, s, f, mask=None):
    cp = CANDS[c][0]
    d = (Z[f][f"{cp}|{s}|med"] - Z[f][f"E4|{s}|med"]) / M
    return d if mask is None else d[mask]


def comp(c, f, mask=None) -> dict:
    """후보 c의 fold f (mask 날짜만) 성분. X = 세트별 ΔW 합, boot/iid/seed/day = 분산 (백만원²)."""
    sets = CANDS[c][1]
    xs = {s: dx(c, s, f, mask) for s in sets}
    n = len(next(iter(xs.values())))
    X = np.array([xs[s].sum() for s in sets])
    boot = np.mean([n * np.var(xs[s]) for s in sets])                       # 부트스트랩 분산 (해석식)
    iid = np.mean([n * np.var(xs[a] - xs[b]) / 2 for a, b in itertools.combinations(sets, 2)])
    seed = np.var(X, ddof=1)
    return dict(X=X, boot=boot, iid=iid, seed=seed, day=max(boot - iid, 0.0), n=n, Xbar=X.mean(), ns=len(sets))


def components(out: str | None) -> None:
    pd.set_option("display.width", 250)
    # 1) 후보별 fold 단위 분해
    rows, prof = [], {}
    for c, (cp, sets) in CANDS.items():
        cf = {f: comp(c, f) for f in FOLDS}
        prof[c] = cf
        Xm = np.array([np.mean([cf[f]["X"][i] for f in FOLDS]) for i in range(len(sets))])   # 세트별 3fold 평균
        r = {"후보": NAMES_KO[c], "세트수": len(sets)}
        for f in FOLDS:
            r[f"{f} 시드SD"] = np.sqrt(cf[f]["seed"])
            r[f"{f} 날짜SD"] = np.sqrt(cf[f]["day"])
            r[f"{f} 부트SD"] = np.sqrt(cf[f]["boot"])
        r["평균 시드SD(관측)"] = np.std(Xm, ddof=1)
        r["평균 시드SD(fold합)"] = np.sqrt(sum(cf[f]["seed"] for f in FOLDS) / 9)
        r["평균 날짜SD"] = np.sqrt(sum(cf[f]["day"] for f in FOLDS) / 9)
        r["평균 부트SD"] = np.sqrt(sum(cf[f]["boot"] for f in FOLDS) / 9)
        r["시드 지속배수"] = sum(cf[f]["seed"] for f in FOLDS) / sum(cf[f]["iid"] for f in FOLDS)
        Xbar = np.array([cf[f]["X"].mean() for f in FOLDS])
        noise = np.mean([cf[f]["day"] + cf[f]["seed"] / len(sets) for f in FOLDS])
        r["fold 이질 SD"] = np.sqrt(max(np.var(Xbar, ddof=1) - noise, 0))
        r["fold별 ΔW(세트평균)"] = " / ".join(f"{v:+.2f}" for v in Xbar)
        rows.append(r)
    t = pd.DataFrame(rows).set_index("후보")
    print("=== 후보별 흔들림 (백만원, SD) ===")
    print(t.round(2).to_string())

    def pool(names):
        o = {}
        for f in FOLDS:
            o[f] = {k: float(np.mean([prof[c][f][k] for c in names])) for k in ("seed", "iid", "day", "boot")}
        o["tau2"] = float(np.mean([t.loc[NAMES_KO[c], "fold 이질 SD"] ** 2 for c in names]))
        return o

    pp = {k: pool(v) for k, v in PROFILES_KO.items()}
    print("\n=== 풀링 프로파일 (fold 합 기준 SD, 백만원) ===")
    for k, p in pp.items():
        print(k, {f: {kk: round(float(np.sqrt(p[f][kk])), 2) for kk in ("seed", "iid", "day", "boot")} for f in FOLDS},
              "fold이질SD", round(float(np.sqrt(p["tau2"])), 2))
        sm = np.sqrt(sum(p[f]["seed"] for f in FOLDS) / 9); dm = np.sqrt(sum(p[f]["day"] for f in FOLDS) / 9)
        bm = np.sqrt(sum(p[f]["boot"] for f in FOLDS) / 9)
        print(f"   3fold 평균 기준: 시드SD {sm:.3f} | 순수 날짜SD {dm:.3f} | 부트SD {bm:.3f} | 시드 분산 비중 {sm**2/(sm**2+dm**2)*100:.0f}%")

    # 2) E4 자체 W 흔들림 (참고)
    e = pd.DataFrame({s: [Z[f][f"E4|{s}|med"].sum() / M for f in FOLDS] for s in ["S0", "S1", "S2"]}, index=FOLDS).T
    print("\nE4 W (백만원)\n", e.round(3).to_string(), "\n세트 간 SD", e.std(ddof=1).round(3).to_dict(),
          "3fold평균 SD", round(e.mean(axis=1).std(ddof=1), 3))

    # 3) 반년 분할 (6 fold 계획용): H1 = 6~11월, H2 = 12~5월
    half = {}
    for c in CANDS:
        for f in FOLDS:
            mo = DATES[f].month
            for h, msk in (("H1", (mo >= 6) & (mo <= 11)), ("H2", ~((mo >= 6) & (mo <= 11)))):
                half[(c, f, h)] = comp(c, f, np.asarray(msk))
    pairs = []                                         # 시드 잡음의 반년 간 상관 (세트 차이 기준)
    for c, (cp, sets) in CANDS.items():
        for f in FOLDS:
            for a, b in itertools.combinations(sets, 2):
                d1 = half[(c, f, "H1")]["X"][sets.index(a)] - half[(c, f, "H1")]["X"][sets.index(b)]
                d2 = half[(c, f, "H2")]["X"][sets.index(a)] - half[(c, f, "H2")]["X"][sets.index(b)]
                pairs.append((d1, d2))
    pairs = np.array(pairs)
    rho_set = float(np.sum(pairs[:, 0] * pairs[:, 1]) / np.sqrt(np.sum(pairs[:, 0] ** 2) * np.sum(pairs[:, 1] ** 2)))
    print(f"\n시드 잡음 반년 간 상관 (세트 차이, 원점 기준, n={len(pairs)}): {rho_set:+.3f}")
    dev = []                                           # 단일 시드 기준 (같은 시드끼리 짝지은 ΔW, S1∪S2 6개)
    for cp in ["uncC", "E4rec365", "E4acen", "E4"]:
        for f in FOLDS:
            mo = DATES[f].month
            m1 = np.asarray((mo >= 6) & (mo <= 11))
            vals = []
            for sd in P6:
                w = Z[f][f"{cp}|{S_OF[sd]}|{sd}"] / M
                if cp != "E4":
                    w = w - Z[f][f"E4|{S_OF[sd]}|{sd}"] / M
                vals.append((w[m1].sum(), w[~m1].sum()))
            v = np.array(vals); v -= v.mean(axis=0)
            dev.append((cp, f, v))
    for lab, sel in (("ΔW 단일시드(c·최근·A중심)", ["uncC", "E4rec365", "E4acen"]), ("E4 W 단일시드", ["E4"])):
        V = np.vstack([v for cp, f, v in dev if cp in sel])
        r = np.sum(V[:, 0] * V[:, 1]) / np.sqrt(np.sum(V[:, 0] ** 2) * np.sum(V[:, 1] ** 2))
        print(f"시드 잡음 반년 간 상관 [{lab}]: {r:+.3f} (n={len(V)})")
    for k, names in PROFILES_KO.items():               # 반년 단위 성분 풀링
        hs = {kk: np.mean([[half[(c, f, h)][kk] for c in names] for f in FOLDS for h in ("H1", "H2")])
              for kk in ("seed", "iid", "day", "boot")}
        Xb = np.array([[np.mean(half[(c, f, h)]["X"]) for f in FOLDS for h in ("H1", "H2")] for c in names])
        het = np.mean([max(np.var(Xb[i], ddof=1) - np.mean([half[(c, f, h)]["day"] + half[(c, f, h)]["seed"] /
                           len(CANDS[c][1]) for f in FOLDS for h in ("H1", "H2")]), 0) for i, c in enumerate(names)])
        print(f"반년 성분 [{k}] SD: " + ", ".join(f"{kk} {np.sqrt(v):.2f}" for kk, v in hs.items()) + f", 반년 이질SD {np.sqrt(het):.2f}")
        print("   반년별 ΔW(세트평균): " + "; ".join(NAMES_KO[c] + " " + "/".join(f"{x:+.2f}" for x in Xb[i])
                                              for i, c in enumerate(names)))

    # 4) 시드 수에 따른 분산 (단일 vs 중앙값 3개, 독립 세트)
    ev = []
    for f in FOLDS:
        singles = [Z[f]["E4|S0|42"].sum()] + [Z[f][f"E4|{S_OF[sd]}|{sd}"].sum() for sd in P6]
        meds = [Z[f][f"E4|{s}|med"].sum() for s in ["S0", "S1", "S2"]]
        ev.append(("E4", f, np.var(singles, ddof=1) / M**2, np.var(meds, ddof=1) / M**2))
        s9 = [Z[f][f"uncC|S0|{sd}"].sum() for sd in SETS["S0"]] + [Z[f][f"uncC|{S_OF[sd]}|{sd}"].sum() for sd in P6]
        m3 = [Z[f][f"uncC|{s}|med"].sum() for s in ["S0", "S1", "S2"]]
        ev.append(("uncC", f, np.var(s9, ddof=1) / M**2, np.var(m3, ddof=1) / M**2))
        for cp in ["E4rec365", "E4acen"]:
            s6 = [Z[f][f"{cp}|{S_OF[sd]}|{sd}"].sum() for sd in P6]
            m2 = [Z[f][f"{cp}|{s}|med"].sum() for s in ["S1", "S2"]]
            ev.append((cp, f, np.var(s6, ddof=1) / M**2, np.var(m2, ddof=1) / M**2))
    ev = pd.DataFrame(ev, columns=["모델", "fold", "V단일", "V중앙3"])
    print("\n=== 시드 수별 W 분산 (백만원²) ===\n", ev.round(3).to_string(index=False))
    ratio = ev["V중앙3"].sum() / ev["V단일"].sum()
    g = np.random.default_rng(0).standard_normal((400000, 6))
    vmed = {k: float(np.var(np.median(g[:, :k], axis=1))) for k in (1, 3, 5)}
    print(f"V중앙3/V단일 (풀링): {ratio:.3f} | 정규 이론 중앙값 3개 {vmed[3]:.3f}, 5개 {vmed[5]:.3f}, 평균 3개 0.333")

    # 5) 부트스트랩 정규 근사 확인 (원래 방식: 세트별, fold 층화, 1000회, 시드 42)
    chk = []
    for c, (cp, sets) in CANDS.items():
        for s in sets:
            rng = np.random.default_rng(42)
            reps = np.zeros(1000)
            for f in FOLDS:
                d = dx(c, s, f)
                reps += d[rng.integers(0, len(d), size=(1000, len(d)))].sum(axis=1) / 3
            m = np.mean([dx(c, s, f).sum() for f in FOLDS])
            se = np.sqrt(sum(len(dx(c, s, f)) * np.var(dx(c, s, f)) for f in FOLDS) / 9)
            chk.append({"후보": NAMES_KO[c], "세트": s, "평균 ΔW": m, "90%상한(부트)": np.percentile(reps, 95),
                        "정규근사": m + 1.645 * se})
    print("\n=== 부트스트랩 90% 상한 vs 정규 근사 ===\n", pd.DataFrame(chk).round(3).to_string(index=False))
    if out:
        t.to_csv(f"{out}/judge_components.csv", encoding="utf-8-sig")
        print(f"저장: {out}/judge_components.csv")


# ---------------------------------------------------------------- 모의실험
def masks(f, unit):
    mo = DATES[f].month
    h1 = np.asarray((mo >= 6) & (mo <= 11))
    return [np.ones(len(mo), bool)] if unit == 3 else [h1, ~h1]


def params(names, unit):
    """unit=3: fold 3개, unit=6: 반년 6개. 반환: {day, seed, iid} 배열, 이질성 분산 tau2, E4 W (백만원, 두 세트 평균)."""
    Pm = {k: [] for k in ("day", "seed", "iid")}
    Xb = {c: [] for c in names}
    W = []
    for f in FOLDS:
        for m in masks(f, unit):
            cs = {c: comp(c, f, m) for c in names}
            for k in Pm:
                Pm[k].append(np.mean([cs[c][k] for c in names]))
            for c in names:
                Xb[c].append(cs[c]["Xbar"])
            W.append(np.mean([Z[f][f"E4|{s}|med"][m].sum() for s in ("S1", "S2")]) / M)
    Pm = {k: np.array(v) for k, v in Pm.items()}
    het = [max(np.var(Xb[c], ddof=1) - np.mean(Pm["day"] + Pm["seed"] / len(CANDS[c][1])), 0) for c in names]
    return Pm, float(np.mean(het)), np.array(W)


def alloc(kind, W):
    if kind == "비례":
        a = W / W.sum()
    elif kind == "균등":
        a = np.ones(len(W)) / len(W)
    elif kind == "fold3 집중":
        a = np.zeros(len(W)); a[-(len(W) // 3):] = 1.0
        a /= a.sum()
    return a * 3.0                                       # 연 단위 평균이 μ가 되도록


def draw(mu, Pm, a, tau2, n_sets, k, rng):
    H = len(a)
    r = VMED[k] / VMED[3]
    D = rng.standard_normal((N_SIM, 1, H)) * np.sqrt(Pm["day"])
    E = rng.standard_normal((N_SIM, n_sets, H)) * np.sqrt(Pm["seed"] * r)
    T = rng.standard_normal((N_SIM, 1, H)) * np.sqrt(tau2); T -= T.mean(axis=2, keepdims=True)
    return mu * a + T + D + E, r


def run(mu, Pm, W, a, tau2, n_sets, k, rule, rng):
    """설계 비교: 현재 규칙 / abs통합 (세트 평균·날짜 통합, 후보 = 80% 상한<0) / rel통합 (변화율 통합)."""
    X, r = draw(mu, Pm, a, tau2, n_sets, k, rng)
    need = 2 if len(W) == 3 else 4
    m_s = X.sum(axis=2) / 3.0
    avg = m_s.mean(axis=1)
    rel_s = (X / W).sum(axis=2) / 3.0
    rel = rel_s.mean(axis=1)
    se_set = np.sqrt(np.sum(Pm["day"] + Pm["iid"] * r)) / 3.0
    se_abs = np.sqrt(np.sum(Pm["day"] + Pm["iid"] * r / n_sets)) / 3.0
    se_rel = np.sqrt(np.sum((Pm["day"] + Pm["iid"] * r / n_sets) / W ** 2)) / 3.0
    cnt_s = (X < 0).sum(axis=2)
    if rule == "현재":
        ok = (cnt_s >= need) & (m_s < 0) & (m_s + Z90 * se_set < 0)
        adopt = ok.all(axis=1) & (avg <= -2)
        cand = ~adopt & ((m_s < 0) & (cnt_s >= need)).all(axis=1)
    elif rule == "abs통합":
        adopt = (avg <= -2) & (avg + Z90 * se_abs < 0) & (m_s < 0).all(axis=1)
        cand = ~adopt & (avg + Z80 * se_abs < 0) & (m_s < 0).all(axis=1)
    elif rule == "rel통합":
        adopt = (avg <= -2) & (rel + Z90 * se_rel < 0) & (rel_s < 0).all(axis=1)
        cand = ~adopt & (rel + Z80 * se_rel < 0) & (rel_s < 0).all(axis=1)
    return adopt.mean(), (adopt | cand).mean()


def v2_draft(mu, Pm, W, a, tau2, n_sets, k, rng, zc, guard):
    """판정 v2 형태 (변화율 통합 + 세트별 R<0 + fold 가드). zc = 후보 기준 정규 분위 (80% → 0.8416)."""
    X, r = draw(mu, Pm, a, tau2, n_sets, k, rng)
    avg = X.sum(axis=2).mean(axis=1) / 3
    rel_s = (X / W).sum(axis=2) / 3; rel = rel_s.mean(axis=1)
    vf = Pm["day"] + Pm["iid"] * r / n_sets
    se_rel = np.sqrt(np.sum(vf / W ** 2)) / 3
    ok = (rel_s < 0).all(axis=1)
    if guard:                                          # fold별 (세트 평균) ΔW 90% 하한 > 0 인 fold 있으면 불가
        Xa = X.mean(axis=1)
        ok &= ~((Xa - 1.6449 * np.sqrt(vf)) > 0).any(axis=1)
    adopt = ok & (avg <= -2) & (rel + 1.6449 * se_rel < 0)
    cand = ok & (rel + zc * se_rel < 0)
    return adopt.mean(), (adopt | cand).mean()


DESIGNS = [  # (이름, 단위, 세트수, 시드수, 규칙)
    ("현재 (2세트×3시드, 3fold)", 3, 2, 3, "현재"),
    ("① S3·S4 추가: 4세트 모두 충족", 3, 4, 3, "현재"),
    ("① S3·S4 추가: 4세트 평균 통합", 3, 4, 3, "abs통합"),
    ("② 세트당 5시드 (현재 규칙)", 3, 2, 5, "현재"),
    ("③ 반년 6fold (4/6 감소)", 6, 2, 3, "현재"),
    ("④ 날짜 통합 (2세트 평균)", 3, 2, 3, "abs통합"),
    ("⑤ 변화율 통합 (2세트 평균)", 3, 2, 3, "rel통합"),
    ("②+⑤", 3, 2, 5, "rel통합"),
    ("①+⑤", 3, 4, 3, "rel통합"),
]
MUS = [0.5, 0.0, -0.5, -1.0, -2.0]


def power(out: str | None) -> None:
    from scipy.stats import norm
    pd.set_option("display.width", 250)
    # 1) 판정 설계 비교 (rng 2026)
    rng = np.random.default_rng(2026)
    rows = []
    for pname, names in PROFILES.items():
        P3, tau3, W3 = params(names, 3)
        P6, tau6, W6 = params(names, 6)
        for akind in ("비례", "균등", "fold3 집중"):
            for het in (False, True):
                if het and akind != "비례":
                    continue
                for dname, unit, ns, k, rule in DESIGNS:
                    Pm, W, tau = (P3, W3, tau3) if unit == 3 else (P6, W6, tau6)
                    a = alloc(akind, W)
                    r = {"프로파일": pname, "배분": akind + (" +이질성" if het else ""), "설계": dname}
                    for mu in MUS:
                        ad, ca = run(mu, Pm, W, a, tau if het else 0.0, ns, k, rule, rng)
                        r[f"채택@{mu:+g}"] = ad
                        r[f"후보이상@{mu:+g}"] = ca
                    rr = VMED[k] / VMED[3]
                    r["SD(abs)"] = np.sqrt(np.sum(Pm["day"] + Pm["seed"] * rr / ns)) / 3
                    # 변화율 통계의 SD를 백만원 환산 (비례 배분: 효과 1백만원 = 1/mean(W) 변화율)
                    r["SD(rel, 백만원 환산)"] = np.sqrt(np.sum((Pm["day"] + Pm["seed"] * rr / ns) / W ** 2)) / 3 * \
                        (W.sum() / 3) if unit == 3 else np.nan
                    rows.append(r)
    t2 = pd.DataFrame(rows)
    cols = ["설계", "SD(abs)", "SD(rel, 백만원 환산)"] + [f"채택@{m:+g}" for m in (0.0, -1.0, -2.0)] + \
           [f"후보이상@{m:+g}" for m in MUS]
    for (p, a), g in t2.groupby(["프로파일", "배분"], sort=False):
        print(f"\n=== {p} / 배분 {a} ===")
        print(g[cols].round(3).to_string(index=False))

    # 2) 판정 v2 변형 비교 (rng 7): 후보 기준 70·75·80% 상한, fold 가드 유무. 승인된 v2 = 80% + 가드
    rng = np.random.default_rng(7)
    rows = []
    for pname, names in PROFILES.items():
        P3, tau3, W3 = params(names, 3)
        for akind, het in (("비례", False), ("비례", True), ("균등", False), ("fold3 집중", False)):
            a = alloc(akind, W3)
            for q in (0.70, 0.75, 0.80):
                for guard in (False, True):
                    r = {"프로파일": pname, "배분": akind + (" +이질성" if het else ""),
                         "후보 기준": f"{int(q*100)}% 상한<0", "fold 가드": guard}
                    for mu in MUS:
                        ad, ca = v2_draft(mu, P3, W3, a, tau3 if het else 0.0, 2, 3, rng, norm.ppf(q), guard)
                        r[f"후보이상@{mu:+g}"] = ca
                        if mu in (-1.0, -2.0, 0.0):
                            r[f"채택@{mu:+g}"] = ad
                    rows.append(r)
    t3 = pd.DataFrame(rows)
    for (p, a), g in t3.groupby(["프로파일", "배분"], sort=False):
        print(f"\n=== {p} / {a} ===")
        print(g.drop(columns=["프로파일", "배분"]).round(3).to_string(index=False))

    # 3) 같은 오탐률(현재 규칙의 μ=0 후보 이상 확률)에서의 검출 확률: 평균 통계 기준 해석식 (비례 배분, τ=0)
    print("\n=== 같은 오탐률에서 검출 확률 (해석식, 비례 배분, τ=0) ===")
    for pname in PROFILES:
        g = t2[(t2.프로파일 == pname) & (t2.배분 == "비례")].set_index("설계")
        fa = g.loc["현재 (2세트×3시드, 3fold)", "후보이상@+0"]; z = norm.ppf(1 - fa)
        o = []
        for d in g.index:
            sd = g.loc[d, "SD(rel, 백만원 환산)"] if "⑤" in d else g.loc[d, "SD(abs)"]
            o.append({"설계": d, "SD": sd, **{f"@{m}": norm.cdf(m / sd - z) for m in (0.5, 1, 2)}})
        print(f"[{pname}] 오탐률 {fa:.3f}\n" + pd.DataFrame(o).round(3).to_string(index=False))
    if out:
        t2.to_csv(f"{out}/judge_designs.csv", index=False, encoding="utf-8-sig")
        t3.to_csv(f"{out}/judge_v2_variants.csv", index=False, encoding="utf-8-sig")
        print(f"저장: {out}/judge_designs.csv, {out}/judge_v2_variants.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["cache", "components", "power", "all"])
    ap.add_argument("--out", default=None, help="표 CSV 저장 폴더 (기본: 저장 안 함)")
    a = ap.parse_args()
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    exist = [os.path.exists(cache_path(f)) for f in FOLDS]
    if a.step in ("cache", "all"):
        if all(exist):
            print("캐시가 이미 있음 → 덮어쓰지 않고 그대로 사용:", ", ".join(cache_path(f) for f in FOLDS))
        elif any(exist):
            sys.exit("[중단] 캐시 일부만 있음 → 확인 필요: " + ", ".join(cache_path(f) for f, e in zip(FOLDS, exist) if e))
        else:
            build_cache()
    elif not all(exist):
        sys.exit("[중단] 캐시 없음 → 먼저 python src/diag_judge_power.py cache")
    load_cache()
    check_cache_log()
    if a.step in ("components", "all"):
        components(a.out)
    if a.step in ("power", "all"):
        power(a.out)


if __name__ == "__main__":
    main()
