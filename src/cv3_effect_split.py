"""효과 분리 표 시드 세트 재확인 (기술 통계, 판정 없음): baseline A + 참조 구성 → E4 + 참조 구성 → E4 + mirror.

    python src/cv3_effect_split.py --check        # 저장 예측 확인 + E4 참조 구성 W + E4 mirror 로그 일치 (학습 없음)
    python src/cv3_effect_split.py --estimate     # A 시드 42 fold1 재현 + S1·S2 학습 시간 추정 (S1·S2 학습 안 함)
    python src/cv3_effect_split.py                # 사전 확인(전원, A 재현, 추정 ≤ 180분) → A S1·S2 학습 → 보고
    python src/cv3_effect_split.py --resume       # 중단된 실행 이어서 (사전 확인은 다시 함)
    python src/cv3_effect_split.py --report-only  # 저장된 예측으로 보고만

단계 (STORY 3장 "효과 분리" 표와 같은 정의, 단일 시드 42 → 시드 세트 S1·S2):
  baseline A + 참조 구성: cv3.baseline_fold와 같은 계산(baseline.py 피처·L2·직전 2년, round 10·17 예측 평균),
      시드만 params seed로 바꿈. 앙상블 = 발전소별 시드 3개 중앙값 (cv3_seedsets.ensemble).
  E4 + 참조 구성: 저장된 cv3_seedpred_E4_<세트>_<fold> 앙상블을 sites.csv current_group(A→G1, B→G2)으로 합침 (학습 없음).
  E4 + mirror: 같은 앙상블을 mirror로 합침. 로그 cv3seed:E4:<세트>:<fold>와 1원 이내인지 확인.
  예측 몫 = (A 참조 − E4 참조) ÷ (A 참조 − E4 mirror), 구성 몫 = (E4 참조 − E4 mirror) ÷ 같은 분모 (세트별 3 fold 평균 W).
  구성 효과 구간: 두 세트 평균 일별 (E4 참조 − E4 mirror), fold별 층화 날짜 복원추출 1000회, rng 시드 42, 5~95 백분위
      (rejudge_tiers.v2_stats와 같은 순서: fold1 → fold3, fold마다 rng 하나로 뽑음).
A 재현 확인: 시드 42 fold1 = 로그 cv3:A:current:fold1·cv3:A:mirror:fold1 (0.5원 미만). params seed 경로가 기본 시드와 같은지도 함께 확인.
학습 시간 추정: A 시드 42 fold1의 피처·학습 시간을 학습 행 수에 비례해 fold2·3과 시드 6개로 늘림. 180분을 넘으면 학습 안 함.
저장 (덮어쓰지 않음, 행 추가만):
  data/processed/cv3_seedpred_A_<세트>_<fold>.parquet [site_id, ts, energy, kwh_<시드>...]
  outputs/effect_split_fold_times.csv, outputs/effect_split_seedsets.csv (표)
  experiment_log.csv  cv3seed:A:<세트>:<fold>:current, memo:효과 분리 시드 세트 (이미 있으면 추가 안 함)
"""
from __future__ import annotations
import argparse, csv, datetime, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle
from validate import OUTD, aggregate, load_baseline_module, log_experiment
from cv3 import FOLDS
from cv3_seedsets import SETS, FOLD_NAMES, fmt, ensemble, load_saved, daily_W, pred_path
from cv3_blend_seedsets import on_ac_power, power_str

RUN_SETS = ["S1", "S2"]
M = 1e6
N_BOOT, BOOT_SEED = 1000, 42
TOL_LOG = 1.0                                        # 원. E4 mirror 재계산 vs 로그
REPRO = {"current": "cv3:A:current:fold1", "mirror": "cv3:A:mirror:fold1"}
LIMIT_MIN = 180.0
TIMES = f"{OUTD}/effect_split_fold_times.csv"
TABLE = f"{OUTD}/effect_split_seedsets.csv"
MEMO = "memo:효과 분리 시드 세트"
SINGLE = {"A 참조": 136.617, "E4 참조": 123.948, "E4 mirror": 122.421}   # STORY 3장 단일 시드 42 3구간 평균 (참고)


def append_csv(path: str, row: dict) -> None:
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def comps(sites: pd.DataFrame) -> dict:
    return {"current": sites.set_index("site_id").current_group.map({"A": "G1", "B": "G2"}),
            "mirror": pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group}


def a_fold(bl, sites, gen_raw, fa, fb, start, end, seeds) -> tuple[pd.DataFrame, dict]:
    """cv3.baseline_fold와 같은 계산, 시드별 열 [site_id, ts, energy, kwh_<시드>...]. 피처는 round마다 한 번만 만든다."""
    s = sites[["site_id", "current_group", "capacity_kw", "lat", "lon", "wa_station", "wb_station"]]
    tr = gen_raw[(gen_raw.ts >= start - pd.DateOffset(years=2)) & (gen_raw.ts < start)]
    va = gen_raw[(gen_raw.ts >= start) & (gen_raw.ts <= end)].reset_index(drop=True)
    preds = {sd: [] for sd in seeds}
    t = {"feat_sec": 0.0, "fit_sec": 0.0, "train_rows": 0}
    for r in P.ROUNDS:
        t0 = time.time()
        d = bl.features(tr, s, fa, fb, None, r)
        d = d[d.elev > 0]
        y = (d.energy / d.cap).clip(0, 1.2).astype("float32")
        X = d[bl.FEATS].astype("float32")
        v = bl.features(va, s, fa, fb, None, r)
        Xv, day, cap = v[bl.FEATS].astype("float32"), v.elev.to_numpy() > 0, v.cap.to_numpy()
        t["feat_sec"] += time.time() - t0
        t["train_rows"] = len(X)
        for sd in seeds:
            t0 = time.time()
            m = P.fit(X, y, objective="regression", params={"seed": sd})
            p = np.where(day, m.predict(Xv), 0.0)
            preds[sd].append(np.clip(p, 0, None) * cap)
            t["fit_sec"] += time.time() - t0
        del d, X, y, v, Xv
    out = va[["site_id", "ts", "energy"]].copy()
    for sd in seeds:
        out[f"kwh_{sd}"] = np.mean(preds[sd], axis=0)
    return out, t


def train_rows(sites, gen_raw, start) -> int:
    """A 학습 행 수 (직전 2년, 태양고도 > 0). 학습 시간 추정용."""
    bl = load_baseline_module()
    tr = gen_raw[(gen_raw.ts >= start - pd.DateOffset(years=2)) & (gen_raw.ts < start)]
    ll = sites.set_index("site_id")[["lat", "lon"]].loc[tr.site_id]
    elev, _, _ = bl.solar(pd.DatetimeIndex(tr.ts), ll.lat.to_numpy(), ll.lon.to_numpy())
    return int((elev > 0).sum())


def load_data():
    bl = load_baseline_module()
    gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
    gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
    fa = pd.read_parquet(f"{P.RAW}/train/forecast_wa.parquet", columns=["wa_station", "round", "ts"] + bl.WA_COLS)
    fb = pd.read_parquet(f"{P.RAW}/train/forecast_wb.parquet", columns=["wb_station", "round", "ts"] + bl.WB_COLS)
    return bl, gen_raw, fa, fb


def precheck(sites, smp_df, C, data) -> float:
    """A 시드 42 fold1 재현 (params seed 경로) + S1·S2 학습 시간 추정(분). 재현이 다르면 종료."""
    bl, gen_raw, fa, fb = data
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    name, start, end = FOLDS[0]
    tf = time.time()
    va, t = a_fold(bl, sites, gen_raw, fa, fb, start, end, [42])
    pv = va.rename(columns={"kwh_42": "kwh"})
    for cname, exp in REPRO.items():
        W = settle(aggregate(pv, C[cname]), smp_df)["W"]
        ref = float(log.loc[log.experiment == exp, "val_W"].iloc[-1])
        d = W - ref
        print(f"  A 시드 42 {name} {cname} 재현: 재실행 {W / M:.6f}M | 로그 {ref / M:.6f}M | 차이 {d:+,.3f}원", flush=True)
        if abs(d) >= 0.5:
            sys.exit(f"[시작 안 함] A 시드 42 fold1 재현 실패 ({cname}, 차이 {d:+,.3f}원)")
    print(f"  재현 학습 {fmt(time.time() - tf)} (피처 {t['feat_sec']:.1f}초, 학습·예측 {t['fit_sec']:.1f}초 = 2 round × 시드 1개, "
          f"학습 행 {t['train_rows']:,}, {power_str()})", flush=True)
    n_seeds = sum(len(SETS[s]) for s in RUN_SETS)
    est = 0.0
    for fname, fstart, _ in FOLDS:
        if all(os.path.exists(pred_path("A", s, fname)) for s in RUN_SETS):
            continue
        k = train_rows(sites, gen_raw, fstart) / t["train_rows"]
        sec = t["feat_sec"] * k + t["fit_sec"] * k * n_seeds
        est += sec
        print(f"  추정 {fname}: 학습 행 비율 {k:.2f} → {fmt(sec)} (시드 {n_seeds}개)", flush=True)
    print(f"  S1·S2 학습 예상 합계 {fmt(est)} (한도 {LIMIT_MIN:.0f}분)", flush=True)
    return est / 60


def train(sites, smp_df, C, data, resume: bool) -> None:
    exist = [p for s in RUN_SETS for f in FOLD_NAMES if os.path.exists(p := pred_path("A", s, f))]
    if exist and not resume:
        sys.exit(f"이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {exist}")
    bl, gen_raw, fa, fb = data
    t0 = time.time()
    for name, start, end in FOLDS:
        todo = [s for s in RUN_SETS if not os.path.exists(pred_path("A", s, name))]
        if not todo:
            print(f"  {name}: 저장본 사용", flush=True)
            continue
        seeds = [sd for s in todo for sd in SETS[s]]
        tf, p0 = time.time(), power_str()
        va, t = a_fold(bl, sites, gen_raw, fa, fb, start, end, seeds)
        for s in todo:
            va[["site_id", "ts", "energy"] + [f"kwh_{sd}" for sd in SETS[s]]].to_parquet(pred_path("A", s, name), index=False)
        sec, p1 = time.time() - tf, power_str()
        append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "fold": name,
                           "sets": "·".join(todo), "seeds": len(seeds), "train_rows": t["train_rows"],
                           "feat_sec": round(t["feat_sec"], 1), "fit_sec": round(t["fit_sec"], 1),
                           "seconds": round(sec, 1), "duration": fmt(sec), "power_start": p0, "power_end": p1})
        print(f"  {name} {'·'.join(todo)} 학습·저장 {fmt(sec)} (학습 행 {t['train_rows']:,}, 전원 {p0}→{p1}) "
              f"| 누적 {fmt(time.time() - t0)}", flush=True)
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    for s in RUN_SETS:
        rows = []
        for name in FOLD_NAMES:
            r = settle(aggregate(ensemble(load_saved("A", s, name), SETS[s]), C["current"]), smp_df)
            rows.append((f"cv3seed:A:{s}:{name}:current",
                         f"3구간 {name} | A(baseline 설정, cv3.baseline_fold) 시드세트 {s} {SETS[s]} 중앙값 앙상블 | 구성 current",
                         r["S"], r["W"], r["R"], r["AE"]))
        logged = log.experiment.isin([row[0] for row in rows])
        if logged.any():
            if int(logged.sum()) != len(rows):
                sys.exit(f"[중단] A {s} 로그 행이 일부만 있음 → 확인 필요")
            print(f"  A {s} 로그 행은 이미 있음 → 추가 안 함", flush=True)
        else:
            log_experiment(rows)
            print(f"  A {s} 로그 행 {len(rows)}개 추가", flush=True)


def e4_check(sites, smp, smp_df, C) -> tuple[dict, dict]:
    """E4 참조 구성·mirror fold W와 일별 W. mirror는 로그 cv3seed:E4:<세트>:<fold>와 1원 이내인지 확인."""
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    W, D = {}, {}
    for s in RUN_SETS:
        for f in FOLD_NAMES:
            va = load_saved("E4", s, f)
            pv = ensemble(va, SETS[s])
            for cname in ("current", "mirror"):
                W[("E4", cname, s, f)] = settle(aggregate(pv, C[cname]), smp_df)["W"]
                D[("E4", cname, s, f)] = daily_W(pv, C[cname], smp)
                assert abs(D[("E4", cname, s, f)].sum() - W[("E4", cname, s, f)]) < 1.0, "일 단위 합계 ≠ fold W"
            ref = float(log.loc[log.experiment == f"cv3seed:E4:{s}:{f}", "val_W"].iloc[-1])
            d = W[("E4", "mirror", s, f)] - ref
            print(f"  E4 {s} {f}: 저장 예측 {len(va):,}행, 시드 열 {[c for c in va.columns if c.startswith('kwh_')]} | "
                  f"참조 구성 W {W[('E4', 'current', s, f)] / M:.3f}M | mirror W {W[('E4', 'mirror', s, f)] / M:.6f}M, "
                  f"로그 {ref / M:.6f}M, 차이 {d:+.3f}원", flush=True)
            if abs(d) >= TOL_LOG:
                sys.exit(f"[중단] E4 mirror 재계산 W가 로그와 다름 ({s} {f}, 차이 {d:+,.3f}원)")
    return W, D


def report(sites, smp, smp_df, C, save_memo: bool) -> None:
    pd.set_option("display.width", 250)
    W, D = e4_check(sites, smp, smp_df, C)
    for s in RUN_SETS:
        for f in FOLD_NAMES:
            W[("A", "current", s, f)] = settle(aggregate(ensemble(load_saved("A", s, f), SETS[s]), C["current"]),
                                               smp_df)["W"]
    stages = [("A 참조", "A", "current"), ("E4 참조", "E4", "current"), ("E4 mirror", "E4", "mirror")]
    rows = []
    for s in RUN_SETS + ["평균"]:
        sets = RUN_SETS if s == "평균" else [s]
        for f in FOLD_NAMES + ["3 fold 평균"]:
            folds = FOLD_NAMES if f == "3 fold 평균" else [f]
            v = {lab: np.mean([W[(m, c, ss, ff)] for ss in sets for ff in folds]) / M for lab, m, c in stages}
            total = v["A 참조"] - v["E4 mirror"]
            rows.append({"세트": "S1·S2 평균" if s == "평균" else s, "fold": f, **v,
                         "예측 효과": v["E4 참조"] - v["A 참조"], "구성 효과": v["E4 mirror"] - v["E4 참조"],
                         "예측 몫(%)": (v["A 참조"] - v["E4 참조"]) / total * 100,
                         "구성 몫(%)": (v["E4 참조"] - v["E4 mirror"]) / total * 100})
    t = pd.DataFrame(rows)
    t.to_csv(TABLE, index=False, encoding="utf-8-sig")
    print("\n=== 세 단계 W (백만 원, 로컬 W) · 효과 = 직전 단계 대비 ΔW · 몫 = 전체 감소(A 참조 − E4 mirror) 대비 ===\n"
          + t.round(3).to_string(index=False))
    print(f"\n참고 단일 시드 42 3 fold 평균 (STORY 3장): " + ", ".join(f"{k} {v:.3f}" for k, v in SINGLE.items()))

    # 구성 효과 (E4 참조 − E4 mirror): 두 세트 평균 일별 ΔW, fold별 층화 날짜 부트스트랩
    rng = np.random.default_rng(BOOT_SEED)
    reps = np.zeros(N_BOOT)
    brow = []
    for f in FOLD_NAMES:
        dd = [D[("E4", "current", s, f)] - D[("E4", "mirror", s, f)] for s in RUN_SETS]
        assert all(x.index.equals(dd[0].index) for x in dd)
        x = np.mean([v.to_numpy() for v in dd], axis=0) / M
        fr = x[rng.integers(0, len(x), size=(N_BOOT, len(x)))].sum(axis=1)
        reps += fr / len(FOLD_NAMES)
        lo, hi = np.percentile(fr, [5, 95])
        brow.append({"fold": f, "날짜 수": len(x), "구성 효과": x.sum(), "90% 하한": lo, "90% 상한": hi})
    lo, hi = np.percentile(reps, [5, 95])
    mean_eff = float(np.mean([b["구성 효과"] for b in brow]))
    brow.append({"fold": "3 fold 평균", "날짜 수": sum(b["날짜 수"] for b in brow), "구성 효과": mean_eff,
                 "90% 하한": lo, "90% 상한": hi})
    b = pd.DataFrame(brow)
    print("\n=== 구성 효과 E4 참조 − E4 mirror (백만 원, 양수 = mirror가 W 작음), S1·S2 평균 일별 ΔW, "
          f"fold별 층화 날짜 부트스트랩 {N_BOOT}회 시드 {BOOT_SEED} ===\n" + b.round(3).to_string(index=False))

    if save_memo:
        log = pd.read_csv(f"{OUTD}/experiment_log.csv")
        if (log.experiment == MEMO).any():
            print(f"\n'{MEMO}' 로그 행은 이미 있음 → 추가 안 함")
            return
        a = t[t.fold == "3 fold 평균"].set_index("세트")
        part = "; ".join(f"{s} A 참조 {a.loc[s, 'A 참조']:.3f} → E4 참조 {a.loc[s, 'E4 참조']:.3f} → E4 mirror "
                         f"{a.loc[s, 'E4 mirror']:.3f} (예측 몫 {a.loc[s, '예측 몫(%)']:.1f}%, 구성 몫 {a.loc[s, '구성 몫(%)']:.1f}%)"
                         for s in ["S1", "S2", "S1·S2 평균"])
        text = (f"효과 분리 표 시드 세트 재확인 (기술 통계, 판정 없음, src/cv3_effect_split.py): 3 fold 평균 W(백만 원) {part}. "
                f"구성 효과(E4 참조 − E4 mirror, 두 세트 평균 일별 ΔW, fold별 층화 날짜 부트스트랩 {N_BOOT}회 시드 {BOOT_SEED}) "
                f"3 fold 평균 {mean_eff:+.3f}M, 90% 구간 [{lo:+.3f}, {hi:+.3f}]; fold별 "
                + ", ".join(f"{r['fold']} {r['구성 효과']:+.3f} [{r['90% 하한']:+.3f}, {r['90% 상한']:+.3f}]" for r in brow[:-1])
                + ". A = cv3 baseline 설정(직전 2년 학습, 공식 baseline과 다름), 시드 세트 S1·S2 발전소별 시드 중앙값, "
                  "행 cv3seed:A:<세트>:<fold>:current. E4는 저장 예측 재사용(학습 없음). 보고서 outputs/report_effect_split_20261024.md.")
        log_experiment([(MEMO, text, "NA", "NA", "NA", "NA")])
        print(f"\n'{MEMO}' 로그 행 추가")


def check_saved() -> None:
    for c in ("E4", "A"):
        for s in RUN_SETS:
            for f in FOLD_NAMES:
                p = pred_path(c, s, f)
                if os.path.exists(p):
                    cols = list(pd.read_parquet(p).columns)
                    ok = cols == ["site_id", "ts", "energy"] + [f"kwh_{sd}" for sd in SETS[s]]
                    print(f"  {os.path.basename(p)}: 있음, 열 {'예상과 같음' if ok else '예상과 다름 ' + str(cols)}", flush=True)
                else:
                    print(f"  {os.path.basename(p)}: 없음", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="저장 예측 확인 + E4 두 구성 W (학습 없음)")
    g.add_argument("--estimate", action="store_true", help="A 시드 42 fold1 재현 + 학습 시간 추정 (S1·S2 학습 안 함)")
    g.add_argument("--report-only", action="store_true")
    g.add_argument("--resume", action="store_true", help="저장된 fold는 읽어서 쓰고 남은 fold만 학습")
    a = ap.parse_args()
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    C = comps(sites)
    if a.check:
        check_saved()
        e4_check(sites, smp, smp_df, C)
        return
    if a.report_only:
        report(sites, smp, smp_df, C, save_memo=False)
        return
    if on_ac_power() is not True:
        sys.exit(f"[시작 안 함] 전원 상태: {power_str()} → 전원을 연결하고 다시 실행")
    print(f"사전 확인: 전원 ({power_str()})", flush=True)
    data = load_data()
    est = precheck(sites, smp_df, C, data)
    if a.estimate:
        return
    if est > LIMIT_MIN:
        sys.exit(f"[시작 안 함] 예상 학습 시간 {est:.0f}분 > 한도 {LIMIT_MIN:.0f}분")
    train(sites, smp_df, C, data, a.resume)
    report(sites, smp, smp_df, C, save_memo=True)


if __name__ == "__main__":
    main()
