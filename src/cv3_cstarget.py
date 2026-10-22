"""청천 기준 비율 목표 실험: E4의 학습 목표만 이용률 → 청천 기준 비율. 시드 세트 S1·S2, 3구간, mirror.

    python src/cv3_seedsets.py                  # 선행: 기준 E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet)
    python src/cv3_cstarget.py                  # 사전 확인 → 학습 → 보고
    python src/cv3_cstarget.py --resume         # 중단된 실행 이어서 (사전 확인은 다시 함)
    python src/cv3_cstarget.py --report-only    # 저장된 예측으로 보고만

사양 (2026-10-23 실행 전 고정, experiment_log "memo:청천 기준 목표 사양"):
  cfg "target": "cs" (pipeline.train_predict). 키가 없으면 기존 이용률 목표 → E4·train_final 경로는 그대로.
  분모 d = max(ghi_cs / 1000, 0.05). ghi_cs = Haurwitz 청천일사량(W/m², 1시간 평균), 태양 위치만으로 계산 → 언제든 사용 가능
      (원천 종류 solar_calc, E4 피처에 이미 있음).
  학습 목표 r = y / d를 0~3으로 자름 (y = 0~1.2로 자른 기존 이용률 목표). 학습 가중치 = 기존(train SMP × k × 설비용량) × d
      → d·|r̂ − r| = |ŷ − y|라 가중 L1이 이용률 L1과 같은 손실 (r을 3에서 자른 행 제외). 목표 공간만 바뀜.
  예측 ŷ = r̂ × d를 0~1.2로 자름, 태양고도 ≤ 0이면 0 (기존과 같음).
  피처(E4 84개)·하이퍼파라미터·가중치 종류·학습 행·구성(mirror)·시드는 E4와 같음. 새 피처 없음 → 누출·원천 종류 등록 변화 없음.
사전 확인 (학습할 fold가 남았을 때, 하나라도 다르면 학습 안 함):
  (a) 사양 메모가 실험 로그에 있음  (b) 전원 연결  (c) 자체 테스트(selftest.py) 전체 일치
  (d) E4 시드 42 fold1 재현 = 로그 cv3:E4:mirror:fold1 (57.140587M) → 목표 옵션을 넣은 뒤에도 기본 경로가 같은지 확인
기준: 저장된 E4 S1·S2 예측 그대로 (재학습 없음, 로그 cv3seed:E4:<세트>:<fold>와 1원 이내 확인). 후보 − E4를 같은 시드 세트끼리 비교.
저장 (덮어쓰지 않음, 행 추가만):
  data/processed/cv3_seedpred_E4cstgt_<세트>_<fold>.parquet [site_id, ts, energy, kwh_<시드>...]
  outputs/cstarget_fold_times.csv, outputs/cstarget_target_stats.csv (fold별 분모·자르기 비율), outputs/cstarget_status.txt
  experiment_log.csv  cv3cstgt:<세트>:<fold>, memo:청천 기준 목표 판정 (이미 있으면 추가 안 함)

판정: 판정 v2 (CLAUDE.md, rejudge_tiers.tier_v2). 판정 상한 [CAP]에 따라 최고 판정은 리더보드 후보. 운영 모델 E4 유지.
참고 출력 (판정에 안 씀):
  시간대별 ΔW: ts의 시(우측닫힘 1시간, k=3 = 11~15시와 같은 표기) 06~09 / 10~15 / 16~19 / 그 밖.
  예측 이용률 구간별 잔차 중앙값 %: 예측 이용률 = 묶음 예측 ÷ 그 시각 묶음 가동 설비용량(예측 행이 있는 발전소 합).
      구간(0.6~0.7 / 0.7~0.8 / 0.8 이상 / 0.6 이상 전체)은 E4(기준) 예측으로 정해 두 모델을 같은 행에서 비교.
      잔차 = 실적 − 예측의 가동 설비용량 대비 %, SMP·k 가중 중앙값 (report_newvars_20261022 e)와 같은 정의).
  학습 목표 분모가 0.05에 걸린 행·r을 3에서 자른 행 비율, 예측을 1.2에서 자른 행 수, 학습 시간.
"""
from __future__ import annotations
import argparse, csv, datetime, os, subprocess, sys, time, traceback
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle, k_of, PENALTY_RATE
from validate import OUTD, aggregate, log_experiment
from cv3 import FOLDS, E4, model_fold
from cv3_seedsets import SETS, FOLD_NAMES, fmt, ensemble, load_saved, daily_W, run_fold, pred_path as seed_pred_path
from cv3_blend_seedsets import on_ac_power, power_str
from cv3_weekend import wmedian
from rejudge_tiers import v2_stats, tier_v2, check_log

TAG = "E4cstgt"
CFG = {**E4, "target": "cs"}
RUN_SETS = ["S1", "S2"]
M = 1e6
CAP = "리더보드 후보"                                 # 판정 상한 메모 (CLAUDE.md [CAP])
SPEC_MEMO = "memo:청천 기준 목표 사양"                # 실행 전 고정한 사양·판정 규칙 (experiment_log)
MEMO_JUDGE = "memo:청천 기준 목표 판정"
REPRO_LOG, REPRO_REF_M = "cv3:E4:mirror:fold1", 57.140587
TIMES = f"{OUTD}/cstarget_fold_times.csv"
TSTATS = f"{OUTD}/cstarget_target_stats.csv"
STATUS = f"{OUTD}/cstarget_status.txt"
BANDS = [("06~09시", range(6, 10)), ("10~15시", range(10, 16)), ("16~19시", range(16, 20))]
UBINS = [("0.6~0.7", 0.6, 0.7), ("0.7~0.8", 0.7, 0.8), ("0.8 이상", 0.8, np.inf), ("0.6 이상 전체", 0.6, np.inf)]
LAST = ["시작 전"]                                    # 마지막으로 끝난 단계


def pred_path(s: str, fold: str) -> str:
    return seed_pred_path(TAG, s, fold)


def done(stage: str) -> None:
    LAST[0] = stage
    print(f"[단계 완료] {stage}", flush=True)


def status(msg: str) -> None:
    with open(STATUS, "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} | {msg} | 마지막으로 끝난 단계: {LAST[0]}\n")


def append_csv(path: str, row: dict) -> None:
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def spec_fixed() -> bool:
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    t = log.loc[log.experiment == SPEC_MEMO, "change"]
    return bool(len(t)) and "ghi_cs" in t.iloc[-1] and "판정 v2" in t.iloc[-1]


def check_cfg() -> None:
    """목표만 바뀌었는지: 피처 목록이 E4와 같고 분모 열 ghi_cs가 피처(누출 검사 범위) 안에 있음."""
    f, f4 = P.feats_for(CFG), P.feats_for(E4)
    if f != f4 or "ghi_cs" not in f:
        sys.exit(f"[시작 안 함] 피처가 E4와 다르거나 ghi_cs 없음 (후보 {len(f)}개, E4 {len(f4)}개)")
    print(f"청천 기준 목표 실험: 피처 {len(f)}개 (E4와 같음), cfg 차이 = target: cs", flush=True)


def precheck(F, gen_raw, smp, smp_df, mirror, log, skip_selftest: bool) -> None:
    """(c) 자체 테스트 전체 일치, (d) E4 시드 42 fold1 재현. 하나라도 다르면 종료 (학습 안 함)."""
    if skip_selftest:
        print("  (자체 테스트는 --skip-selftest로 건너뜀)", flush=True)
    else:
        print("  자체 테스트 실행 (src/selftest.py)", flush=True)
        r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "selftest.py")],
                           cwd=P.ROOT)
        if r.returncode != 0:
            sys.exit(f"[시작 안 함] 자체 테스트 불일치 (종료 코드 {r.returncode})")
        done("사전 확인: 자체 테스트 전체 일치")
    name, start, end = FOLDS[0]
    tf = time.time()
    va = model_fold(E4, F, gen_raw, start, end, smp)          # LGB_PARAMS 기본 시드 42 (cv3.py와 같은 경로)
    W = settle(aggregate(va, mirror), smp_df)["W"]
    ref = float(log.loc[log.experiment == REPRO_LOG, "val_W"].iloc[-1])
    d = W - ref
    print(f"  E4 시드 42 {name} 재현: 재실행 {W / M:.6f}M | 로그 {ref / M:.6f}M | 차이 {d:+,.3f}원 "
          f"({fmt(time.time() - tf)}, {power_str()})", flush=True)
    if abs(d) >= 0.5 or round(ref / M, 6) != REPRO_REF_M:
        sys.exit(f"[시작 안 함] E4 시드 42 fold1 재현 실패 (차이 {d:+,.3f}원)")
    done(f"사전 확인: E4 시드 42 fold1 재현 {W / M:.6f}M, 차이 {d:+.3f}원")


def target_stats(F, smp, name: str, start) -> None:
    """(참고) fold 학습 행에서 분모가 0.05에 걸린 비율, r을 3에서 자른 비율 (행 수 %, 학습 가중치 %)."""
    if os.path.exists(TSTATS) and (pd.read_csv(TSTATS).fold == name).any():
        return
    ts = F[17].ts
    x = F[17][((ts < start) & ~F[17].exclude).to_numpy()]
    d = P.cs_denom(x)
    r = x.y.to_numpy() / d
    w = P.train_weights(x, CFG, smp) * d                       # 이 실험의 학습 가중치
    floor = x.ghi_cs.to_numpy() / 1000.0 < P.CS_FLOOR
    clip = r > P.CS_RATIO_MAX
    row = {"fold": name, "train_rows": len(x),
           "floor_rows_pct": round(floor.mean() * 100, 3), "floor_weight_pct": round(w[floor].sum() / w.sum() * 100, 3),
           "clip3_rows_pct": round(clip.mean() * 100, 3), "clip3_weight_pct": round(w[clip].sum() / w.sum() * 100, 3),
           "r_median": round(float(np.median(np.minimum(r, P.CS_RATIO_MAX))), 4),
           "r_p99": round(float(np.percentile(np.minimum(r, P.CS_RATIO_MAX), 99)), 4)}
    append_csv(TSTATS, row)
    print(f"  {name} 학습 목표: " + ", ".join(f"{k} {v}" for k, v in row.items() if k != "fold"), flush=True)


def train(sites, smp, smp_df, mirror, resume: bool, skip_selftest: bool) -> None:
    exist = [p for s in RUN_SETS for f in FOLD_NAMES if os.path.exists(p := pred_path(s, f))]
    if exist and not resume:
        sys.exit(f"이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {exist}")
    t0 = time.time()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    todo = [(s, f) for s in RUN_SETS for f in FOLD_NAMES if not os.path.exists(pred_path(s, f))]
    print(f"남은 학습: {len(todo)}개 fold {todo} | {power_str()}", flush=True)
    F = gen_raw = None
    if todo:
        gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
        gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
        gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
        gen["ts"] = gen.ts.dt.as_unit("us")
        F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
        done(f"학습 프레임 준비 {fmt(time.time() - t0)}")
        precheck(F, gen_raw, smp, smp_df, mirror, log, skip_selftest)

    for s in RUN_SETS:
        rows = []
        for name, start, end in FOLDS:
            p = pred_path(s, name)
            if os.path.exists(p):
                va = pd.read_parquet(p)
                va["ts"] = va.ts.dt.as_unit("us")
                how = "저장본 사용"
            else:
                target_stats(F, smp, name, start)
                tf, p0 = time.time(), power_str()
                va = run_fold(CFG, SETS[s], F, gen_raw, start, end, smp)
                va.to_parquet(p, index=False)
                sec, p1 = time.time() - tf, power_str()
                append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "set": s, "fold": name,
                                   "seconds": round(sec, 1), "duration": fmt(sec), "power_start": p0, "power_end": p1})
                how = f"{fmt(sec)}, 전원 {p0}→{p1}"
            r = settle(aggregate(ensemble(va, SETS[s]), mirror), smp_df)
            rb = settle(aggregate(ensemble(load_saved("E4", s, name), SETS[s]), mirror), smp_df)
            rows.append((f"cv3cstgt:{s}:{name}",
                         f"3구간 {name} | 청천 기준 목표(E4 피처·설정 그대로, 목표 r = 이용률 ÷ max(ghi_cs/1000, 0.05), "
                         f"가중치 × 분모) 시드세트 {s} {SETS[s]} | 구성 mirror",
                         r["S"], r["W"], r["R"], r["AE"]))
            print(f"  {s} {name}: W={r['W'] / M:.3f}M (E4 {rb['W'] / M:.3f}M, ΔW {(r['W'] - rb['W']) / M:+.3f}M) ({how})",
                  flush=True)
            done(f"{s} {name} 학습·저장")
        logged = log.experiment.isin([row[0] for row in rows])
        if logged.any():
            if int(logged.sum()) != len(rows):
                sys.exit(f"[중단] {s} 로그 행이 일부만 있음 → 확인 필요")
            print(f"  {s} 로그 행은 이미 있음 → 추가 안 함", flush=True)
        else:
            log_experiment(rows)
        done(f"{s} 로그 기록 (누적 {fmt(time.time() - t0)})")


def group_frame(pv: pd.DataFrame, mirror: pd.Series, cap: pd.Series) -> pd.DataFrame:
    """묶음 [group, ts, actual, forecast, opcap(그 시각 예측 행이 있는 발전소 설비용량 합)]."""
    g = aggregate(pv, mirror)
    op = pv.assign(group=pv.site_id.map(mirror), cap=pv.site_id.map(cap)).groupby(["group", "ts"]).cap.sum()
    return g.join(op.rename("opcap"), on=["group", "ts"])


def band_dW(gb: pd.DataFrame, gc: pd.DataFrame, smp: pd.Series) -> dict:
    """시간대별 ΔW (원, 후보 − E4). 시간대 = ts의 시."""
    wt = PENALTY_RATE * gb.ts.map(smp).to_numpy() * k_of(gb.ts)
    dw = wt * ((gc.forecast - gc.actual).abs().to_numpy() - (gb.forecast - gb.actual).abs().to_numpy())
    h = gb.ts.dt.hour.to_numpy()
    out, rest = {}, np.ones(len(gb), bool)
    for lab, hrs in BANDS:
        m = np.isin(h, list(hrs))
        rest &= ~m
        out[lab] = float(dw[m].sum())
    out["그 밖"] = float(dw[rest].sum())
    out["합계"] = float(dw.sum())
    return out


def util_bins(gb: pd.DataFrame, gc: pd.DataFrame, smp: pd.Series) -> dict:
    """E4 예측 이용률 구간별 (같은 행): 잔차 중앙값 %(E4, 후보), ΔW(원), 행 수, 후보 자체 예측 ≥0.6 행 수."""
    wt = gb.ts.map(smp).to_numpy() * k_of(gb.ts)
    op, a = gb.opcap.to_numpy(), gb.actual.to_numpy()
    fb, fc = gb.forecast.to_numpy(), gc.forecast.to_numpy()
    u = fb / op
    out = {}
    for lab, lo, hi in UBINS:
        m = (u >= lo) & (u < hi)
        out[lab] = {"E4": wmedian((a - fb)[m] / op[m] * 100, wt[m]), "후보": wmedian((a - fc)[m] / op[m] * 100, wt[m]),
                    "ΔW": float((PENALTY_RATE * wt[m] * (np.abs(fc - a)[m] - np.abs(fb - a)[m])).sum()),
                    "행": int(m.sum())}
    out["후보 자체 ≥0.6 행"] = int((fc / op >= 0.6).sum())
    return out


def report(smp, smp_df, mirror, cap, save_memo: bool) -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    W, D, BD, UB, CL = {}, {}, {}, {}, {}
    for s in RUN_SETS:
        for f in FOLD_NAMES:
            raw = {"cand": load_saved(TAG, s, f), "base": load_saved("E4", s, f)}
            pv = {k: ensemble(v, SETS[s]) for k, v in raw.items()}
            assert pv["cand"][["site_id", "ts"]].equals(pv["base"][["site_id", "ts"]]), "후보·E4 행이 다름"
            for kind in ("cand", "base"):
                W[(kind, s, f)] = settle(aggregate(pv[kind], mirror), smp_df)["W"]
                D[(kind, s, f)] = daily_W(pv[kind], mirror, smp)
                assert abs(D[(kind, s, f)].sum() - W[(kind, s, f)]) < 1.0, "일 단위 합계 ≠ fold W"
            gb, gc = group_frame(pv["base"], mirror, cap), group_frame(pv["cand"], mirror, cap)
            BD[(s, f)] = band_dW(gb, gc, smp)
            assert abs(BD[(s, f)]["합계"] - (W[("cand", s, f)] - W[("base", s, f)])) < 1.0, "시간대 합계 ≠ ΔW"
            UB[(s, f)] = util_bins(gb, gc, smp)
            c = raw["cand"].site_id.map(cap).to_numpy()
            CL[(s, f)] = [int((raw["cand"][f"kwh_{sd}"].to_numpy() >= 1.2 * c * (1 - 1e-9)).sum()) for sd in SETS[s]]
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    check_log({k: v for k, v in W.items() if k[0] == "base"},
              {("base", s, f): f"cv3seed:E4:{s}:{f}" for s in RUN_SETS for f in FOLD_NAMES}, log, "기준 E4")
    print("기준 E4 저장 예측의 fold W = 로그 cv3seed:E4 (1원 이내) 확인", flush=True)

    # fold별·세트별 W, ΔW
    dw = {s: {f: W[("cand", s, f)] - W[("base", s, f)] for f in FOLD_NAMES} for s in RUN_SETS}
    dw["평균"] = {f: np.mean([dw[s][f] for s in RUN_SETS]) for f in FOLD_NAMES}
    t = pd.DataFrame([{"세트": s, "fold": f, "E4": W[("base", s, f)] / M, "후보": W[("cand", s, f)] / M,
                       "ΔW": dw[s][f] / M} for s in RUN_SETS for f in FOLD_NAMES])
    print("\n=== fold별 W (백만원), 후보 = 청천 기준 목표 ===\n"
          + t.pivot(index="세트", columns="fold", values=["E4", "후보", "ΔW"]).round(3).to_string())
    for s in RUN_SETS + ["평균"]:
        print(f"  {s}: ΔW " + "/".join(f"{dw[s][f] / M:+.3f}" for f in FOLD_NAMES)
              + f" | 3 fold 평균 {np.mean(list(dw[s].values())) / M:+.3f}")

    # 판정 v2
    st = v2_stats(W, D)
    raw_t = tier_v2(st)
    final = CAP if raw_t == "채택" else raw_t
    pct = 100.0
    ok_set = all(v < 0 for v in st["R_set"].values())
    print("\n=== 판정 v2 (fold별 W 변화율 통합, 두 세트 S1·S2) ===")
    print(f"  A (두 세트 평균 ΔW의 3 fold 평균) = {st['A']:+.3f}M")
    print("  fold별 변화율 r = " + ", ".join(f"{f} {v * pct:+.3f}%" for f, v in st["r"].items())
          + f" | R = {st['R'] * pct:+.3f}%")
    print(f"  R 부트스트랩 80번째 백분위 = {st['R_q80'] * pct:+.3f}%, 95번째 백분위 = {st['R_q95'] * pct:+.3f}%")
    print("  세트별 R: " + ", ".join(f"{s} {v * pct:+.3f}%" for s, v in st["R_set"].items()))
    print("  fold 가드 하한(두 세트 평균 ΔW의 부트스트랩 5번째 백분위, 백만원): "
          + ", ".join(f"{f} {v:+.3f}" for f, v in st["guard_lo"].items())
          + f" → 위반 {'있음' if st['guard'] else '없음'}")
    print("  조건별 충족:")
    print(f"    [J1 채택] A ≤ −2M: {st['A'] <= -2} | R 95번째 < 0: {st['R_q95'] < 0} | R_S1·R_S2 < 0: {ok_set} "
          f"| 가드 위반 없음: {not st['guard']}")
    print(f"    [J2 리더보드 후보] R 80번째 < 0: {st['R_q80'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not st['guard']}")
    print(f"    [J3/J4] |A| < 2M: {abs(st['A']) < 2}")
    note = " (v2 결과 채택 → 판정 상한으로 리더보드 후보)" if raw_t == "채택" else ""
    print(f"\n판정 v2 결과: {raw_t} → 최종 판정: {final}{note}  (최고 판정 '{CAP}', 운영 모델 E4 유지)")

    # 참고: 시간대별 ΔW
    labs = [b[0] for b in BANDS] + ["그 밖", "합계"]
    rows = []
    for lab in labs:
        row = {"시간대": lab}
        for f in FOLD_NAMES:
            row[f] = np.mean([BD[(s, f)][lab] for s in RUN_SETS]) / M
        row["3fold 평균"] = np.mean([row[f] for f in FOLD_NAMES])
        for s in RUN_SETS:
            row[f"{s} 3fold"] = np.mean([BD[(s, f)][lab] for f in FOLD_NAMES]) / M
        rows.append(row)
    print("\n=== (참고) 시간대별 ΔW (백만원, 후보 − E4, ts의 시, 두 세트 평균) ===\n"
          + pd.DataFrame(rows).set_index("시간대").round(3).to_string())

    # 참고: 예측 이용률 구간별 잔차 중앙값
    rows = []
    for lab, _, _ in UBINS:
        for f in FOLD_NAMES + ["3fold 평균"]:
            ff = FOLD_NAMES if f == "3fold 평균" else [f]
            g = lambda key: np.mean([UB[(s, x)][lab][key] for s in RUN_SETS for x in ff])
            rows.append({"구간(E4 예측 이용률)": lab, "fold": f, "E4 잔차%": g("E4"), "후보 잔차%": g("후보"),
                         "변화(%p)": g("후보") - g("E4"), "ΔW(백만원)": g("ΔW") / M,
                         "행(세트 평균)": g("행")})
    print("\n=== (참고) 예측 이용률 구간별 묶음 잔차 중앙값 % (실적 − 예측, 가동 설비용량 대비, SMP·k 가중), "
          "구간은 E4 예측으로 정해 같은 행 비교, 두 세트 평균 ===\n"
          + pd.DataFrame(rows).set_index(["구간(E4 예측 이용률)", "fold"]).round(3).to_string())
    print("  후보 자체 예측 이용률 ≥ 0.6 묶음 행 (세트 평균): "
          + ", ".join(f"{f} {np.mean([UB[(s, f)]['후보 자체 ≥0.6 행'] for s in RUN_SETS]):.0f}" for f in FOLD_NAMES)
          + " | E4: " + ", ".join(f"{f} {np.mean([UB[(s, f)]['0.6 이상 전체']['행'] for s in RUN_SETS]):.0f}"
                                  for f in FOLD_NAMES))

    # 참고: 학습 목표 자르기, 예측 1.2 자르기, 학습 시간
    if os.path.exists(TSTATS):
        print("\n(참고) fold별 학습 목표: 분모 0.05에 걸린 행·r을 3에서 자른 행 (행 %, 학습 가중치 %)\n"
              + pd.read_csv(TSTATS).to_string(index=False))
    print("(참고) 발전소 예측을 이용률 1.2에서 자른 행 수 (시드별): "
          + "; ".join(f"{s} {f} {CL[(s, f)]}" for s in RUN_SETS for f in FOLD_NAMES))
    if os.path.exists(TIMES):
        print("\n(참고) fold별 학습 시간 (시드 3개, 이 실험)\n" + pd.read_csv(TIMES).to_string(index=False))

    if save_memo:
        if (log.experiment == MEMO_JUDGE).any():
            print(f"\n'{MEMO_JUDGE}' 로그 행은 이미 있음 → 추가 안 함")
        else:
            dws = {s: "/".join(f"{dw[s][f] / M:+.2f}" for f in FOLD_NAMES) for s in RUN_SETS + ["평균"]}
            text = (f"청천 기준 목표(E4 피처·설정 그대로, 목표 r = 이용률 ÷ max(ghi_cs/1000, 0.05) 0~3, 가중치 × 분모, "
                    f"src/cv3_cstarget.py): 판정 v2 {raw_t} → 최종 {final}. A {st['A']:+.2f}M, R {st['R'] * pct:+.3f}%, "
                    f"R 80번째 {st['R_q80'] * pct:+.3f}%, R 95번째 {st['R_q95'] * pct:+.3f}%, "
                    f"R_S1 {st['R_set']['S1'] * pct:+.3f}%, R_S2 {st['R_set']['S2'] * pct:+.3f}%, "
                    f"가드 {'위반 ' + ','.join(f for f, v in st['guard_lo'].items() if v > 0) if st['guard'] else '위반 없음'}. "
                    f"ΔW S1 {dws['S1']}, S2 {dws['S2']}, 두 세트 평균 {dws['평균']}. "
                    f"사양·판정은 실행 전 고정({SPEC_MEMO}). 운영 모델 E4 유지, 제출 파일 생성 안 함.")
            log_experiment([(MEMO_JUDGE, text, "NA", "NA", "NA", "NA")])
            print(f"\n'{MEMO_JUDGE}' 로그 행 추가")


def run(a) -> None:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    cap = sites.set_index("site_id").capacity_kw
    check_cfg()
    if not a.report_only:
        if not spec_fixed():
            sys.exit(f"[시작 안 함] 실험 로그에 '{SPEC_MEMO}'(목표 정의, 판정 v2)가 없음 → 실행 전에 고정할 것")
        done("사전 확인: 사양이 실험 로그에 고정돼 있음")
        if on_ac_power() is not True:
            sys.exit(f"[시작 안 함] 전원 상태: {power_str()} → 전원을 연결하고 다시 실행")
        done(f"사전 확인: 전원 ({power_str()})")
        train(sites, smp, smp_df, mirror, a.resume, a.skip_selftest)
    report(smp, smp_df, mirror, cap, save_memo=not a.report_only)
    done("보고")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--resume", action="store_true", help="저장된 fold는 읽어서 쓰고 남은 fold만 학습")
    ap.add_argument("--skip-selftest", action="store_true", help="사전 확인에서 자체 테스트만 건너뜀 (직전에 따로 돌렸을 때)")
    a = ap.parse_args()
    mode = "보고만" if a.report_only else ("이어서" if a.resume else "새로")
    status(f"시작 ({mode})")
    try:
        run(a)
    except SystemExit as e:
        if e.code not in (None, 0):
            status(f"중단: {e.code}")
        raise
    except BaseException as e:
        status(f"오류로 중단: {type(e).__name__}: {e}")
        with open(STATUS, "a", encoding="utf-8") as fh:
            fh.write(traceback.format_exc() + "\n")
        raise
    status("완료")


if __name__ == "__main__":
    main()
