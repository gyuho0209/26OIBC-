"""[G2] GFS 권역 피처 실험. 규칙: CLAUDE.md [G2] (2026-11-03 19:34 실행 전 고정, 커밋 da79ea3).
권역 표·피처 목록: 그 커밋의 docs/PLAN_gfs_20261103.md 10-2·10-3. 후보는 G2 하나, 판정 fold는 fold2·3, 시드 세트 S1·S2. 기준은 G1+DG(cv3gfs 저장 예측).

    python src/cv3_g2.py --no-other-training           # 사전 확인 → 학습 → 보고 (experiment_log 기록 없음)
    python src/cv3_g2.py --no-other-training --resume  # 저장된 fold는 읽어서 쓰고 남은 fold만 학습 (사전 확인은 다시 함)
    python src/cv3_g2.py --report-only                 # 저장된 예측으로 보고만
    python src/cv3_g2.py --report-only --log           # 보고 + experiment_log 기록 (cv3g2:G2:<세트>:<fold>, memo:GFS G2 판정)
    python src/cv3_g2.py --check-only                  # 규칙·권역 표·저장본만 확인 (학습 없음)
    python src/cv3_g2.py --report-only --cand-tag E4csF1G1   # (시험용) 기준과 같게 주면 ΔW 0으로 보고 코드만 시험

피처 생성 시각·원천 종류: src/gfs_features.py 머리말 (원천 시각 −665분, external_gfs·solar_calc). F1 열은 src/cv3_fx.py 머리말.
--no-other-training: 다른 세션의 학습이 없음을 세션 목록과 사용자 확인으로 확인했다는 표시. 없으면 학습하지 않는다.

사전 확인 (하나라도 실패하면 학습하지 않는다, 기준 완화·우회 없음):
  규칙·권역 표 고정 확인, 다른 학습 없음, 전원 연결, selftest 전체 일치, 기준 G1+DG W = 로그 1원 이내, manifest.csv SHA256 일치,
  E4 시드 42 fold1 재현, 결측 위치가 gfs_kt와 같음, 누출 검사, 평가 구간 동적 검사(F1~F4). 경고(W1~W4)가 하나라도 있으면 보고하고 멈춘다.
학습 중: 15초마다 전원을 확인하고, 끊기면 종료 코드 3으로 끝낸다. 끝난 fold 저장본은 남는다 (--resume).
저장 (덮어쓰지 않음): data/processed/cv3_seedpred_E4csF1G2_<세트>_<fold>.parquet, outputs/g2_fold_times.csv, outputs/g2_gain.csv, outputs/g2_corr.csv,
  outputs/g2_status.txt, outputs/g2_availability_report.csv, outputs/g2_run.log. 제출 파일은 만들지 않는다.
"""
from __future__ import annotations
import argparse, datetime, gc, os, subprocess, sys, time, traceback
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE
from validate import OUTD, aggregate, log_experiment
from scoring import settle
from cv3 import FOLDS, E4, model_fold
from cv3_seedsets import SETS, fmt, run_fold, pred_path
from cv3_blend_seedsets import on_ac_power, power_str
from cv3_fx import (FX_FEATS, RUN_SETS, JUDGE, CAP_TIER, BANDS, REF_FROM, REF_TO, REPRO_LOG, REPRO_REF_M, TRAIN_END, EXIT_WARN,
                    Tee, append_csv, attach_fx, bundle_w, dg_params, make_cfg as fx_make_cfg, start_watchdog)
from rejudge_tiers import v2_stats, tier_v2, check_log
from validators import print_result
from gfs_features import (G2_FEATS, G2_KINDS, G2_REGIONS, GFS_FEATS, GFS_KINDS, GFS_SRC_MIN, MANIFEST_SHA256, N_RUNS, add_g2_to_cfg, add_to_cfg,
                          check_regions, load_region_tables, manifest_sha)

M = 1e6
TAG = "E4csF1G2"
BASE_TAG = "E4csF1G1"
RULE_KEY = "[G2] GFS 권역 피처 판정 (2026-11-03 19:34 실행 전 고정"
RULE_COMMIT = "da79ea3"
PLAN_FILE = "docs/PLAN_gfs_20261103.md"
MEMO = "memo:GFS G2 판정"
N_FEATS, N_G1 = 163, 157
TIMES = f"{OUTD}/g2_fold_times.csv"
GAIN = f"{OUTD}/g2_gain.csv"
G1_GAIN = f"{OUTD}/gfs_gain.csv"
CORR = f"{OUTD}/g2_corr.csv"
STATUS = f"{OUTD}/g2_status.txt"
AV_REPORT = f"{OUTD}/g2_availability_report.csv"
RUNLOG = f"{OUTD}/g2_run.log"
LAST = ["시작 전"]


def done(stage: str) -> None:
    LAST[0] = stage
    print(f"[단계 완료] {stage}", flush=True)


def status(msg: str) -> None:
    with open(STATUS, "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} | {msg} | 마지막으로 끝난 단계: {LAST[0]}\n")


def power_ok() -> bool:
    ok = on_ac_power() is True
    if not ok:
        status(f"중단: 학습 중 전원 끊김 ({power_str()})")
        print(f"\n[중단] 학습 중 전원 끊김 ({power_str()}) → 종료. 끝난 fold 저장본은 남음, --resume으로 이어서 가능", flush=True)
    return ok


def plan_regions() -> dict:
    """규칙 커밋의 PLAN 문서 10-2 표를 G2_REGIONS와 같은 모양으로 읽는다."""
    raw = subprocess.check_output(["git", "-C", P.ROOT, "show", f"{RULE_COMMIT}:{PLAN_FILE}"])
    text = raw.decode("utf-8").replace("\r\n", "\n")
    sec = text[text.index("### 10-2."):text.index("### 10-3.")]

    def span(x: str) -> tuple[float, float]:
        a = [float(v) for v in x.strip().split("~")]
        return a[0], a[-1]

    out = {}
    for ln in sec.splitlines():
        if not (ln.startswith("|") and "`gfs_kt_" in ln):
            continue
        c = [x.strip() for x in ln.split("|")[1:-1]]
        rects = tuple(span(la) + span(lo) for la, lo in zip(c[2].split(" / "), c[3].split(" / ")))
        la, lo = (float(v) for v in c[5].split(","))
        out[c[6].strip("`")] = {"rects": rects, "center": (la, lo), "n": int(c[4].split("=")[-1])}
    return out


def check_rule() -> None:
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        if RULE_KEY not in fh.read():
            sys.exit("[사전 확인 실패] CLAUDE.md에 [G2] 규칙이 없음")
    plan = plan_regions()
    if plan != G2_REGIONS or list(plan) != G2_FEATS or len(G2_FEATS) != 6:
        sys.exit(f"[사전 확인 실패] 권역 표가 규칙 커밋과 다름: {plan} vs {G2_REGIONS}")
    done(f"권역 표: {check_regions()}")
    base = fx_make_cfg({f: -420 for f in FX_FEATS})
    g1 = {**base, "extra": list(base["extra"]) + GFS_FEATS, "extra_src": {**base["extra_src"], **{k: GFS_SRC_MIN for k in GFS_FEATS}},
          "extra_kind": {**base["extra_kind"], **GFS_KINDS}}
    fg = P.feats_for(g1)
    cfg = {**g1, "extra": list(g1["extra"]) + G2_FEATS, "extra_src": {**g1["extra_src"], **{k: GFS_SRC_MIN for k in G2_FEATS}},
           "extra_kind": {**g1["extra_kind"], **G2_KINDS}}
    f = P.feats_for(cfg)
    if len(f) != N_FEATS or len(fg) != N_G1 or f[:N_G1] != fg or f[N_G1:] != G2_FEATS:
        sys.exit(f"[사전 확인 실패] 피처 구성이 다름 (후보 {len(f)}개)")
    done(f"규칙·권역 표 확인: 커밋 {RULE_COMMIT} 표와 같음, 피처 {len(f)}개 = G1 {N_G1}개 + 권역 {len(G2_FEATS)}개")


def check_store() -> None:
    if manifest_sha() != MANIFEST_SHA256:
        sys.exit(f"[사전 확인 실패] manifest.csv SHA256이 다름: {manifest_sha()}")
    t0 = time.time()
    tables = load_region_tables()
    if list(tables) != G2_FEATS or any(len(t) != N_RUNS or not t.index.is_monotonic_increasing for t in tables.values()):
        sys.exit("[사전 확인 실패] 권역 표가 다름")
    t = tables[G2_FEATS[0]]
    done(f"저장본: manifest SHA256 일치, 권역 {len(tables)}개 × 대상일 {len(t):,}일 ({t.index[0]}~{t.index[-1]}), 표 생성 {fmt(time.time() - t0)}")


def check_base(par, mirror, cap, smp, smp_df, log) -> None:
    miss = [pred_path(BASE_TAG, s, f) for s in RUN_SETS for f in JUDGE if not os.path.exists(pred_path(BASE_TAG, s, f))]
    if miss:
        sys.exit(f"[사전 확인 실패] 저장된 G1 예측 없음: {miss}")
    W, names = {}, {}
    for s in RUN_SETS:
        for f in JUDGE:
            W[(s, f)] = bundle_w(s, f, BASE_TAG, par, mirror, cap, smp, smp_df)[2]["W"]
            names[(s, f)] = f"cv3gfs:G1:{s}:{f}"
    check_log(W, names, log, "기준 G1+DG")
    done("기준 G1+DG W = 로그 cv3gfs 4개 (1원 이내)")


def region_corr(frame: pd.DataFrame) -> None:
    """참고 출력 (판정에 안 씀): 학습 구간 권역 열끼리와 gfs_kt의 상관. 값이 ts로만 정해지므로 시각마다 한 행만 쓴다."""
    if os.path.exists(CORR):
        return
    x = frame.loc[frame.ts <= TRAIN_END, ["ts", "gfs_kt", *G2_FEATS]].drop_duplicates("ts")
    x.drop(columns="ts").corr().to_csv(CORR, encoding="utf-8-sig")


def precheck(sites, cap, mirror, smp, smp_df, log, par):
    """사전 확인 전체. 통과하면 (학습 프레임, 실측 프레임, cfg)를 돌려준다."""
    check_rule()
    if on_ac_power() is not True:
        sys.exit(f"[사전 확인 실패] 전원 상태: {power_str()}")
    done(f"전원: {power_str()}")
    print("  자체 테스트 실행 (src/selftest.py)", flush=True)
    r = subprocess.run([sys.executable, os.path.join(P.ROOT, "src", "selftest.py")], cwd=P.ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    last = [x for x in r.stdout.splitlines() if x.strip()][-1] if r.stdout.strip() else "(출력 없음)"
    if r.returncode != 0:
        sys.exit(f"[사전 확인 실패] selftest 종료 코드 {r.returncode}: {last}")
    done(f"selftest: {last}")
    check_base(par, mirror, cap, smp, smp_df, log)
    check_store()

    t0 = time.time()
    gen_raw = pd.read_parquet(f"{P.RAW}/train/generation.parquet")
    gen_raw["ts"] = gen_raw.ts.dt.as_unit("us")
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
    done(f"학습 프레임 준비 {fmt(time.time() - t0)}")
    name, start, end = FOLDS[0]
    tf = time.time()
    va = model_fold(E4, F, gen_raw, start, end, smp)                     # LGB_PARAMS 기본 시드 42
    W = settle(aggregate(va, mirror), smp_df)["W"]
    ref = float(log.loc[log.experiment == REPRO_LOG, "val_W"].iloc[-1])
    d = W - ref
    if abs(d) >= 0.5 or round(ref / M, 6) != REPRO_REF_M:
        sys.exit(f"[사전 확인 실패] E4 시드 42 fold1 재현 실패 (차이 {d:+,.3f}원)")
    done(f"E4 시드 42 fold1 재현: {W / M:.6f}M, 로그와 차이 {d:+.3f}원 ({fmt(time.time() - tf)})")
    del va

    import train_final as TF                         # train_final이 check_availability를 불러오므로 함수 안에서
    from check_availability import availability
    import leakcheck as LC
    t1 = time.time()
    src_tr = attach_fx(F, "train", sites)
    _, PR = TF.test_frames(sites)
    src_te = attach_fx(PR, "test", sites)
    cfg = fx_make_cfg({k: LC.mx(src_tr[k], src_te[k]) for k in FX_FEATS})
    cfg = add_to_cfg(cfg, F, PR)                     # G1 열. 안에서 결측 위치가 설계와 같은지 확인
    if len(P.feats_for(cfg)) != N_G1:
        sys.exit("[사전 확인 실패] G1 피처 수가 다름")
    cfg = add_g2_to_cfg(cfg, F, PR)                  # 권역 열. 안에서 결측 위치가 gfs_kt와 같은지 학습·예측 프레임 모두 확인
    done(f"새 열 생성·결측 위치 확인 (학습·평가 프레임) {fmt(time.time() - t1)}")
    P.check_no_leak(P.feats_for(cfg), cfg, F, PR, where="G2 사전 확인")
    done(f"누출 검사 통과: 피처 {len(P.feats_for(cfg))}개, 권역 열 원천 시각 {GFS_SRC_MIN}분 (기준 −420)")

    mask = ((F[17].ts <= TRAIN_END) & ~F[17].exclude).to_numpy()
    res = availability(cfg, F, PR, mask, out=AV_REPORT)
    print_result(res, "평가 구간 동적 검사")
    rep = pd.read_csv(AV_REPORT, encoding="utf-8-sig")
    nw = rep[rep.feature.isin(G2_FEATS)]
    print("  권역 열 결측률 (학습 / 평가), 최빈값 비율 (학습 / 평가):", flush=True)
    for a in nw.itertuples():
        print(f"    {a.feature}: {a.train_nan:.4%} / {a.eval_nan:.4%}, {a.train_top_share:.2%} / {a.eval_top_share:.2%}, {a.status}", flush=True)
    if not res.ok:
        sys.exit("[사전 확인 실패] 평가 구간 동적 검사 실패 항목 있음 → 학습하지 않음. 처리 방법은 사용자에게 묻는다")
    if res.warnings:
        print("\n[멈춤] 평가 구간 동적 검사 경고가 있어 학습하지 않음 (벌금 W 계산 전 보고, 처리 방법은 사용자에게 묻는다):", flush=True)
        for w in res.warnings:
            print("  - " + w, flush=True)
        status("멈춤: 동적 검사 경고")
        sys.exit(EXIT_WARN)
    done("평가 구간 동적 검사 통과: 실패 없음, 경고 없음")
    region_corr(F[17])
    del PR
    gc.collect()
    return F, gen_raw, cfg


def train(cfg, F, gen_raw, smp) -> None:
    folds = [x for x in FOLDS if x[0] in JUDGE]
    todo = [(s, f[0]) for s in RUN_SETS for f in folds if not os.path.exists(pred_path(TAG, s, f[0]))]
    print(f"남은 학습: {len(todo)}개 {todo} | {power_str()}", flush=True)
    stop = start_watchdog(check=power_ok, note=False)
    t0 = time.time()
    for s in RUN_SETS:
        for name, start, end in folds:
            p = pred_path(TAG, s, name)
            if os.path.exists(p):
                print(f"  {s} {name}: 저장본 사용", flush=True)
                continue
            if on_ac_power() is not True:
                sys.exit(f"[중단] 전원 상태: {power_str()} → 학습 시작 안 함")
            tf, p0 = time.time(), power_str()
            va = run_fold(cfg, SETS[s], F, gen_raw, start, end, smp)
            va.to_parquet(p, index=False)
            sec, p1 = time.time() - tf, power_str()
            append_csv(TIMES, {"finished_at": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "set": s, "fold": name,
                               "seconds": round(sec, 1), "duration": fmt(sec), "power_start": p0, "power_end": p1})
            done(f"{s} {name} 학습·저장 {fmt(sec)}, 전원 {p0}→{p1} (누적 {fmt(time.time() - t0)})")
    if not os.path.exists(GAIN):
        gain_share(cfg, F, smp)
    stop.set()


def gain_share(cfg, F, smp) -> None:
    """참고 출력 (판정에 안 씀): fold3, S1 첫 시드 모델의 gain 비중. 저장된 그 시드 예측과 같은 모델인지 함께 본다."""
    t0 = time.time()
    set_, fold, seed = "S1", "fold3", SETS["S1"][0]
    _, start, end = next(x for x in FOLDS if x[0] == fold)
    ts = F[17].ts
    tr_mask = ((ts < start) & ~F[17].exclude).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    p, models, feats = P.train_predict({**cfg, "params": {"seed": seed}}, F, PR, tr_mask, smp, return_models=True)
    day = PR[17][["site_id", "ts"]].assign(kwh=p)
    day["ts"] = day.ts.dt.as_unit("us")
    col = f"kwh_{seed}"
    saved = pd.read_parquet(pred_path(TAG, set_, fold), columns=["site_id", "ts", col])
    saved["ts"] = saved.ts.dt.as_unit("us")
    m = saved.merge(day, on=["site_id", "ts"], how="left")
    diff = float(np.abs(m[col].to_numpy(dtype="float64") - m.kwh.fillna(0.0).to_numpy(dtype="float64")).max())
    g = models[0].feature_importance(importance_type="gain").astype("float64")
    t = pd.DataFrame({"feature": feats, "gain": g, "share": g / g.sum() * 100})
    t["rank"] = t.gain.rank(ascending=False, method="min").astype(int)
    t["same_as_saved_max_diff_kwh"] = diff
    t.to_csv(GAIN, index=False, encoding="utf-8-sig")
    done(f"gain 비중 계산 {fmt(time.time() - t0)}, 저장 예측과 최대 차이 {diff:.2e} kWh")


def report(par, mirror, cap, smp, smp_df, log, cand_tag: str, write_log: bool) -> None:
    pd.set_option("display.width", 220)
    W, D, RES, BD = {}, {}, {}, {}
    rows = []
    for f in JUDGE:
        for s in RUN_SETS:
            gb, fb, rb, db = bundle_w(s, f, BASE_TAG, par, mirror, cap, smp, smp_df)
            gc_, fc, rc, dc = bundle_w(s, f, cand_tag, par, mirror, cap, smp, smp_df)
            if not (gb[["group", "ts"]].equals(gc_[["group", "ts"]]) and np.array_equal(gb.actual, gc_.actual)):
                sys.exit("[중단] 후보·기준 묶음 행이 다름")
            W[("base", s, f)], W[("cand", s, f)] = rb["W"], rc["W"]
            D[("base", s, f)], D[("cand", s, f)] = db, dc
            RES[(s, f)] = rc
            wt = PENALTY_RATE * gb.ts.map(smp).to_numpy() * k_of(gb.ts)
            a = gb.actual.to_numpy(dtype="float64")
            dw = wt * (np.abs(fc - a) - np.abs(fb - a))
            h = gb.ts.dt.hour.to_numpy()
            BD[(s, f)] = {lab: float(dw[np.isin(h, hrs)].sum()) for lab, hrs in BANDS}
            if abs(sum(BD[(s, f)].values()) - (rc["W"] - rb["W"])) >= 1.0 or abs(dc.sum() - rc["W"]) >= 1.0:
                sys.exit("[중단] 시간대·일 단위 합계 ≠ fold ΔW")
            rows.append({"세트": s, "fold": f, "기준 G1+DG W (원)": f"{rb['W']:,.0f}", "G2+DG W (원)": f"{rc['W']:,.0f}",
                         "ΔW (원)": f"{rc['W'] - rb['W']:+,.0f}", "ΔW ÷ 기준 %": f"{(rc['W'] - rb['W']) / rb['W'] * 100:+.3f}"})
    check_log({(s, f): W[("base", s, f)] for s in RUN_SETS for f in JUDGE},
              {(s, f): f"cv3gfs:G1:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 G1+DG")
    print(f"\n후보 저장 예측: {cand_tag} | 기준 G1+DG W = 로그 cv3gfs (1원 이내)")
    print("s·t̄: " + ", ".join(f"{f} {v[0] * 100:+.3f}%/년, {v[1]:.3f}년 ({v[2]}곳)" for f, v in par.items()))
    print("\n=== 세트·fold별 W와 ΔW (후보 − 기준) ===\n" + pd.DataFrame(rows).to_string(index=False))

    dws = {s: {f: W[("cand", s, f)] - W[("base", s, f)] for f in JUDGE} for s in RUN_SETS}
    dmean = {f: float(np.mean([dws[s][f] for s in RUN_SETS])) for f in JUDGE}
    for s in RUN_SETS:
        print(f"  {s}: " + " / ".join(f"{dws[s][f] / M:+.3f}" for f in JUDGE) + f" | 2 fold 평균 {np.mean(list(dws[s].values())) / M:+.3f} 백만 원")
    print("  두 세트 평균: " + " / ".join(f"{dmean[f] / M:+.3f}" for f in JUDGE) + f" | A {np.mean(list(dmean.values())) / M:+.3f} 백만 원")

    st = v2_stats(W, D, folds=JUDGE)
    raw = tier_v2(st)
    final = CAP_TIER if raw == "채택" else raw
    bad = [f for f, v in st["guard_lo"].items() if v > 0]
    ok_set = all(v < 0 for v in st["R_set"].values())
    print("\n=== 판정 v2 (fold2·3, 시드 세트 S1·S2, 기준 G1+DG) ===")
    print(f"A = {st['A']:+.3f} 백만 원")
    print(f"R = {st['R'] * 100:+.3f}% (fold별 r: " + ", ".join(f"{f} {v * 100:+.3f}%" for f, v in st["r"].items()) + ")")
    print(f"R_S1 = {st['R_set']['S1'] * 100:+.3f}%, R_S2 = {st['R_set']['S2'] * 100:+.3f}%")
    print(f"R 80번째 백분위 = {st['R_q80'] * 100:+.3f}%, R 95번째 백분위 = {st['R_q95'] * 100:+.3f}%")
    print("fold 가드 하한 (두 세트 평균 ΔW 부트스트랩 5번째 백분위, 백만 원): " + ", ".join(f"{f} {v:+.3f}" for f, v in st["guard_lo"].items())
          + f" → 위반 {','.join(bad) if bad else '없음'}")
    print(f"[J1 채택] A ≤ −2M: {st['A'] <= -2} | R 95번째 < 0: {st['R_q95'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    print(f"[J2 리더보드 후보] R 80번째 < 0: {st['R_q80'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    print(f"[J3/J4] |A| < 2M: {abs(st['A']) < 2}")
    print(f"판정 v2: {raw} → 최종 (CAP 적용): {final}. 운영 모델은 바꾸지 않음 ([G2-LB]를 따름)")

    # 참고 출력 (판정에 안 씀)
    ref = {}
    for s in RUN_SETS:
        x = D[("cand", s, "fold3")] - D[("base", s, "fold3")]
        sel = [REF_FROM <= d <= REF_TO for d in x.index]
        ref[s] = float(x[sel].sum())
        ndays = int(np.sum(sel))
    ref_mean = float(np.mean(list(ref.values())))
    print(f"\n=== (참고) fold3 대상일 {REF_FROM}~{REF_TO} ΔW ({ndays}일) ===")
    print(f"S1 {ref['S1'] / M:+.3f}, S2 {ref['S2'] / M:+.3f}, 두 세트 평균 {ref_mean / M:+.3f} 백만 원")
    brows = []
    for lab, _ in BANDS:
        row = {"시간대(ts 시)": lab}
        for f in JUDGE:
            for s in RUN_SETS:
                row[f"{f} {s}"] = f"{BD[(s, f)][lab] / M:+.3f}"
        row["4개 평균"] = f"{np.mean([BD[(s, f)][lab] for s in RUN_SETS for f in JUDGE]) / M:+.3f}"
        brows.append(row)
    print("\n=== (참고) 시간대별 ΔW (백만 원) ===\n" + pd.DataFrame(brows).to_string(index=False))
    if os.path.exists(TIMES) and cand_tag == TAG:
        t = pd.read_csv(TIMES, encoding="utf-8-sig")
        print("\n=== (참고) 학습 시간 ===\n" + t.to_string(index=False))
        print(f"학습 합 {fmt(t.seconds.sum())}")
    gain_txt, corr_txt = "", ""
    if os.path.exists(GAIN) and cand_tag == TAG:
        g = pd.read_csv(GAIN, encoding="utf-8-sig")
        n = g[g.feature.isin(G2_FEATS)].sort_values("rank")
        g1_now = g[g.feature.isin(GFS_FEATS)].share.sum()
        g1_old = pd.read_csv(G1_GAIN, encoding="utf-8-sig")
        g1_was = g1_old[g1_old.feature.isin(GFS_FEATS)].share.sum()
        gain_txt = f"권역 6개 gain 합 {n.share.sum():.2f}%, G1 6개 gain 합 {g1_was:.2f}% → {g1_now:.2f}%"
        print(f"\n=== (참고) gain 비중 (fold3, S1 첫 시드, 피처 {len(g)}개, 저장 예측과 최대 차이 {g.same_as_saved_max_diff_kwh.iloc[0]:.2e} kWh) ===")
        print(f"{gain_txt}\n열별: " + ", ".join(f"{a.feature} {a.share:.2f}%({a.rank}위)" for a in n.itertuples()))
        print("G1 열: " + ", ".join(f"{a.feature} {a.share:.2f}%({a.rank}위)" for a in g[g.feature.isin(GFS_FEATS)].sort_values("rank").itertuples()))
    if os.path.exists(CORR) and cand_tag == TAG:
        c = pd.read_csv(CORR, encoding="utf-8-sig", index_col=0)
        pair = c.loc[G2_FEATS, G2_FEATS].to_numpy()[np.triu_indices(len(G2_FEATS), 1)]
        corr_txt = f"권역 열끼리 상관 최소 {pair.min():.3f}, 중앙값 {np.median(pair):.3f}, 최대 {pair.max():.3f}"
        print(f"\n=== (참고) 상관 (학습 구간, 시각마다 한 행) ===\n{corr_txt}")
        print("gfs_kt와: " + ", ".join(f"{k} {c.loc['gfs_kt', k]:.3f}" for k in G2_FEATS))

    if not write_log:
        print("\n(experiment_log 기록 안 함)")
        return
    if cand_tag != TAG:
        sys.exit("[중단] 시험용 태그로는 로그를 쓰지 않음")
    names = [f"cv3g2:G2:{s}:{f}" for s in RUN_SETS for f in JUDGE]
    if log.experiment.isin(names + [MEMO]).any():
        sys.exit("[중단] experiment_log에 cv3g2 또는 memo:GFS G2 판정 행이 이미 있음 → 추가 안 함")
    text0 = "[G2] G2(G1 + 권역 청천 비율 6개, 피처 163개) + cs + DG"
    log_experiment([(f"cv3g2:G2:{s}:{f}", f"3구간 {f} | {text0}, 시드세트 {s} {SETS[s]} 중앙값 앙상블 × (1 + s(t − t̄)), "
                     f"s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror",
                     RES[(s, f)]["S"], RES[(s, f)]["W"], RES[(s, f)]["R"], RES[(s, f)]["AE"]) for s in RUN_SETS for f in JUDGE])
    memo = (f"{text0}, src/cv3_g2.py: 기준 G1+DG(cv3gfs), 판정 v2 fold2·3 → {raw}, 최종 {final}. A {st['A']:+.3f}M, R {st['R'] * 100:+.3f}%, "
            f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, R_S1 {st['R_set']['S1'] * 100:+.3f}%, "
            f"R_S2 {st['R_set']['S2'] * 100:+.3f}%, 가드 위반 {','.join(bad) if bad else '없음'}. "
            f"ΔW(fold2/fold3) S1 " + "/".join(f"{dws['S1'][f] / M:+.3f}" for f in JUDGE) + ", S2 " + "/".join(f"{dws['S2'][f] / M:+.3f}" for f in JUDGE)
            + f". 참고(판정에 안 씀) fold3 2025-01~05 두 세트 평균 ΔW {ref_mean / M:+.3f}M" + (f", {gain_txt}" if gain_txt else "") + (f", {corr_txt}" if corr_txt else "") + ". "
            f"실행 전 예상은 차이 없음(유지). 사전 확인 모두 통과, 동적 검사 실패·경고 없음. "
            f"규칙은 CLAUDE.md [G2] 2026-11-03 19:34 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO, memo, "NA", "NA", "NA", "NA")])
    print(f"\nexperiment_log에 cv3g2 행 {len(names)}개와 {MEMO} 추가")


def run(a) -> None:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    par = dg_params(sites, cap)
    if not a.report_only:
        if not a.no_other_training:
            sys.exit("[사전 확인 실패] --no-other-training 없음: 다른 세션의 학습이 없음을 먼저 확인한다")
        exist = [p for s in RUN_SETS for f in JUDGE if os.path.exists(p := pred_path(TAG, s, f))]
        if exist and not a.resume:
            sys.exit(f"이미 있는 예측 파일 (덮어쓰지 않음, 이어서 하려면 --resume): {exist}")
        F, gen_raw, cfg = precheck(sites, cap, mirror, smp, smp_df, log, par)
        train(cfg, F, gen_raw, smp)
        del F, gen_raw
        gc.collect()
    report(par, mirror, cap, smp, smp_df, log, a.cand_tag, a.log)
    done("보고")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-other-training", action="store_true", help="다른 세션의 학습이 없음을 확인했다는 표시 (학습할 때 필수)")
    ap.add_argument("--report-only", action="store_true", help="저장된 예측으로 보고만")
    ap.add_argument("--resume", action="store_true", help="저장된 fold는 읽어서 쓰고 남은 fold만 학습")
    ap.add_argument("--log", action="store_true", help="보고 뒤 experiment_log에 기록 (--report-only와 함께)")
    ap.add_argument("--cand-tag", default=TAG, help="(시험용) 후보 저장 예측 이름. 기준과 같게 주면 ΔW 0으로 보고 코드만 시험")
    ap.add_argument("--check-only", action="store_true", help="규칙·권역 표·저장본만 확인 (학습 없음)")
    a = ap.parse_args()
    if a.check_only:
        check_rule()
        check_store()
        print("검사 통과")
        return
    if a.report_only and a.cand_tag != TAG and a.log:
        sys.exit("시험용 태그로는 --log를 쓸 수 없음")
    if a.cand_tag == TAG:                            # 시험 실행은 실행 로그·상태 파일에 남기지 않는다
        sys.stdout = Tee(sys.__stdout__, open(RUNLOG, "a", encoding="utf-8"))
        status("시작 (" + ("보고만" if a.report_only else ("이어서" if a.resume else "새로")) + ")")
    try:
        run(a)
    except SystemExit as e:
        if a.cand_tag == TAG and e.code not in (None, 0):
            status(f"중단: {e.code}")
        print(f"\n종료: {e.code}", flush=True)
        raise
    except BaseException as e:
        if a.cand_tag == TAG:
            status(f"오류로 중단: {type(e).__name__}: {e}")
            with open(STATUS, "a", encoding="utf-8") as fh:
                fh.write(traceback.format_exc() + "\n")
        raise
    if a.cand_tag == TAG:
        status("완료")


if __name__ == "__main__":
    main()
