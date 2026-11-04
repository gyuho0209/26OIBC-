"""[H] 저수요일 피처 실험. 규칙: CLAUDE.md [H] (2026-11-04 05:32 실행 전 고정, 커밋 2159f0e).
피처 정의·계산 순서: 그 커밋의 docs/PLAN_lowdemand_20261104.md 4·5장. 후보는 H 하나, 판정 fold는 fold2·3, 시드 세트 S1·S2. 기준은 G2+DG(cv3g2 저장 예측).
이번 실험은 cv3wkend·[HOL]·[CUR] 결과를 본 뒤의 재시험이다 (규칙 메모).

    python src/cv3_h.py --no-other-training           # 사전 확인 → 학습 → 보고 (experiment_log 기록 없음)
    python src/cv3_h.py --no-other-training --resume  # 저장된 fold는 읽어서 쓰고 남은 fold만 학습 (사전 확인은 다시 함)
    python src/cv3_h.py --report-only                 # 저장된 예측으로 보고만
    python src/cv3_h.py --report-only --log           # 보고 + experiment_log 기록 (cv3h:H:<세트>:<fold>, memo:저수요일 H 판정)
    python src/cv3_h.py --check-only                  # 규칙·달력·저장본만 확인 (학습 없음)
    python src/cv3_h.py --report-only --cand-tag E4csF1G2   # (시험용) 기준과 같게 주면 ΔW 0으로 보고 코드만 시험

피처 생성 시각·원천 종류: src/lowdemand_features.py 머리말 (is_lowdemand 고정값, lowdemand_kt −665분). G2 열은 src/gfs_features.py, F1 열은 src/cv3_fx.py 머리말.
--no-other-training: 다른 세션의 학습이 없음을 세션 목록과 사용자 확인으로 확인했다는 표시. 없으면 학습하지 않는다.

사전 확인 (하나라도 실패하면 학습하지 않는다, 기준 완화·우회 없음):
  규칙·달력 고정 확인, 다른 학습 없음, 전원 연결, selftest 전체 일치, 기준 G2+DG W = 로그 1원 이내, manifest.csv SHA256 일치, E4 시드 42 fold1 재현,
  대상일 요일·휴일 목록과 is_lowdemand 불일치 0, is_lowdemand 결측 0·값 0과 1뿐, lowdemand_kt 결측 위치가 gfs_kt와 같음, 누출 검사, 평가 구간 동적 검사(F1~F4).
  경고(W1~W4)가 하나라도 있으면 보고하고 멈춘다.
학습 중: 15초마다 전원을 확인하고, 끊기면 종료 코드 3으로 끝낸다. 끝난 fold 저장본은 남는다 (--resume).
저장 (덮어쓰지 않음): data/processed/cv3_seedpred_E4csF1G2H_<세트>_<fold>.parquet, outputs/h_fold_times.csv, outputs/h_gain.csv,
  outputs/h_status.txt, outputs/h_availability_report.csv, outputs/h_run.log. 제출 파일은 만들지 않는다.
평가 구간 실적·SMP는 읽지 않는다. 보고의 W는 학습 구간 train/smp.csv만 쓴다.
"""
from __future__ import annotations
import argparse, datetime, gc, os, subprocess, sys, time, traceback
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import k_of, PENALTY_RATE, settle
from validate import OUTD, aggregate, log_experiment
from cv3 import FOLDS, E4, model_fold
from cv3_seedsets import SETS, fmt, run_fold, pred_path
from cv3_blend_seedsets import on_ac_power, power_str
from cv3_fx import (FX_FEATS, RUN_SETS, JUDGE, CAP_TIER, BANDS, REF_FROM, REF_TO, REPRO_LOG, REPRO_REF_M, TRAIN_END, EXIT_WARN,
                    Tee, append_csv, attach_fx, bundle_w, dg_params, make_cfg as fx_make_cfg, start_watchdog)
from rejudge_tiers import v2_stats, tier_v2, check_log
from validators import print_result
from gfs_features import (G2_FEATS, G2_KINDS, GFS_FEATS, GFS_KINDS, GFS_SRC_MIN, MANIFEST_SHA256, add_g2_to_cfg, add_to_cfg, check_regions,
                          gfs_columns, load_table, manifest_sha)
from lowdemand_features import H_FEATS, H_KINDS, H_SRC, add_h_to_cfg, calendar_counts, low_flag, submit_gate

M = 1e6
TAG = "E4csF1G2H"
BASE_TAG = "E4csF1G2"
RULE_KEY = "[H] 저수요일 피처 판정 (2026-11-04 05:32 실행 전 고정"
RULE_COMMIT = "2159f0e"
PLAN_FILE = "docs/PLAN_lowdemand_20261104.md"
MEMO = "memo:저수요일 H 판정"
N_FEATS, N_G2 = 165, 163
TIMES = f"{OUTD}/h_fold_times.csv"
GAIN = f"{OUTD}/h_gain.csv"
G2_GAIN = f"{OUTD}/g2_gain.csv"
STATUS = f"{OUTD}/h_status.txt"
AV_REPORT = f"{OUTD}/h_availability_report.csv"
RUNLOG = f"{OUTD}/h_run.log"
SPRING, PEAK = (3, 4, 5), tuple(range(11, 16))
SEASONS = [("봄", (3, 4, 5)), ("여름", (6, 7, 8)), ("가을", (9, 10, 11)), ("겨울", (12, 1, 2))]
# 규칙 커밋의 PLAN 4장 표 (2026-05-01을 넣은 값). (구간, 일수, 토·일, 평일 휴일, 저수요일, 봄 저수요일)
CAL_WANT = [("fold2 학습", 863, 246, 24, 270, 84), ("fold3 학습", 1229, 350, 39, 389, 114), ("최종 학습", 1594, 455, 56, 511, 144),
            ("fold2 검증", 366, 104, 15, 119, 30), ("fold3 검증", 365, 105, 17, 122, 30), ("평가 구간", 365, 105, 17, 122, 31)]
LIST_FRONT = [datetime.date(2021, 2, 11), datetime.date(2021, 2, 12), datetime.date(2021, 3, 1), datetime.date(2021, 5, 5), datetime.date(2021, 5, 19)]   # 목록 범위 앞 평일 휴일로 보이는 날 ([HOL] 6장 [미확인]). 0으로 둔다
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


def git_text(path: str) -> str:
    raw = subprocess.check_output(["git", "-C", P.ROOT, "show", f"{RULE_COMMIT}:{path}"])
    return raw.decode("utf-8").replace("\r\n", "\n")


def check_rule() -> None:
    with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
        if RULE_KEY not in fh.read():
            sys.exit("[사전 확인 실패] CLAUDE.md에 [H] 규칙이 없음")
    plan = git_text(PLAN_FILE)
    if not all(f"`{c}`" in plan for c in H_FEATS):
        sys.exit("[사전 확인 실패] 규칙 커밋의 PLAN에 피처 이름이 없음")
    with open(os.path.join(P.ROOT, "src", "holidays_kr.py"), encoding="utf-8", newline="") as fh:
        if fh.read().replace("\r\n", "\n") != git_text("src/holidays_kr.py"):
            sys.exit("[사전 확인 실패] src/holidays_kr.py가 규칙 커밋과 다름")
    got = calendar_counts()
    if got != CAL_WANT:
        sys.exit(f"[사전 확인 실패] 달력 일수가 규칙과 다름: {got}")
    done(f"달력: 규칙 커밋 {RULE_COMMIT}의 holidays_kr와 같음, 구간별 저수요일 일수 {len(got)}줄 일치 (평가 구간 {got[-1][4]}일, 봄 {got[-1][5]}일)")
    base = fx_make_cfg({f: -420 for f in FX_FEATS})
    g1 = {**base, "extra": list(base["extra"]) + GFS_FEATS, "extra_src": {**base["extra_src"], **{k: GFS_SRC_MIN for k in GFS_FEATS}},
          "extra_kind": {**base["extra_kind"], **GFS_KINDS}}
    g2 = {**g1, "extra": list(g1["extra"]) + G2_FEATS, "extra_src": {**g1["extra_src"], **{k: GFS_SRC_MIN for k in G2_FEATS}},
          "extra_kind": {**g1["extra_kind"], **G2_KINDS}}
    fg = P.feats_for(g2)
    cfg = {**g2, "extra": list(g2["extra"]) + H_FEATS, "extra_src": {**g2["extra_src"], **H_SRC}, "extra_kind": {**g2["extra_kind"], **H_KINDS}}
    f = P.feats_for(cfg)
    if len(f) != N_FEATS or len(fg) != N_G2 or f[:N_G2] != fg or f[N_G2:] != H_FEATS:
        sys.exit(f"[사전 확인 실패] 피처 구성이 다름 (후보 {len(f)}개)")
    done(f"규칙 확인: 피처 {len(f)}개 = G2 {N_G2}개 + 저수요일 {len(H_FEATS)}개, {check_regions()}")


def check_base(par, mirror, cap, smp, smp_df, log) -> None:
    miss = [pred_path(BASE_TAG, s, f) for s in RUN_SETS for f in JUDGE if not os.path.exists(pred_path(BASE_TAG, s, f))]
    if miss:
        sys.exit(f"[사전 확인 실패] 저장된 G2 예측 없음: {miss}")
    W, names = {}, {}
    for s in RUN_SETS:
        for f in JUDGE:
            W[(s, f)] = bundle_w(s, f, BASE_TAG, par, mirror, cap, smp, smp_df)[2]["W"]
            names[(s, f)] = f"cv3g2:G2:{s}:{f}"
    check_log(W, names, log, "기준 G2+DG")
    done("기준 G2+DG W = 로그 cv3g2 4개 (1원 이내)")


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
    if manifest_sha() != MANIFEST_SHA256:
        sys.exit(f"[사전 확인 실패] manifest.csv SHA256이 다름: {manifest_sha()}")
    done("저장본: manifest SHA256 일치")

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
    cfg = add_to_cfg(cfg, F, PR)                     # G1 열
    cfg = add_g2_to_cfg(cfg, F, PR)                  # 권역 열
    if len(P.feats_for(cfg)) != N_G2:
        sys.exit("[사전 확인 실패] G2 피처 수가 다름")
    cfg = add_h_to_cfg(cfg, F, PR)                   # 저수요일 열. 안에서 달력 대조·결측 위치를 학습·예측 프레임 모두 확인
    done(f"새 열 생성, 요일·휴일 목록 불일치 0, 결측 위치 gfs_kt와 같음 (학습·평가 프레임) {fmt(time.time() - t1)}")
    P.check_no_leak(P.feats_for(cfg), cfg, F, PR, where="H 사전 확인")
    done(f"누출 검사 통과: 피처 {len(P.feats_for(cfg))}개, lowdemand_kt 원천 시각 {GFS_SRC_MIN}분 (기준 −420)")

    mask = ((F[17].ts <= TRAIN_END) & ~F[17].exclude).to_numpy()
    res = availability(cfg, F, PR, mask, out=AV_REPORT)
    print_result(res, "평가 구간 동적 검사")
    rep = pd.read_csv(AV_REPORT, encoding="utf-8-sig")
    nw = rep[rep.feature.isin(H_FEATS)]
    print("  새 열 결측률 (학습 / 평가), 최빈값 비율 (학습 / 평가):", flush=True)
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
    x = F[17].loc[mask, ["ts", "is_lowdemand"]]
    days = P.target_date(x.ts)
    front = int(np.isin(days, LIST_FRONT).sum())
    print(f"  (참고) 학습 행 중 저수요일 비중 {x.is_lowdemand.mean():.2%}, 목록 앞 5일(0으로 둠) 학습 행 {front:,}행 / {len(x):,}행 ({front / len(x):.4%})", flush=True)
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


def row_info(g: pd.DataFrame) -> dict:
    """(묶음, ts) 행별 구분. 대상일 월, 저수요일 여부, ts의 시."""
    month = pd.to_datetime(pd.Series(g.d.to_numpy())).dt.month.to_numpy()
    return {"month": month, "low": low_flag(g.ts) == 1, "hour": g.hour.to_numpy(), "spring_peak": np.isin(month, SPRING) & np.isin(g.hour.to_numpy(), PEAK)}


def med(x: np.ndarray) -> float:
    return float(np.median(x)) if len(x) else float("nan")


def report(par, mirror, cap, smp, smp_df, log, cand_tag: str, write_log: bool) -> None:
    pd.set_option("display.width", 220)
    W, D, RES, BD, DW, FB, FC = {}, {}, {}, {}, {}, {}, {}
    G = {}
    rows = []
    for f in JUDGE:
        for s in RUN_SETS:
            gb, fb, rb, db = bundle_w(s, f, BASE_TAG, par, mirror, cap, smp, smp_df)
            gc_, fc, rc, dc = bundle_w(s, f, cand_tag, par, mirror, cap, smp, smp_df)
            if not (gb[["group", "ts"]].equals(gc_[["group", "ts"]]) and np.array_equal(gb.actual, gc_.actual)):
                sys.exit("[중단] 후보·기준 묶음 행이 다름")
            if f in G and not G[f][["group", "ts"]].equals(gb[["group", "ts"]]):
                sys.exit("[중단] 세트끼리 묶음 행이 다름")
            G[f] = gb
            W[("base", s, f)], W[("cand", s, f)] = rb["W"], rc["W"]
            D[("base", s, f)], D[("cand", s, f)] = db, dc
            RES[(s, f)] = rc
            FB[(s, f)], FC[(s, f)] = fb, fc
            wt = PENALTY_RATE * gb.ts.map(smp).to_numpy() * k_of(gb.ts)
            a = gb.actual.to_numpy(dtype="float64")
            dw = wt * (np.abs(fc - a) - np.abs(fb - a))
            DW[(s, f)] = dw
            h = gb.ts.dt.hour.to_numpy()
            BD[(s, f)] = {lab: float(dw[np.isin(h, hrs)].sum()) for lab, hrs in BANDS}
            if abs(sum(BD[(s, f)].values()) - (rc["W"] - rb["W"])) >= 1.0 or abs(dc.sum() - rc["W"]) >= 1.0:
                sys.exit("[중단] 시간대·일 단위 합계 ≠ fold ΔW")
            rows.append({"세트": s, "fold": f, "기준 G2+DG W (원)": f"{rb['W']:,.0f}", "H+DG W (원)": f"{rc['W']:,.0f}",
                         "ΔW (원)": f"{rc['W'] - rb['W']:+,.0f}", "ΔW ÷ 기준 %": f"{(rc['W'] - rb['W']) / rb['W'] * 100:+.3f}"})
    check_log({(s, f): W[("base", s, f)] for s in RUN_SETS for f in JUDGE},
              {(s, f): f"cv3g2:G2:{s}:{f}" for s in RUN_SETS for f in JUDGE}, log, "기준 G2+DG")
    print(f"\n후보 저장 예측: {cand_tag} | 기준 G2+DG W = 로그 cv3g2 (1원 이내)")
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
    gate = submit_gate(raw, bool(bad))
    print("\n=== 판정 v2 (fold2·3, 시드 세트 S1·S2, 기준 G2+DG) ===")
    print(f"A = {st['A']:+.3f} 백만 원")
    print(f"R = {st['R'] * 100:+.3f}% (fold별 r: " + ", ".join(f"{f} {v * 100:+.3f}%" for f, v in st["r"].items()) + ")")
    print(f"R_S1 = {st['R_set']['S1'] * 100:+.3f}%, R_S2 = {st['R_set']['S2'] * 100:+.3f}%")
    print(f"R 80번째 백분위 = {st['R_q80'] * 100:+.3f}%, R 95번째 백분위 = {st['R_q95'] * 100:+.3f}%")
    print("fold 가드 하한 (두 세트 평균 ΔW 부트스트랩 5번째 백분위, 백만 원): " + ", ".join(f"{f} {v:+.3f}" for f, v in st["guard_lo"].items())
          + f" → 위반 {','.join(bad) if bad else '없음'}")
    print(f"[J1 채택] A ≤ −2M: {st['A'] <= -2} | R 95번째 < 0: {st['R_q95'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    print(f"[J2 리더보드 후보] R 80번째 < 0: {st['R_q80'] < 0} | R_S1·R_S2 < 0: {ok_set} | 가드 위반 없음: {not bad}")
    print(f"[J3/J4] |A| < 2M: {abs(st['A']) < 2}")
    print(f"판정 v2: {raw} → 최종 (CAP 적용): {final}. 운영 모델은 바꾸지 않음 ([H-LB]를 따름)")
    print(f"[H] 제출 판단: {gate} (실제 제출은 [H-SUB] 통과와 사용자 결정 뒤)")

    # ---- 참고 출력 (판정에 안 씀)
    ref = {}
    for s in RUN_SETS:
        x = D[("cand", s, "fold3")] - D[("base", s, "fold3")]
        sel = [REF_FROM <= d <= REF_TO for d in x.index]
        ref[s] = float(x[sel].sum())
        ndays = int(np.sum(sel))
    ref_mean = float(np.mean(list(ref.values())))
    print(f"\n=== (참고 1) fold3 대상일 {REF_FROM}~{REF_TO} ΔW ({ndays}일) ===")
    print(f"S1 {ref['S1'] / M:+.3f}, S2 {ref['S2'] / M:+.3f}, 두 세트 평균 {ref_mean / M:+.3f} 백만 원")

    INFO = {f: row_info(G[f]) for f in JUDGE}
    SP = {}
    print("\n=== (참고 2) 봄(대상일 3~5월) 한낮(ts 시 11~15) ΔW (백만 원) ===")
    t2 = []
    for f in JUDGE:
        i = INFO[f]
        row = {"fold": f, "저수요일 수": int(pd.Series(G[f].d.to_numpy()[i["spring_peak"] & i["low"]]).nunique()),
               "평일 수": int(pd.Series(G[f].d.to_numpy()[i["spring_peak"] & ~i["low"]]).nunique())}
        for lab, m in (("저수요일", i["spring_peak"] & i["low"]), ("평일", i["spring_peak"] & ~i["low"])):
            v = {s: float(DW[(s, f)][m].sum()) for s in RUN_SETS}
            for s in RUN_SETS:
                row[f"{lab} {s}"] = f"{v[s] / M:+.3f}"
            row[f"{lab} 평균"] = f"{np.mean(list(v.values())) / M:+.3f}"
            SP[(f, lab)] = float(np.mean(list(v.values())))
        t2.append(row)
    print(pd.DataFrame(t2).to_string(index=False))

    print("\n=== (참고 3) 봄 한낮 잔차율 중앙값 % ((실적 − 예측) ÷ 그 시각 묶음 가동 설비용량, 두 세트 평균 예측, 음수 = 과대예측, [CUR]과 같은 정의) ===")
    t3 = []
    for f in JUDGE:
        i, g = INFO[f], G[f]
        a, c = g.actual.to_numpy(dtype="float64"), g.cap.to_numpy(dtype="float64")
        row = {"fold": f}
        for kind, arr in (("기준", FB), ("후보", FC)):
            fm = np.mean([arr[(s, f)] for s in RUN_SETS], axis=0)
            r = (a - fm) / c * 100
            lo, wk = med(r[i["spring_peak"] & i["low"]]), med(r[i["spring_peak"] & ~i["low"]])
            row[f"{kind} 저수요일"], row[f"{kind} 평일"], row[f"{kind} D"] = round(lo, 3), round(wk, 3), round(wk - lo, 3)
        t3.append(row)
    print(pd.DataFrame(t3).to_string(index=False))

    print("\n=== (참고 4) 봄 한낮 ΔW를 gfs_kt 3등분으로 나눔 (백만 원, 두 세트 평균. 등분은 그 fold 봄 11~15시 시각 기준) ===")
    print("가설과 맞는 모양: fold3 봄 저수요일 한낮 ΔW가 음수이고 gfs_kt 상위 3등분에 몰림")
    table = load_table()
    t4, top_low = [], {}
    for f in JUDGE:
        i, g = INFO[f], G[f]
        m = i["spring_peak"]
        u = pd.DatetimeIndex(g.ts[m].unique())
        kt = gfs_columns(u, table)["gfs_kt"].astype("float64")
        if np.isnan(kt).any():
            sys.exit("[중단] 봄 한낮에 gfs_kt 결측이 있음")
        q1, q2 = np.quantile(kt, [1 / 3, 2 / 3])
        lab = pd.Series(np.select([kt <= q1, kt <= q2], ["하", "중"], "상"), index=u)
        tier = g.ts[m].map(lab).to_numpy()
        for name, sel in (("상", tier == "상"), ("중", tier == "중"), ("하", tier == "하")):
            row = {"fold": f, "gfs_kt 등분": name, "구간": f"≤{q1:.3f}" if name == "하" else (f"{q1:.3f}~{q2:.3f}" if name == "중" else f">{q2:.3f}")}
            for day_lab, want in (("저수요일", True), ("평일", False)):
                mm = np.zeros(len(g), bool)
                mm[np.nonzero(m)[0][sel & (i["low"][m] == want)]] = True
                v = float(np.mean([DW[(s, f)][mm].sum() for s in RUN_SETS]))
                row[f"{day_lab} ΔW"], row[f"{day_lab} 행"] = f"{v / M:+.3f}", int(mm.sum())
                if day_lab == "저수요일" and name == "상":
                    top_low[f] = v
            t4.append(row)
    print(pd.DataFrame(t4).to_string(index=False))

    print("\n=== (참고 5) 저수요일·평일 × 계절별 ΔW (백만 원, 두 세트 평균) ===")
    t5 = []
    for f in JUDGE:
        i = INFO[f]
        for name, mon in SEASONS:
            row = {"fold": f, "계절": name}
            for lab, want in (("저수요일", True), ("평일", False)):
                mm = np.isin(i["month"], mon) & (i["low"] == want)
                row[lab] = f"{np.mean([DW[(s, f)][mm].sum() for s in RUN_SETS]) / M:+.3f}"
            t5.append(row)
    print(pd.DataFrame(t5).to_string(index=False))

    brows = []
    for lab, _ in BANDS:
        row = {"시간대(ts 시)": lab}
        for f in JUDGE:
            for s in RUN_SETS:
                row[f"{f} {s}"] = f"{BD[(s, f)][lab] / M:+.3f}"
        row["4개 평균"] = f"{np.mean([BD[(s, f)][lab] for s in RUN_SETS for f in JUDGE]) / M:+.3f}"
        brows.append(row)
    print("\n=== (참고 5) 시간대별 ΔW (백만 원) ===\n" + pd.DataFrame(brows).to_string(index=False))
    if os.path.exists(TIMES) and cand_tag == TAG:
        t = pd.read_csv(TIMES, encoding="utf-8-sig")
        print("\n=== (참고 5) 학습 시간 ===\n" + t.to_string(index=False))
        print(f"학습 합 {fmt(t.seconds.sum())}")
    gain_txt = ""
    if os.path.exists(GAIN) and cand_tag == TAG:
        g = pd.read_csv(GAIN, encoding="utf-8-sig")
        n = g[g.feature.isin(H_FEATS)].sort_values("rank")
        old = pd.read_csv(G2_GAIN, encoding="utf-8-sig")
        was_g2, now_g2 = old[old.feature.isin(G2_FEATS)].share.sum(), g[g.feature.isin(G2_FEATS)].share.sum()
        gain_txt = (f"저수요일 2개 gain 합 {n.share.sum():.2f}% (" + ", ".join(f"{a.feature} {a.share:.2f}% {a.rank}위" for a in n.itertuples())
                    + f"), 권역 6개 gain 합 {was_g2:.2f}% → {now_g2:.2f}%")
        print(f"\n=== (참고 5) gain 비중 (fold3, S1 첫 시드, 피처 {len(g)}개, 저장 예측과 최대 차이 {g.same_as_saved_max_diff_kwh.iloc[0]:.2e} kWh) ===\n{gain_txt}")
        print("G2 열: " + ", ".join(f"{a.feature} {a.share:.2f}%({a.rank}위)" for a in g[g.feature.isin(G2_FEATS)].sort_values("rank").itertuples()))

    if not write_log:
        print("\n(experiment_log 기록 안 함)")
        return
    if cand_tag != TAG:
        sys.exit("[중단] 시험용 태그로는 로그를 쓰지 않음")
    names = [f"cv3h:H:{s}:{f}" for s in RUN_SETS for f in JUDGE]
    if log.experiment.isin(names + [MEMO]).any():
        sys.exit("[중단] experiment_log에 cv3h 또는 memo:저수요일 H 판정 행이 이미 있음 → 추가 안 함")
    text0 = "[H] H(G2 + is_lowdemand, lowdemand_kt, 피처 165개) + cs + DG"
    log_experiment([(f"cv3h:H:{s}:{f}", f"3구간 {f} | {text0}, 시드세트 {s} {SETS[s]} 중앙값 앙상블 × (1 + s(t − t̄)), "
                     f"s {par[f][0] * 100:+.3f}%/년, t̄ {par[f][1]:.3f}년 | 구성 mirror",
                     RES[(s, f)]["S"], RES[(s, f)]["W"], RES[(s, f)]["R"], RES[(s, f)]["AE"]) for s in RUN_SETS for f in JUDGE])
    memo = (f"{text0}, src/cv3_h.py: 기준 G2+DG(cv3g2), 판정 v2 fold2·3 → {raw}, 최종 {final}, 제출 판단 {gate}. A {st['A']:+.3f}M, R {st['R'] * 100:+.3f}%, "
            f"R 80번째 {st['R_q80'] * 100:+.3f}%, R 95번째 {st['R_q95'] * 100:+.3f}%, R_S1 {st['R_set']['S1'] * 100:+.3f}%, "
            f"R_S2 {st['R_set']['S2'] * 100:+.3f}%, 가드 위반 {','.join(bad) if bad else '없음'}. "
            f"ΔW(fold2/fold3) S1 " + "/".join(f"{dws['S1'][f] / M:+.3f}" for f in JUDGE) + ", S2 " + "/".join(f"{dws['S2'][f] / M:+.3f}" for f in JUDGE)
            + f". 참고(판정에 안 씀) fold3 2025-01~05 두 세트 평균 ΔW {ref_mean / M:+.3f}M (S1 {ref['S1'] / M:+.3f}, S2 {ref['S2'] / M:+.3f}), "
            f"봄 저수요일 한낮 ΔW fold2 {SP[('fold2', '저수요일')] / M:+.3f}, fold3 {SP[('fold3', '저수요일')] / M:+.3f}M, "
            f"봄 평일 한낮 ΔW fold2 {SP[('fold2', '평일')] / M:+.3f}, fold3 {SP[('fold3', '평일')] / M:+.3f}M, "
            f"그중 저수요일 gfs_kt 상위 3등분 fold2 {top_low['fold2'] / M:+.3f}, fold3 {top_low['fold3'] / M:+.3f}M"
            + (f", {gain_txt}" if gain_txt else "") + ". "
            f"이번 실험은 cv3wkend·[HOL]·[CUR] 결과를 본 뒤의 재시험이다. 실행 전 예상은 차이 없음(유지). 사전 확인 모두 통과, 동적 검사 실패·경고 없음. "
            f"규칙은 CLAUDE.md [H] 2026-11-04 05:32 실행 전 고정(커밋 {RULE_COMMIT}). 운영 모델 변경 없음.")
    log_experiment([(MEMO, memo, "NA", "NA", "NA", "NA")])
    print(f"\nexperiment_log에 cv3h 행 {len(names)}개와 {MEMO} 추가")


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
    ap.add_argument("--check-only", action="store_true", help="규칙·달력·저장본만 확인 (학습 없음)")
    a = ap.parse_args()
    if a.check_only:
        check_rule()
        if manifest_sha() != MANIFEST_SHA256:
            sys.exit(f"[사전 확인 실패] manifest.csv SHA256이 다름: {manifest_sha()}")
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
