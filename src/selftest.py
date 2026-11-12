"""자체 테스트 (학습 없음): 누출 검사·평가 구간 가용성 검사·묶음 구성 검사·제출 검사가 '일부러 넣은 오류'를 잡는지 확인.

    python src/selftest.py

pytest 없이 실행. 결과는 표로 출력하고 outputs/selftest_log.csv 에 추가(날짜, 테스트, 기대, 실제, 일치, 내용).
기대와 실제가 하나라도 다르면 종료 코드 1.
제출 검사용 원본: outputs/submissions/e4ens5_mirror (읽기만). 망가뜨린 사본은 메모리와 임시 폴더에서만 만든다.
"""
from __future__ import annotations
import csv, datetime, os, sys, tempfile
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import leakcheck as LC
from cv3 import E4
from validators import (validate_groups, validate_submission, save_submission, FAILED_NAME, MIN_CAP_KW,
                        check_eval_availability)
from check_submission import check
import train_final

SUB_DIR = os.path.join(P.ROOT, "outputs", "submissions", "e4ens5_mirror")
LOG = os.path.join(P.ROOT, "outputs", "selftest_log.csv")
RESULTS: list[dict] = []


def record(name: str, expected: str, fn) -> None:
    """fn() → (실제 결과, 내용). 예외(AssertionError)는 '실패'로 기록."""
    try:
        actual, detail = fn()
    except AssertionError as e:
        actual, detail = "실패", str(e).splitlines()[0] + (f" | {str(e).splitlines()[1].strip()}" if len(str(e).splitlines()) > 1 else "")
    RESULTS.append({"테스트": name, "기대": expected, "실제": actual, "일치": "O" if actual == expected else "X",
                    "내용": detail})
    print(f"  [{'O' if actual == expected else 'X'}] {name}: 기대 {expected} / 실제 {actual} — {detail}", flush=True)


def passed(detail=""):
    return "통과", detail


# ---------------------------------------------------------------- 누출 검사
def synth_forecast(drop10_at=None) -> pd.DataFrame:
    """관측소 1개, 대상일 2일, round 10·17 예보. drop10_at 시각의 round 10 행을 빼면 그 칸은 ALT(17시)로 채워진다."""
    ts = pd.date_range("2024-01-01 01:00", "2024-01-03 00:00", freq="h", tz="Asia/Seoul").as_unit("us")
    f = pd.concat([pd.DataFrame({"wa_station": "WA_T", "round": r, "ts": ts, "wa_cloud": 50.0, "wa_temp": 1.0})
                   for r in (10, 17)], ignore_index=True)
    if drop10_at is not None:
        f = f[~((f["round"] == 10) & (f.ts == pd.Timestamp(drop10_at, tz="Asia/Seoul")))]
    return f


def leak_tests(train_src: dict, sites: pd.DataFrame) -> dict:
    cols = ["wa_cloud", "wa_temp"]
    _, s_full = P.prep_station(synth_forecast(), "wa_station", cols, 10)
    _, s_alt = P.prep_station(synth_forecast("2024-01-02 12:00"), "wa_station", cols, 10)

    def alt_src():
        ok = s_full["wa_cloud"] == LC.issue_minutes(10) and s_alt["wa_cloud"] == LC.issue_minutes(17)
        assert ok, f"원천 시각 계산 오류: 빈칸 없음 {s_full['wa_cloud']}, ALT 채움 {s_alt['wa_cloud']}"
        return passed(f"빈칸 없음 {LC.fmt_minutes(s_full['wa_cloud'])}, ALT로 채운 칸 {LC.fmt_minutes(s_alt['wa_cloud'])}")
    record("누출: 10시 예보 빈칸을 17시로 채운 칸의 원천 시각 = 17시 발행", "통과", alt_src)
    record("누출: ALT 채움 칸, 기준 17:00", "통과",
           lambda: (LC.assert_no_leak(["wa_cloud"], s_alt, "17:00"), passed())[1])
    record("누출: ALT 채움 칸, 기준 10:00 (1차 입찰 시점)", "실패",
           lambda: (LC.assert_no_leak(["wa_cloud"], s_alt, "10:00"), passed())[1])

    _, s17 = P.prep_station(synth_forecast(), "wa_station", cols, 17)
    record("누출: 정상 _lead1 (같은 대상일 안의 ts+1), 기준 17:00", "통과",
           lambda: (LC.assert_no_leak(["wa_cloud_lead1"], s17, "17:00"), passed(LC.fmt_minutes(s17["wa_cloud_lead1"])))[1])

    def bad_lead():                                  # 일부러 넣은 누출: 대상일 구분 없이 ts+1 (D+1 01:00 = D 17시 발행)
        n = 48
        s = np.full((1, n), float(LC.issue_minutes(17)))
        ts = pd.date_range("2024-01-01 01:00", periods=n, freq="h", tz="Asia/Seoul")
        day = ((ts.tz_localize(None) - pd.Timedelta(hours=1)).values.astype("datetime64[D]").astype(np.int64)
               .astype(float).reshape(1, n))
        nxt = P._shift2(s, -1) + 1440 * (P._shift2(day, -1) - day)
        LC.assert_no_leak(["wa_cloud_lead_bad"], {"wa_cloud_lead_bad": int(np.nanmax(nxt))}, "17:00")
        return passed()
    record("누출(일부러 넣음): 대상일을 넘는 ts+1 운량", "실패", bad_lead)

    feats = P.feats_for(E4)
    TR = {"src": train_src}
    record(f"누출: E4 {len(feats)}개 피처, 학습 데이터(train 예보), 기준 17:00", "통과",
           lambda: (P.check_no_leak(feats, E4, TR, where="selftest"), passed())[1])
    cfg_c = {**E4, "unc": ["sp"]}
    record("누출: E4 + c) 주변 불확실성 피처, 기준 17:00", "통과",
           lambda: (P.check_no_leak(P.feats_for(cfg_c), cfg_c, TR, where="selftest"), passed())[1])

    def alt_real():
        miss = [f for f in P.FC_BASE if train_src[10][f] is not None and train_src[10][f] > LC.cutoff_minutes("10:00")]
        LC.assert_no_leak(P.FC_BASE, train_src[10], "10:00", where="train round 10 프레임")
        return passed(f"{miss}")
    record("누출: 실제 train round 10 프레임(ALT로 17시 섞임), 기준 10:00", "실패", alt_real)

    cfg_x = {**E4, "extra": ["site_prof"]}
    record("누출: 원천 시각 미등록 피처(site_prof)", "실패",
           lambda: (P.check_no_leak(P.feats_for(cfg_x), cfg_x, TR, where="selftest"), passed())[1])
    cfg_obs = {**E4, "extra": ["obs_wa_cloud"], "extra_src": {"obs_wa_cloud": 12 * 60}}   # 대상일 12시 실측
    record("누출(일부러 넣음): 대상일 실측 기상 피처", "실패",
           lambda: (P.check_no_leak(P.feats_for(cfg_obs), cfg_obs, TR, where="selftest"), passed())[1])

    # train_final 제출용 추론 데이터 경로 (평가 구간 예보 → predict_frames → train_predict가 검사하는 PR)
    _, PR = train_final.test_frames(sites)
    has = "src" in PR
    record("누출: train_final.test_frames 결과에 원천 시각(src) 있음", "통과",
           lambda: (passed() if has else ("실패", "PR에 src 없음")))
    record(f"누출: E4, 제출용 추론 데이터(train_final 경로), 기준 17:00", "통과",
           lambda: (P.check_no_leak(feats, E4, TR, PR, where="train_final"), passed())[1])
    record("누출: E4, 제출용 추론 데이터, 기준 10:00 (1차 입찰 시점)", "실패",
           lambda: (LC.assert_no_leak(feats, PR["src"]["both"], "10:00", where="train_final 예측 데이터"), passed())[1])
    return PR


# ---------------------------------------------------------------- 묶음 구성 검사
def group_tests(sites: pd.DataFrame, comp: pd.DataFrame) -> None:
    def run(c):
        r = validate_groups(c.reset_index(drop=True), sites)
        return ("통과", "") if r.ok else ("실패", r.errors[0])
    record("구성: mirror 원본", "통과", lambda: run(comp))
    c = comp.merge(sites[["site_id", "capacity_kw"]], on="site_id")
    g1 = c[c.group == "G1"].sort_values("capacity_kw", ascending=False)
    k = int(np.searchsorted(g1.capacity_kw.cumsum().to_numpy(), g1.capacity_kw.sum() - MIN_CAP_KW + 1)) + 1
    small = comp.copy()
    small.loc[small.site_id.isin(g1.site_id.iloc[:k]), "group"] = "G2"
    record("구성: G1 설비용량 20,000 kW 미만", "실패", lambda: run(small))
    record("구성: 발전소 1곳 누락", "실패", lambda: run(comp.iloc[1:]))
    record("구성: 발전소 중복", "실패", lambda: run(pd.concat([comp, comp.iloc[[0]]])))
    bad = comp.copy()
    bad.loc[bad.index[0], "group"] = "G3"
    record("구성: 잘못된 group 값(G3)", "실패", lambda: run(bad))


# ---------------------------------------------------------------- 제출 검사
def submission_tests(sites: pd.DataFrame) -> None:
    fc = pd.read_csv(os.path.join(SUB_DIR, "forecast.csv"), dtype={"ts": str})
    comp = pd.read_csv(os.path.join(SUB_DIR, "composition.csv"))
    cap = comp.merge(sites[["site_id", "capacity_kw"]], on="site_id").groupby("group").capacity_kw.sum()

    def run(f):
        r = validate_submission(f, comp, sites)
        if not r.ok:
            return "실패", r.errors[0]
        return ("통과(경고)", r.warnings[0]) if r.warnings else ("통과", "")
    record("제출: e4ens5_mirror 원본(메모리)", "통과", lambda: run(fc))
    record("제출: e4ens5_mirror 원본(저장 파일, check_submission)", "통과",
           lambda: ("통과", "") if not check(SUB_DIR) else ("실패", check(SUB_DIR)[0]))
    record("제출: 행 1개 삭제", "실패", lambda: run(fc.drop(index=100)))
    f = fc.copy(); f.loc[200, "forecast_kwh"] = -1.0
    record("제출: 음수 예측", "실패", lambda: run(f))
    f2 = fc.copy(); f2.loc[300, "ts"] = f2.loc[300, "ts"][:-6]
    record("제출: ts 타임존 표기 없음", "실패", lambda: run(f2))
    f3 = fc.copy(); f3.loc[401, "ts"] = f3.loc[400, "ts"]
    record("제출: (group, ts) 중복", "실패", lambda: run(f3))
    f4 = fc.copy(); f4.loc[500, "forecast_kwh"] = np.nan
    record("제출: 결측", "실패", lambda: run(f4))
    i = fc.index[(fc.group == "G1")][1000]
    f5 = fc.copy(); f5.loc[i, "forecast_kwh"] = float(cap["G1"]) * 1.25
    record("제출: 설비용량 × 1.2 초과", "실패", lambda: run(f5))
    f6 = fc.copy(); f6.loc[i, "forecast_kwh"] = float(cap["G1"]) * 1.1
    record("제출: 설비용량 초과(1.2배 이하) → 경고만", "통과(경고)", lambda: run(f6))

    def save_fail():
        with tempfile.TemporaryDirectory() as d:
            save_submission(d, f, comp, sites)
            files = sorted(os.listdir(d))
            failed = pd.read_csv(os.path.join(d, FAILED_NAME)) if FAILED_NAME in files else None
            ok = files == [FAILED_NAME] and failed is not None and failed["_errors"].fillna("").str.len().gt(0).sum() == 1
            return ("FAILED만 생성" if ok else "다름"), f"파일 {files}, 오류 표시 행 {0 if failed is None else int(failed['_errors'].fillna('').str.len().gt(0).sum())}"
    record("저장: 검사 실패 시 submission_FAILED.csv만 생성", "FAILED만 생성", save_fail)

    def save_ok():
        with tempfile.TemporaryDirectory() as d:
            save_submission(d, fc, comp, sites)
            files = sorted(os.listdir(d))
            errs = check(d)
            ok = files == ["composition.csv", "forecast.csv"] and not errs
            return ("제출 파일 생성" if ok else "다름"), f"파일 {files}, 저장 후 재검사 오류 {len(errs)}"
    record("저장: 검사 통과 시 forecast.csv·composition.csv 생성", "제출 파일 생성", save_ok)


MODULES = ["leakcheck", "pipeline", "validators", "check_submission", "train_final", "optimize_composition",
           "cv3", "cv3_site_group", "cv3_seedsets", "cv3_blend_seedsets", "cv3_fold3short", "cv3_bias",
           "cv3_unc", "cv3_tune", "cv3_recency", "cv3_ab_split", "exp_features", "exp_stack", "exp_press",
           "diag_mirror_premise", "diag_distance_daytype", "diag_sameday_split", "diag_aging",
           "diag_alignment_outage", "diag_snow_count", "diag_snow", "diag_ab_missing", "rejudge_tiers", "cv3_acenter",
           "train_final_ab", "diag_judge_power", "cv3_nobr10", "cv3_nbr", "cv3_e3check", "check_availability",
           "gfs_grib", "gfs_features", "fetch_gfs", "cv3_gfs", "cv3_g2", "holidays_kr", "lowdemand_features", "cv3_h", "fetch_gfs_vars", "cv3_g3", "gefs_features", "fetch_gefs_spr", "cv3_g4", "cv3_p2", "make_p2_submission", "cv3_p1", "make_p1_submission", "fetch_gefs_avg", "cv3_g5", "cv3_p3", "make_p3_submission", "diag_p3_threads", "cv3_p4", "cv3_p5", "cv3_p6", "cv3_p8", "make_p8_submission", "cv3_p9", "cv3_p11", "cv3_p12", "cv3_p13", "make_p13_submission", "cv3_p14", "make_p14_submission", "site_ratio", "cv3_p15", "make_p15_submission", "cv3_p16", "make_p16_submission", "cv3_p17", "make_p17_submission", "cv3_p20", "cv3_p21", "make_p21_submission", "cams_grib", "cams_features", "fetch_cams", "cv3_p22", "run_all"]


# ---------------------------------------------------------------- A·B 전용 모델
def ab_tests(train_src: dict, PR: dict, sites: pd.DataFrame) -> None:
    import cv3_ab_split as AB
    fa_, fb_ = P.feats_for({**E4, "source": "A"}), P.feats_for({**E4, "source": "B"})

    def feats_ok():
        bad = [c for c in fa_ if c.startswith("wb_") or c in ("ghi_cs_clr_b", "cloud_abdiff")] + \
              [c for c in fb_ if c.startswith("wa_") or c in ("ghi_cs_clr_a", "cloud_abdiff")]
        assert not bad, f"다른 제공사 피처 섞임: {bad}"
        assert set(fa_) | set(fb_) == set(P.feats_for(E4)), "A·B 전용 합집합이 E4 피처와 다름"
        return passed(f"A {len(fa_)}개, B {len(fb_)}개")
    record("A·B 전용: 다른 제공사 피처 없음, 합집합 = E4 피처", "통과", feats_ok)
    for src, ff in (("A", fa_), ("B", fb_)):
        cfg = {**E4, "source": src}
        record(f"누출: {src} 전용, 학습 데이터 + 제출용 추론 데이터, 기준 17:00", "통과",
               lambda cfg=cfg, ff=ff: (P.check_no_leak(ff, cfg, {"src": train_src}, PR, where="selftest"), passed())[1])

    def synth_flags():                               # A 예보가 12시에 빠진 관측소 1개 + B 정상
        ts = pd.date_range("2024-06-01 01:00", "2024-06-03 00:00", freq="h", tz="Asia/Seoul").as_unit("us")
        t0 = pd.Timestamp("2024-06-01 12:00", tz="Asia/Seoul")
        fa = pd.concat([pd.DataFrame({"wa_station": "WA_T", "round": r, "ts": ts,
                                      **{c: 1.0 for c in P.WA_BASE + [P.PRESS]}}) for r in (10, 17)])
        fa = fa[fa.ts != t0]
        fb = pd.concat([pd.DataFrame({"wb_station": "WB_T", "round": r, "ts": ts, **{c: 2.0 for c in P.WB_BASE}})
                        for r in (10, 17)])
        fc = {r: (P.prep_station(fa, "wa_station", P.WA_BASE + [P.PRESS], r)[0],
                  P.prep_station(fb, "wb_station", P.WB_BASE, r)[0]) for r in P.ROUNDS}
        st = pd.DataFrame({"site_id": ["PV_T"], "capacity_kw": [100.0], "lat": [36.5], "lon": [127.5],
                           "wa_station": ["WA_T"], "wb_station": ["WB_T"]})
        fr = P.site_frame(pd.DataFrame({"site_id": "PV_T", "ts": ts}), st, fc, 17)
        fr = fr[fr.ts.dt.hour != 0]                  # 00시(대상일 마지막 시각)는 lead1이 정의상 없어 항상 표시 — 밤이라 학습 행 아님
        flagged = list(fr.ts[fr.a_src_missing].dt.hour)
        assert flagged == [11, 12], f"A 빈칸 표시 시각 {flagged} (기대 11시=ts+1 운량 빔, 12시=A 빔)"
        assert not fr.b_src_missing.any(), "B는 빈칸이 없는데 표시됨"
        assert float(fr.loc[fr.ts == t0, "wa_cloud"].iloc[0]) == 2.0, "E4용 A↔B 대체가 동작하지 않음"
        return passed("A 빔 12시 + ts+1 운량 빔 11시만 표시(00시 제외), E4용 대체(B 값)는 그대로")
    record("A·B 전용: 빈칸 표시(합성 데이터) — 대체 전 기준, E4 값은 그대로", "통과", synth_flags)

    def real_mask():                                 # 실제 학습 구간(2022-06 이전)에서 A 전용 학습 행에 빈 행 0개
        gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
        gen["ts"] = gen.ts.dt.as_unit("us")
        gen = gen[gen.ts < pd.Timestamp("2022-06-01 01:00", tz="Asia/Seoul")]
        F = P.train_frames(gen, sites, P.load_forecasts("train"), P.load_smp_train())
        out = []
        for src in ("A", "B"):
            miss = AB.src_missing(F, src)
            tr = ~F[17].exclude.to_numpy() & ~miss
            assert not miss[tr].any()
            out.append(f"{src} 빈 행 {int(miss.sum())}개 제외")
        assert int(AB.src_missing(F, "A").sum()) > 0, "실제 데이터에 A 빈 행이 있어야 시험이 의미 있음"
        return passed(", ".join(out))
    record("A·B 전용: 실제 학습 데이터에서 학습 행에 빈 행 0개", "통과", real_mask)

    def comb():
        e4, a, b = np.array([10.0, 10.0, 10.0]), np.array([20.0, 20.0, 20.0]), np.array([30.0, 30.0, 30.0])
        am, bm = np.array([False, True, True]), np.array([False, False, True])
        got = AB.combine(e4, a, b, am, bm)
        assert np.allclose(got, [17.5, 15.0, 10.0]), f"{got}"
        return passed("정상 17.5, A 빔 15.0, 둘 다 빔 10.0(=E4)")
    record("A·B 전용: 결합 0.5·E4+0.25·A′+0.25·B′, 빈 행은 E4", "통과", comb)


# ---------------------------------------------------------------- A 중심 모델
# 지정한 B 열 (사용자 지정: wb_cloud·wb_precip_prob 계열 중 E4에 있는 열). ghi_cs_clr_b는 wb_가 아니라 따로 확인.
ACEN_B = ["wb_cloud", "wb_cloud_m2", "wb_cloud_lead1", "wb_cloud_day", "wb_cloud_fleet",
          "wb_cloud_r10", "wb_cloud_m2_r10", "wb_cloud_lead1_r10", "wb_cloud_day_r10", "wb_cloud_fleet_r10",
          "wb_cloud_m2_d", "wb_precip_prob", "wb_precip_prob_m2", "wb_precip_prob_r10", "wb_precip_prob_m2_r10"]


def acen_extra_wb(feats: list[str]) -> list[str]:
    return [c for c in feats if c.startswith("wb_") and c not in ACEN_B]


def acenter_tests(train_src: dict, PR: dict) -> None:
    import cv3_acenter as AC
    e4, ff = P.feats_for(E4), P.feats_for(AC.CFG)

    def feats_ok():
        bad = acen_extra_wb(ff)
        assert not bad, f"지정한 B 열 외의 wb_* 있음: {bad}"
        wb = [c for c in ff if c.startswith("wb_")]
        assert sorted(wb) == sorted(ACEN_B), f"지정한 B 열 중 빠진 것: {sorted(set(ACEN_B) - set(wb))}"
        assert "ghi_cs_clr_b" in ff, "ghi_cs_clr_b 없음"
        assert [c for c in e4 if not c.startswith("wb_")] == [c for c in ff if not c.startswith("wb_")], \
            "A·공통 피처가 E4와 다름"
        return passed(f"{len(ff)}개 = wb_* {len(wb)}개 + A·공통 {len(ff) - len(wb)}개(E4와 같음, ghi_cs_clr_b 포함)")
    record("A 중심: 지정한 B 열 외의 wb_* 없음, A·공통 피처 = E4", "통과", feats_ok)

    def injected():                                  # 일부러 넣은 오류: 지정 외 wb_temp를 섞으면 위 검사가 잡는지
        bad = acen_extra_wb(ff + ["wb_temp"])
        assert not bad, f"지정한 B 열 외의 wb_* 있음: {bad}"
        return passed()
    record("A 중심(일부러 넣음): 지정 외 wb_temp 섞음", "실패", injected)
    record("누출: A 중심, 학습 데이터 + 제출용 추론 데이터, 기준 17:00", "통과",
           lambda: (P.check_no_leak(ff, AC.CFG, {"src": train_src}, PR, where="selftest"), passed())[1])


def nobr10_bad(feats: list[str]) -> list[str]:
    return [c for c in feats if c.startswith("wb_") and (c.endswith("_r10") or c.endswith("_d"))]


def nobr10_tests(train_src: dict, PR: dict) -> None:
    import cv3_nobr10 as NB
    e4, ff = P.feats_for(E4), P.feats_for(NB.CFG)

    def feats_ok():
        bad = nobr10_bad(ff)
        assert not bad, f"B round 10 관련 열이 남음: {bad}"
        assert ff == [c for c in e4 if c not in set(NB.DROP)], "E4에서 뺀 열 외의 차이 있음"
        assert len(NB.DROP) == 23 and len(ff) == 61, f"뺀 열 {len(NB.DROP)}개, 남은 열 {len(ff)}개"
        return passed(f"{len(ff)}개 = E4 {len(e4)}개 − {len(NB.DROP)}개")
    record("E4-noBr10: wb_*_r10·wb_*_d 없음, 나머지는 E4와 같은 순서", "통과", feats_ok)

    def injected():                                  # 일부러 넣은 오류: wb_cloud_r10을 다시 섞으면 위 검사가 잡는지
        bad = nobr10_bad(ff + ["wb_cloud_r10"])
        assert not bad, f"B round 10 관련 열이 남음: {bad}"
        return passed()
    record("E4-noBr10(일부러 넣음): wb_cloud_r10 섞음", "실패", injected)

    def unknown_col():                               # 피처 목록에 없는 열을 빼라고 하면 오류로 멈춰야 함
        try:
            P.feats_for({**E4, "drop_cols": ["wb_없는열_r10"]})
        except ValueError as e:
            return passed(str(e)[:60])
        return "실패", "오류 없이 지나감"
    record("drop_cols: 피처 목록에 없는 열을 지정하면 오류", "통과", unknown_col)
    record("누출: E4-noBr10, 학습 데이터 + 제출용 추론 데이터, 기준 17:00", "통과",
           lambda: (P.check_no_leak(ff, NB.CFG, {"src": train_src}, PR, where="selftest"), passed())[1])


def nbr_tests(train_src: dict, PR: dict) -> None:
    """지역 문맥 (반경 50 km 이웃 지점 _m2 운량 평균, 자기 − 이웃)."""
    import copy
    import cv3_nbr as NB
    e4, ff = P.feats_for(E4), P.feats_for(NB.CFG)
    new = P.NBR + [c + "_r10" for c in P.NBR]

    def feats_ok():
        assert set(ff) - set(e4) == set(new) and set(e4) <= set(ff), f"추가 열 {sorted(set(ff) - set(e4))}"
        assert len(ff) == 92, f"{len(ff)}개"
        return passed(f"{len(ff)}개 = E4 {len(e4)}개 + {len(new)}개")
    record("지역 문맥: 피처 = E4 + nbr·nbrdiff × A/B × round 17/10", "통과", feats_ok)

    def values():                                    # 평가 구간 A 예보로 관측소 단위 값을 따로 계산해 비교 (임의 200칸)
        fa = pd.read_parquet(f"{P.PROC}/forecast_wa_test.parquet")
        d, _ = P.prep_station(fa, "wa_station", P.WA_BASE + [P.PRESS], 17, nbr=True)
        s = pd.read_csv(f"{P.RAW}/sites.csv").groupby("wa_station")[["lat", "lon"]].median()
        la, lo = np.radians(s.lat), np.radians(s.lon)
        piv = d.pivot(index="wa_station", columns="ts", values="wa_cloud_m2")
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(d), 200)
        bad = 0
        for i in idx:
            r = d.iloc[i]
            dist = 6371.0 * 2 * np.arcsin(np.sqrt(np.sin((la - la[r.wa_station]) / 2) ** 2 + np.cos(la) * np.cos(
                la[r.wa_station]) * np.sin((lo - lo[r.wa_station]) / 2) ** 2))
            nb = dist[(dist <= P.NBR_KM) & (dist.index != r.wa_station)].index
            v = piv.loc[nb, r.ts].dropna()
            exp = v.mean() if len(v) else np.nan
            if not (np.isclose(exp, r.wa_cloud_nbr, equal_nan=True)
                    and np.isclose(r.wa_cloud_m2 - exp, r.wa_cloud_nbrdiff, equal_nan=True)):
                bad += 1
        assert bad == 0, f"200칸 중 {bad}칸 다름"
        return passed("200칸 일치")
    record("지역 문맥: 이웃 평균·차이 값 = 따로 계산한 값 (평가 구간 A, 임의 200칸)", "통과", values)

    def no_nbr():                                    # sites.csv에 없는 합성 지점은 이웃이 없어 NaN
        d, _ = P.prep_station(synth_forecast(), "wa_station", ["wa_cloud", "wa_temp"], 17, nbr=True)
        assert d.wa_cloud_nbr.isna().all(), "합성 지점에 이웃 값이 있음"
        return passed()
    record("지역 문맥: 위치 모르는 지점은 이웃 없음(NaN)", "통과", no_nbr)

    def default_no_distance():                       # 기본값(nbr=False)은 station_neighbors를 부르지 않아야 함
        orig = P.station_neighbors

        def boom(*_a, **_k):
            raise AssertionError("station_neighbors 호출됨")
        P.station_neighbors = boom
        try:
            d, _ = P.prep_station(synth_forecast(), "wa_station", ["wa_cloud", "wa_temp"], 17)
            assert d[["wa_cloud_nbr", "wa_cloud_nbrdiff"]].isna().all().all(), "기본값인데 지역 문맥 값이 있음"
            try:                                     # 같은 감시로 nbr=True는 잡히는지 (감시가 실제로 작동하는지)
                P.prep_station(synth_forecast(), "wa_station", ["wa_cloud", "wa_temp"], 17, nbr=True)
                return "실패", "nbr=True인데 station_neighbors 호출이 감지되지 않음"
            except AssertionError:
                pass
        finally:
            P.station_neighbors = orig
        return passed("기본값: 호출 없음·NaN / nbr=True: 호출 감지")
    record("E4 경로: prep_station 기본값은 지점 간 거리(station_neighbors)를 계산하지 않음", "통과", default_no_distance)

    def train_final_path():                          # train_final.test_frames로 만든 제출용 추론 데이터
        assert not PR.get("nbr"), "train_final 경로 프레임의 nbr 표시가 True"
        n = sum(int(PR[r][P.NBR].notna().to_numpy().sum()) for r in P.ROUNDS)
        assert n == 0, f"train_final 경로 프레임에 지역 문맥 값 {n}칸"
        return passed("nbr 표시 False, 지역 문맥 열 전부 NaN")
    record("E4 경로: train_final 제출용 추론 데이터에 지역 문맥 값 없음", "통과", train_final_path)

    def guard(feats, nbr_flag):
        try:
            P.require_nbr_frames(feats, {"src": train_src, "nbr": nbr_flag})
        except ValueError as e:
            return "실패", str(e)[:70]
        return passed()
    record("지역 문맥 피처 + nbr 없이 만든 프레임 → 학습 전 오류", "실패", lambda: guard(ff, False))
    record("지역 문맥 피처 + nbr=True 프레임 → 통과", "통과", lambda: guard(ff, True))
    record("E4 피처 + nbr 없이 만든 프레임 → 통과", "통과", lambda: guard(e4, False))
    # 이 검사 전용 추론 데이터: 평가 구간 예보를 nbr=True로 (train_final 경로 PR은 지역 문맥 열이 NaN이라 원천 시각이 고정값으로 잡힘)
    PR_nbr = {"src": P.src_maps(P.load_forecasts("test", nbr=True)["src"]), "nbr": True}

    def leak_nbr():
        s = PR_nbr["src"]["both"]
        unreg = [c for c in new if s.get(c) is None]
        assert not unreg, f"추론 데이터 지역 문맥 열 원천 시각이 고정값(미계산): {unreg}"
        P.check_no_leak(ff, NB.CFG, {"src": train_src}, PR_nbr, where="selftest")
        return passed("추론 nbr=True, " + ", ".join(f"{c} {LC.fmt_minutes(s[c])}" for c in new))
    record("누출: 지역 문맥, 학습 데이터 + 제출용 추론 데이터, 기준 17:00", "통과", leak_nbr)

    def injected():                                  # 일부러 넣은 누출: 이웃 값을 대상일 10시 발행 예보로 계산했다고 등록
        bad = copy.deepcopy(train_src)
        bad["both"]["wa_cloud_nbr"] = 1440 + 600
        P.check_no_leak(ff, NB.CFG, {"src": bad}, where="selftest")
        return passed()
    record("누출(일부러 넣음): 이웃 값 원천 시각 = 대상일 10:00", "실패", injected)


# ---------------------------------------------------------------- 평가 구간 가용성 (R5)
LAG = "energy_lag_d1"                                # 일부러 만든 피처 (평가 구간에 실적이 없어 쓸 수 없음)


def lag_energy(gen: pd.DataFrame, fr: pd.DataFrame) -> np.ndarray:
    """전날 같은 시각 실적 (대상일 18~24시 행은 이틀 전 같은 시각 → 원천 시각 최대 D-1 17:00). fr 행 순서."""
    h = fr.ts.dt.hour.replace(0, 24).to_numpy()
    q = pd.DataFrame({"site_id": fr.site_id.to_numpy(),
                      "ts": fr.ts - pd.to_timedelta(np.where(h <= 17, 24, 48), unit="h")})
    return q.merge(gen[["site_id", "ts", "energy"]], on=["site_id", "ts"], how="left").energy.to_numpy()


def avail_tests(train_src: dict, PR: dict, sites: pd.DataFrame) -> None:
    import check_availability as CA
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    F = P.train_frames(gen[gen.ts < pd.Timestamp("2022-06-01 01:00", tz="Asia/Seoul")], sites,
                       P.load_forecasts("train"), P.load_smp_train())
    mask = ~F[17].exclude.to_numpy()
    feats, kinds = P.feats_for(E4), P.kind_map_for(E4)
    (tr, pr), = P.frame_pairs(E4, F, PR)
    Xtr, Xev = tr.loc[mask, feats], pr[feats]
    site, used = pr.site_id.to_numpy(), pr.elev.to_numpy() > 0
    del tr, pr
    lag = lag_energy(gen, F[17])[mask]
    h = F[17].ts.dt.hour.replace(0, 24).to_numpy()
    lag_src = int(np.max(np.where(h <= 17, h * 60 - 1440, h * 60 - 2880)))   # 원천 시각 (대상일 0시 기준 분)
    Xtr_l = Xtr.assign(**{LAG: lag})
    nan_ev, zero_ev = np.full(len(Xev), np.nan, dtype=lag.dtype), np.zeros(len(Xev), dtype=lag.dtype)
    kind_a = {**kinds, LAG: ("forecast_A",)}       # 일부러 틀린 등록

    def run(xtr, xev, kd):
        res, rep = check_eval_availability(xtr, xev, kinds=kd, ev_site=site, ev_used=used)
        return res, dict(zip(rep.feature, rep.status)), rep.set_index("feature")

    def only_fail(res, st, feat, code):              # 실패가 그 피처의 그 코드 하나뿐인지
        bad = {f: s for f, s in st.items() if "FAIL" in s}
        return list(bad) == [feat] and code in bad[feat] and len(res.errors) == 1, bad

    cfg1 = {**E4, "extra": [LAG], "extra_src": {LAG: lag_src}, "extra_kind": {LAG: ("actual_energy",)}}

    def t1():
        try:                                         # 원천 시각 검사로는 못 잡는 피처인지 먼저 확인
            LC.assert_no_leak(P.feats_for(cfg1), {**train_src["both"], LAG: lag_src}, "17:00")
        except AssertionError as e:
            return "다름", f"원천 시각 검사에서 먼저 걸림: {str(e).splitlines()[0]}"
        try:
            P.check_no_leak(P.feats_for(cfg1), cfg1, {"src": train_src}, PR, where="selftest")
        except AssertionError as e:
            ln = str(e).splitlines()
            if not ln[0].startswith("[원천 종류 검사 실패]"):
                return "다름", ln[0]
            return "실패", f"원천 시각 {LC.fmt_minutes(lag_src)} 통과, 원천 종류에서 실패: {ln[1].strip()}"
        return passed()
    record("가용성(일부러 넣음): 전날 같은 시각 실적 lag, 원천 actual_energy 등록 → 정적 검사", "실패", t1)

    def t2():
        res, st, rep = run(Xtr_l, Xev.assign(**{LAG: nan_ev}), kind_a)
        ok, bad = only_fail(res, st, LAG, "F3")
        return ("실패(F3)", f"{LAG} 평가 결측률 {rep.eval_nan[LAG]:.1%}") if ok else ("다름", f"실패 피처 {bad}")
    record("가용성(일부러 넣음): 같은 lag를 forecast_A로 잘못 등록, 평가 구간 NaN", "실패(F3)", t2)

    def t3():
        res, st, rep = run(Xtr_l, Xev.assign(**{LAG: zero_ev}), kind_a)
        w2 = [w for w in res.warnings if w.startswith("W2")]
        if res.ok and w2 and LAG in w2[0] and "W2" in st[LAG]:
            return "통과(경고 W2)", (f"{LAG} 최빈값 비율 학습 {rep.train_top_share[LAG]:.1%} → "
                                    f"평가 {rep.eval_top_share[LAG]:.1%} (W2 {w2[0].count('(최빈값')}개)")
        return "다름", f"실패 {res.errors[:1]}, 경고 {[w[:80] for w in res.warnings]}"
    record("가용성(일부러 넣음): 위 lag의 평가 구간을 0으로 채움 → W2 경고 목록", "통과(경고 W2)", t3)

    x4 = "wa_cloud_copy"

    def t4():
        res, st, _ = run(Xtr.assign(**{x4: Xtr.wa_cloud}), Xev.assign(**{x4: Xev.wa_cloud}), kinds)
        ok, bad = only_fail(res, st, x4, "F2")
        return ("실패(F2)", res.errors[0][:100]) if ok else ("다름", f"실패 피처 {bad}")
    record("가용성(일부러 넣음): 원천 종류 미등록 피처", "실패(F2)", t4)

    drop = feats[len(feats) // 2]

    def t5():
        res, st, _ = run(Xtr, Xev.drop(columns=[drop]), kinds)
        ok, bad = only_fail(res, st, drop, "F1")
        return ("실패(F1)", res.errors[0][:100]) if ok else ("다름", f"실패 피처 {bad}")
    record(f"가용성(일부러 넣음): 평가 구간 행렬에서 피처 1개({drop}) 삭제", "실패(F1)", t5)

    def t6():                                        # train_final과 같은 경로 (check_availability.availability)
        res = CA.availability(E4, F, PR, mask, out=None)
        return f"실패 {len(res.errors)}개", f"경고 {len(res.warnings)}건 " + " / ".join(w[:50] for w in res.warnings)
    record("가용성: E4 그대로 (학습 행 ~2022-05, 평가 구간 전체)", "실패 0개", t6)

    import cv3_p12 as B12                            # [P12] 지연 5열 (B 예보 round 17, 원천 −420·forecast_B), 실제 학습·평가 프레임 행으로
    wb = sites.set_index("site_id").wb_station
    ltr = B12.lag_values(F[17].site_id.map(wb).to_numpy(), F[17].ts, B12.load_round("train", 17))
    lev = B12.lag_values(PR[17].site_id.map(wb).to_numpy(), PR[17].ts, B12.load_round("test", 17))
    Xtr_b = Xtr.assign(**{c: ltr[c][mask] for c in B12.LAG_FEATS})
    Xev_b = Xev.assign(**{c: lev[c] for c in B12.LAG_FEATS})
    kinds_b = {**kinds, **{c: B12.LAG_KIND for c in B12.LAG_FEATS}}

    def t7():
        res, st, rep = run(Xtr_b, Xev_b, kinds_b)
        lag_bad = {c: st[c] for c in B12.LAG_FEATS if st[c] != "OK"}
        if res.errors or lag_bad or any(any(c in w for c in B12.LAG_FEATS) for w in res.warnings):
            return "다름", f"실패 {res.errors[:1]}, 지연 열 상태 {lag_bad}"
        return passed("지연 5열 실패·경고 없음, 결측률 학습/평가(태양고도>0) " + ", ".join(
            f"lag{k} {rep.train_nan[c]:.2%}/{rep.eval_nan[c]:.2%}" for k, c in zip(B12.LAGS, B12.LAG_FEATS)))
    record("가용성: P12 지연 5열 (forecast_B 등록, 학습 ~2022-05·평가 구간 전체)", "통과", t7)

    def t8():
        c1 = B12.LAG_FEATS[0]
        res, st, _ = run(Xtr_b, Xev_b.assign(**{c1: np.full(len(Xev_b), np.nan)}), kinds_b)
        ok, bad = only_fail(res, st, c1, "F3")
        return ("실패(F3)", res.errors[0][:100]) if ok else ("다름", f"실패 피처 {bad}")
    record("가용성(일부러 넣음): P12 지연 열 lag1의 평가 구간을 NaN으로", "실패(F3)", t8)


# ---------------------------------------------------------------- GFS 피처 ([GFS], 저장본 없이 합성 값으로 시험)
def gfs_tests() -> None:
    import ast, datetime as dt, inspect
    import gfs_features as G
    from gfs_grib import window_start
    from validators import check_external_uniform
    base = {"src": {"both": {"x": -420}}}
    kind = {"z": ("external_gfs",)}

    def leak(extra_src, extra_kind):
        P.check_no_leak(["z"], {**E4, "extra_src": extra_src, "extra_kind": extra_kind}, base, where="selftest")
        return passed("원천 시각·종류 검사 통과")

    record("GFS: external_gfs, 원천 시각 −665", "통과", lambda: leak({"z": G.GFS_SRC_MIN}, kind))
    record("GFS(일부러 넣음): external_gfs, 원천 시각 −419", "실패", lambda: leak({"z": -419}, kind))
    record("GFS(일부러 넣음): 원천 시각 미등록", "실패", lambda: leak({}, kind))

    def other():
        probs = LC.kind_problems(["z"], {"z": ("external_other",)})
        return ("실패(F2)", probs[0][1]) if probs else ("다름", "알 수 없는 종류를 통과시킴")
    record("GFS(일부러 넣음): 등록 안 된 외부 종류 external_other", "실패(F2)", other)

    def uniform():
        ts = pd.date_range("2025-06-01 12:00", periods=2, freq="h", tz="Asia/Seoul").as_unit("us").repeat(2)
        fr = pd.DataFrame({"ts": ts, "same": [1.0, 1.0, 2.0, 2.0], "all_nan": [np.nan] * 4, "diff": [1.0, 2.0, 3.0, 3.0], "part": [1.0, np.nan, 2.0, 2.0]})
        bad = check_external_uniform(fr, ["same", "all_nan", "diff", "part"])
        return ("실패(F4)", f"걸린 열 {bad}") if bad == ["diff", "part"] else ("다름", f"걸린 열 {bad}")
    record("GFS(일부러 넣음): 같은 시각에 발전소마다 다른 값", "실패(F4)", uniform)

    def mapping():
        ts = pd.DatetimeIndex(["2025-06-02 06:00", "2025-06-02 20:00", "2025-06-03 00:00"], tz="Asia/Seoul").as_unit("us")
        day, h, f = G.time_index(ts)
        assert (day == pd.Timestamp("2025-06-02")).all(), f"대상일 {day}"
        assert h.tolist() == [6, 20, 24] and f.tolist() == [21, 35, 39], f"h {h}, f {f}"
        got = G.has_run(pd.DatetimeIndex(["2021-03-23", "2021-03-24", "2021-06-15", "2022-12-01", "2023-01-21", "2023-05-02", "2026-05-31", "2026-06-01"]))
        assert got.tolist() == [False, True, False, False, False, False, True, False], f"실행 있음 {got}"
        return passed("ts 6→f021, ts 20→f035, 자정→전날 대상일, 늦은 4일·범위 밖 없음")
    record("GFS: 시각 대응과 실행 유무", "통과", mapping)

    def hourly():
        rng = np.random.default_rng(42)
        truth = {f: rng.uniform(1, 900, (2, 3)) for f in range(19, 36)}
        A = np.stack([np.mean([truth[x] for x in range(window_start(f) + 1, f + 1)], axis=0) for f in range(20, 36)])
        want = np.array([truth[15 + h].mean() for h in G.HOURS])
        got = G.hourly_box(A)
        assert np.allclose(got, want, atol=1e-9), f"복원 차이 {np.abs(got - want).max()}"
        low = np.zeros((16, 2, 3))
        low[0] = 10.0                                # f020이 크고 f021이 0이면 ts 6 = 3·0 − 2·10 < 0
        assert G.hourly_box(low)[0] == 0.0, "0 미만을 자르지 않음"
        return passed("f024→f025·f030→f031 경계 포함 복원, 0 미만은 0")
    record("GFS: 시간 평균 차분", "통과", hourly)

    def table_cols():
        d1, d2 = dt.date(2025, 6, 1), dt.date(2025, 6, 2)
        tab = pd.DataFrame([[float(h) for h in G.HOURS], [100.0 + h for h in G.HOURS]], index=[d1, d2], columns=G.HOURS)
        ts = pd.DatetimeIndex(["2025-06-01 05:00", "2025-06-01 06:00", "2025-06-01 20:00", "2025-06-01 21:00", "2025-06-02 00:00",
                               "2025-06-02 12:00", "2025-06-03 12:00"], tz="Asia/Seoul").as_unit("us")
        c = G.gfs_columns(ts, tab)
        na = lambda x: bool(np.isnan(x))
        assert na(c["gfs_sw"][0]) and c["gfs_sw"][1] == 6 and c["gfs_sw"][2] == 20 and na(c["gfs_sw"][3]) and na(c["gfs_sw"][4]), "gfs_sw 범위"
        assert c["gfs_sw_lead1"][0] == 6 and c["gfs_sw_lead1"][1] == 7 and na(c["gfs_sw_lead1"][2]) and na(c["gfs_sw_lead1"][4]), "ts+1"
        assert all(c["gfs_sw_day"][i] == 12.5 and c["gfs_sw_dmax"][i] == 15 and c["gfs_sw_dmin"][i] == 10 for i in range(5)), "일 요약 ts 10~15"
        assert c["gfs_sw"][5] == 112 and c["gfs_sw_day"][5] == 112.5, "둘째 대상일"
        assert all(na(c[k][6]) for k in G.GFS_FEATS), "실행 없는 대상일이 NaN이 아님"
        ghi = P.ghi_clear_hourly(ts[1:2], G.LAT_C, G.LON_C)
        assert abs(float(c["gfs_kt"][1]) - float(G.kt_ratio(np.array([6.0]), ghi.astype("float64"))[0])) < 1e-6, "gfs_kt가 고정 중심 값이 아님"
        want = G.expected_nan(ts[:6])                # 마지막 행은 합성 표에 없는 대상일이라 뺀다
        for k in G.GFS_FEATS:
            assert np.array_equal(np.isnan(c[k][:6]), want[k]), f"{k} 결측 위치가 설계와 다름"
        return passed("ts 20의 ts+1 NaN, 대상일을 넘지 않음, ts 10~15만")
    record("GFS: ts+1·일 요약", "통과", table_cols)

    def kt():
        assert list(inspect.signature(G.kt_ratio).parameters) == ["sw", "ghi"], "좌표 인자가 있음"
        got = G.kt_ratio(np.array([30.0, 1000.0, 300.0]), np.array([10.0, 100.0, 600.0]))
        assert np.allclose(got, [0.6, 3.0, 0.5]), f"{got}"
        assert (G.LAT_C, G.LON_C) == (36.0, 127.5), "중심 좌표"
        return passed("좌표 인자 없음, 분모 하한 50, 상한 3.0, 중심 36.0·127.5")
    record("GFS: 청천 비율 고정 중심", "통과", kt)

    def no_network():
        bad = []
        for name in ("gfs_features.py", "gfs_grib.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            for n in ast.walk(tree):
                mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                bad += [f"{name}:{m}" for m in mods if m.split(".")[0] in ("http", "urllib", "socket", "requests", "ssl", "ftplib", "aiohttp")]
                if isinstance(n, ast.Attribute) and n.attr == "read_csv" and name == "gfs_features.py":
                    bad.append(f"{name}:read_csv")
        return ("다름", str(bad)) if bad else passed("네트워크 import 없음, 표 파일(sites.csv 등) 읽기 없음")
    record("GFS: 피처 경로에 네트워크·발전소 자료 읽기 없음", "통과", no_network)

    # ---- [G2] 권역 청천 비율 (합성 값)
    record("G2: 권역 표 (겹침·점 수·고정 중심)", "통과", lambda: passed(G.check_regions()))

    def capitals():
        masks, (lat, lon) = G.region_masks(), G.grid_axes()
        want = {k: 0 for k in G.G2_FEATS}
        for la, lo, k in G.G2_CAPITALS.values():
            assert masks[k][int(np.abs(lat - la).argmin()), int(np.abs(lon - lo).argmin())], f"{la},{lo}이 {k}에 없음"
            want[k] += 1
        assert sum(want.values()) == 17 and all(want.values()), f"{want}"
        return passed(f"17곳 일치, 권역별 {list(want.values())}")
    record("G2: 시·도청 소재지 → 기대 권역", "통과", capitals)

    def direction():
        lat, lon = G.grid_axes()
        la = np.repeat(lat[None, :, None], 16, axis=0) * np.ones((16, 25, 21))
        lo = np.repeat(lon[None, None, :], 16, axis=0) * np.ones((16, 25, 21))
        want_la = [37.625, 37.875, (27 * 36.5 + 2 * 37.0) / 29, 35.125, (42 * 35.375 + 24 * 36.625) / 66, 33.375]
        want_lo = [126.875, 128.5, (27 * 127.0 + 2 * 127.875) / 29, 126.875, (42 * 128.75 + 24 * 128.875) / 66, 126.5]
        assert np.allclose(G.hourly_regions(la), np.tile(want_la, (len(G.HOURS), 1)), atol=1e-9), "위도 방향이 다름"
        assert np.allclose(G.hourly_regions(lo), np.tile(want_lo, (len(G.HOURS), 1)), atol=1e-9), "경도 방향이 다름"
        return passed("위도·경도 값을 넣은 합성 A의 권역 평균이 손 계산과 같음")
    record("G2: 격자 방향 (행 뒤집힘 방지)", "통과", direction)

    days = [dt.date(2025, 6, 1), dt.date(2025, 6, 2)]
    tabs = {k: pd.DataFrame([[10.0 * (j + 1) + h for h in G.HOURS], [200.0 * (j + 1) + h for h in G.HOURS]], index=days, columns=G.HOURS)
            for j, k in enumerate(G.G2_FEATS)}

    def ratio():
        ts = pd.DatetimeIndex(["2025-06-01 05:00", "2025-06-01 12:00", "2025-06-02 13:00", "2025-06-03 12:00"], tz="Asia/Seoul").as_unit("us")
        c = G.region_columns(ts, tabs)
        for j, k in enumerate(G.G2_FEATS):
            ghi = P.ghi_clear_hourly(ts[1:3], *G.G2_REGIONS[k]["center"]).astype("float64")
            want = G.kt_ratio(np.array([10.0 * (j + 1) + 12, 200.0 * (j + 1) + 13]), ghi)
            assert np.allclose(c[k][1:3], want, atol=1e-5), f"{k}: {c[k][1:3]} vs {want}"
            assert np.isnan(c[k][0]) and np.isnan(c[k][3]), f"{k}: 범위 밖이 NaN이 아님"
        ghi_j = float(P.ghi_clear_hourly(ts[1:2], *G.G2_REGIONS["gfs_kt_jeju"]["center"])[0])
        ghi_s = float(P.ghi_clear_hourly(ts[1:2], *G.G2_REGIONS["gfs_kt_sudo"]["center"])[0])
        assert ghi_j != ghi_s, "권역 중심이 분모에 쓰이지 않음"
        return passed("권역 고정 중심의 청천 일사로 나눔, 범위 밖 NaN")
    record("G2: 권역 비율 값", "통과", ratio)

    def frame_same():
        ts = pd.DatetimeIndex(["2025-06-01 05:00", "2025-06-01 12:00", "2025-06-02 13:00"], tz="Asia/Seoul").as_unit("us").repeat(3)
        base_fr = pd.DataFrame({"site_id": ["PV1", "PV2", "PV3"] * 3, "ts": ts, "gfs_kt": [np.nan] * 3 + [0.5] * 6})
        FR = {17: base_fr.copy(), 10: base_fr.copy()}
        G.attach_g2(FR, tabs, "selftest")
        assert list(FR[17].columns) == ["site_id", "ts", "gfs_kt", *G.G2_FEATS], "열 순서"
        assert list(FR[10].columns) == ["site_id", "ts", "gfs_kt"], "round 10 프레임을 건드림"
        bad = check_external_uniform(FR[17], G.G2_FEATS)
        assert not bad, f"F4에 걸림 {bad}"
        wrong = {17: base_fr.assign(gfs_kt=0.5), 10: base_fr.copy()}
        try:
            G.attach_g2(wrong, tabs, "selftest")
        except AssertionError:
            return passed("F4 통과, 결측 위치가 gfs_kt와 같음, 다르면 멈춤")
        return "다름", "결측 위치가 달라도 통과함"
    record("G2: 같은 시각 같은 값·결측 위치", "통과", frame_same)

    def g1_same():
        from cv3_fx import FX_FEATS, make_cfg
        A = np.random.default_rng(7).uniform(0, 900, (16, 25, 21))
        got = np.array([G.hour_grid(A, h).mean() for h in G.HOURS])
        assert np.array_equal(got, G.hourly_box(A)), "권역 차분이 G1과 다름"
        assert G.GFS_FEATS == ["gfs_sw", "gfs_sw_lead1", "gfs_sw_day", "gfs_sw_dmax", "gfs_sw_dmin", "gfs_kt"], "G1 열 목록"
        base = make_cfg({f: -420 for f in FX_FEATS})
        g1 = {**base, "extra": list(base["extra"]) + G.GFS_FEATS}
        f1, f2 = P.feats_for(g1), P.feats_for({**g1, "extra": list(g1["extra"]) + G.G2_FEATS})
        assert len(f1) == 157 and len(f2) == 163 and f2[:157] == f1 and f2[157:] == G.G2_FEATS, f"{len(f1)}, {len(f2)}"
        return passed("차분 일치, 앞 157개 열 이름·순서가 G1과 같고 권역 6개가 뒤에 붙음")
    record("G2: G1 불변", "통과", g1_same)

    def power():
        import train_final as TF
        assert [TF.power_gate(x) for x in (True, False, None)] == ["진행", "멈춤", "경고"], "시작 판단"
        assert [TF.power_watch(lambda v=x: v)() for x in (True, None, False)] == [True, True, False], "학습 중 감시"
        return passed("연결 진행, 배터리 멈춤, 모름 경고만. 감시는 배터리에서만 False")
    record("전원: 알 수 없음은 경고만, 배터리는 멈춤 (train_final)", "통과", power)

    # ---- [H] 저수요일 피처 (합성 값, 저장본 없이)
    import lowdemand_features as L

    def h_boundary():
        ts = pd.DatetimeIndex(["2025-05-31 00:00", "2025-05-31 01:00", "2025-06-02 00:00", "2025-06-02 01:00",     # 금→토, 일→월 경계
                               "2025-06-03 01:00", "2025-06-04 00:00", "2025-06-04 01:00"], tz="Asia/Seoul").as_unit("us")   # 2025-06-03 평일 휴일
        got = L.low_flag(ts).tolist()
        assert got == [0, 1, 1, 0, 1, 1, 0], f"{got}"
        return passed("토 00:00→0, 토 01:00→1, 월 00:00→1, 월 01:00→0, 평일 휴일 당일 01:00→1, 다음 날 00:00→1, 01:00→0")
    record("H: 대상일 경계", "통과", h_boundary)

    def h_calendar():
        ts = pd.DatetimeIndex(["2025-05-05 12:00", "2025-05-06 12:00", "2025-03-01 12:00", "2025-03-03 12:00",     # 평일 공휴일, 대체공휴일, 토 공휴일, 대체공휴일
                               "2025-10-10 12:00", "2026-05-01 12:00", "2025-05-01 12:00", "2024-05-01 12:00", "2025-04-30 12:00"], tz="Asia/Seoul").as_unit("us")
        got = L.low_flag(ts).tolist()
        assert got == [1, 1, 1, 1, 0, 1, 0, 0, 0], f"{got}"
        return passed("평일·대체 공휴일 1, 토 공휴일 중복 없이 1, 2025-10-10은 0, 2026-05-01은 1, 이전 해 5/1은 0")
    record("H: 휴일 목록 (사용자 확인 2일 포함)", "통과", h_calendar)

    def h_combo():
        flag = np.array([0, 1, 1, 0], dtype="int8")
        kt = np.array([0.8, 0.5, np.nan, np.nan], dtype="float32")
        got = L.low_kt(flag, kt)
        assert got[0] == 0.0 and got[1] == 0.5 and np.isnan(got[2]) and np.isnan(got[3]), f"{got}"
        assert got.dtype == np.float32, f"{got.dtype}"
        return passed("평일 0, 저수요일 gfs_kt, gfs_kt 결측이면 평일도 결측")
    record("H: 조합 열 값과 결측", "통과", h_combo)

    def h_kinds():
        assert not LC.kind_problems(L.H_FEATS, L.H_KINDS), "H 종류가 허용되지 않음"
        for k in ("actual_energy", "observed_weather", "smp"):
            probs = LC.kind_problems(["z"], {"z": (k,)})
            assert probs and "금지" in probs[0][1], f"{k}가 금지되지 않음"
        assert L.H_SRC["is_lowdemand"] is LC.STATIC and L.H_SRC["lowdemand_kt"] == -665, "원천 시각"
        P.check_no_leak(L.H_FEATS, {**E4, "extra_src": L.H_SRC, "extra_kind": L.H_KINDS}, base, where="selftest")
        return passed("holiday·calendar 허용, 금지 종류는 계속 금지, 원천 시각 고정값·−665 누출 검사 통과")
    record("H: 원천 종류·시각", "통과", h_kinds)

    def h_frame():
        ts = pd.DatetimeIndex(["2025-05-31 12:00", "2025-06-02 05:00", "2025-06-02 12:00"], tz="Asia/Seoul").as_unit("us").repeat(3)
        fr = pd.DataFrame({"site_id": ["PV1", "PV2", "PV3"] * 3, "ts": ts, "gfs_kt": [0.7] * 3 + [np.nan] * 3 + [0.5] * 3, "gfs_kt_jeju": [0.6] * 9})
        FR = {17: fr.copy(), 10: fr.copy()}
        src = L.attach_h(FR, "selftest")
        assert list(FR[17].columns) == [*fr.columns, *L.H_FEATS] and list(FR[10].columns) == list(fr.columns), "열 순서·round 10"
        assert src == L.H_SRC, f"{src}"
        assert not check_external_uniform(FR[17], L.H_FEATS), "F4에 걸림"
        assert FR[17].is_lowdemand.tolist() == [1] * 3 + [0] * 6, "저수요일 값"
        try:
            L.attach_h({17: fr.drop(columns="gfs_kt_jeju"), 10: fr.copy()}, "selftest")
        except AssertionError:
            return passed("2개 열 F4 통과, G2 열 뒤에 붙음, round 10 그대로, G2 열이 없으면 멈춤")
        return "다름", "G2 열이 없어도 통과함"
    record("H: 같은 시각 같은 값·열 순서", "통과", h_frame)

    def h_g2_same():
        from cv3_fx import FX_FEATS, make_cfg
        cfg = make_cfg({f: -420 for f in FX_FEATS})
        g2 = {**cfg, "extra": list(cfg["extra"]) + G.GFS_FEATS + G.G2_FEATS}
        f2, f3 = P.feats_for(g2), P.feats_for({**g2, "extra": list(g2["extra"]) + L.H_FEATS})
        assert len(f2) == 163 and len(f3) == 165 and f3[:163] == f2 and f3[163:] == L.H_FEATS, f"{len(f2)}, {len(f3)}"
        return passed("앞 163개 열 이름·순서가 G2와 같고 2개가 뒤에 붙음")
    record("H: G2 불변", "통과", h_g2_same)

    def h_gate():
        got = [L.submit_gate(r, g) for r, g in (("채택", False), ("리더보드 후보", False), ("차이 없음(유지)", False), ("차이 없음(유지)", True), ("기각", False))]
        assert got == ["제출 대상", "제출 대상", "제출 예외", "제출 안 함", "제출 안 함"], f"{got}"
        return passed("채택·후보 제출 대상, 차이 없음+가드 없음 예외, 가드 위반·기각 제출 안 함")
    record("H: 제출 판단", "통과", h_gate)

    # ---- [G3] 전운량 (합성 값, 저장본 없이)
    import json as _json, struct
    import gfs_grib as GG
    import fetch_gfs_vars as FV

    def g3_idx():
        run = dt.date(2026, 3, 15)
        idx = ("635:100:d=2026031500:HCDC:high cloud layer:27 hour fcst:\n"
               "636:200:d=2026031500:TCDC:entire atmosphere:27 hour fcst:\n"
               "637:300:d=2026031500:TCDC:entire atmosphere:24-27 hour ave fcst:\n"
               "638:400:d=2026031500:TCDC:convective cloud layer:27 hour fcst:\n"
               "639:500:d=2026031500:TCDC:500 mb:27 hour fcst:\n")
        got = GG.parse_idx_tcdc(idx, run, 27)
        assert got == {"start": 300, "end": 399, "lo": 24, "hi": 27}, f"{got}"
        cut = "637:300:d=2026031500:TCDC:entire atmosphere:24-27 hour ave fcst:\n"
        bad = {"0줄": idx.replace(cut, ""), "2줄": idx + cut + "640:600:d=2026031500:X:surface:27 hour fcst:\n", "구간": idx.replace("24-27", "18-27"),
               "실행": idx.replace("d=2026031500:TCDC:entire atmosphere:24", "d=2026031400:TCDC:entire atmosphere:24"), "마지막 줄": idx.split(cut)[0] + cut}
        for name, text in bad.items():
            try:
                GG.parse_idx_tcdc(text, run, 27)
            except ValueError:
                continue
            return "다름", f"{name}: 통과함"
        try:
            GG.parse_idx(idx, run, 27)
        except ValueError:
            return passed("평균 줄 한 줄만 고름, 0줄·2줄·구간·실행·마지막 줄이면 실패, 기존 DSWRF 해석은 TCDC를 읽지 않음")
        return "다름", "기존 parse_idx가 TCDC를 읽음"
    record("G3: .idx 줄 고르기", "통과", g3_idx)

    def g3_decode():
        def sec(num, body):
            return struct.pack(">IB", 5 + len(body), num) + body

        def msg(pdt, bitmap=255):
            s = (sec(1, bytes(16)) + sec(3, bytes(70)) + sec(4, b"\0\0" + struct.pack(">H", pdt) + bytes(60))
                 + sec(5, struct.pack(">IH", 100, 3) + bytes(50)) + sec(6, bytes([bitmap])) + sec(7, b""))
            n = 16 + len(s) + 4
            return b"GRIB\0\0\0\x02" + n.to_bytes(8, "big") + s + b"7777"
        for name, m in (("순간값 템플릿 4.0", msg(0)), ("비트맵 있음", msg(8, 0))):
            try:
                GG.decode(m)
            except ValueError as e:
                assert "처리 대상 아님" in str(e), f"{name}: {e}"
                continue
            return "다름", f"{name}: decode가 거부하지 않음"
        run = dt.date(2026, 3, 15)
        grid = {"ni": GG.NI, "nj": GG.NJ, "la1": 90.0, "lo1": 0.0, "la2": -90.0, "lo2": 359.75, "scan": 0, "ref": (2026, 3, 15, 0), "disc": 0, "unit": 1, "lo": 24, "stat": 0, "len": 3}
        dswrf, tcdc = {**grid, "cat": 4, "num": 192, "surface": 1}, {**grid, "cat": 6, "num": 1, "surface": 10}
        GG.check_meta(dswrf, run, 27)
        GG.check_meta_tcdc(tcdc, run, 27)
        for fn, o, name in ((GG.check_meta, tcdc, "기존 검사에 TCDC"), (GG.check_meta_tcdc, dswrf, "TCDC 검사에 DSWRF"), (GG.check_meta_tcdc, {**tcdc, "num": 3}, "LCDC"),
                            (GG.check_meta_tcdc, {**tcdc, "surface": 214}, "다른 층"), (GG.check_meta_tcdc, {**tcdc, "stat": 1}, "통계 다름"), (GG.check_meta_tcdc, {**tcdc, "len": 6}, "구간 다름")):
            try:
                fn(o, run, 27)
            except ValueError:
                continue
            return "다름", f"{name}: 통과함"
        return passed("템플릿 4.0·비트맵은 decode가 거부, 기존 머리 검사 그대로, TCDC 머리는 0.6.1·층 10·평균·구간만 통과")
    record("G3: 해독·머리 검사 (기존 불변)", "통과", g3_decode)

    def g3_precision():
        assert abs(GG.tcdc_noise(0, 1) - 0.55) < 1e-12, "D 1이면 0.55%p"
        assert GG.tcdc_noise(0, 0) > GG.TCDC_NOISE_MAX, "정수 저장이면 기준 넘음"
        run = dt.date(2026, 3, 15)
        ok = {"ni": GG.NI, "nj": GG.NJ, "la1": 90.0, "lo1": 0.0, "la2": -90.0, "lo2": 359.75, "scan": 0, "ref": (2026, 3, 15, 0), "disc": 0, "cat": 6, "num": 1, "unit": 1,
              "lo": 24, "surface": 10, "stat": 0, "len": 3, "E": 0, "D": 1, "y": np.full((GG.NJ, GG.NI), 50.0)}
        assert FV.check_message(ok, run, 27).shape == (25, 21), "사각형 크기"
        high, nan = ok["y"].copy(), ok["y"].copy()
        high[GG.ROW0, GG.COL0], nan[GG.ROW1, GG.COL1] = 100.5, np.nan
        for name, o in (("정수 저장", {**ok, "D": 0}), ("100 초과", {**ok, "y": high}), ("결측", {**ok, "y": nan})):
            try:
                FV.check_message(o, run, 27)
            except ValueError:
                continue
            return "다름", f"{name}: 통과함"
        return passed("11·e = 0.55%p 통과, 정수 저장·100 초과·525점 결측이면 그 실행을 저장하지 않음")
    record("G3: 저장 정밀도·값 범위", "통과", g3_precision)

    def g3_same_file():
        row = {"url": "u", "last_modified": "t", "etag": "e"}
        base = {("2026-03-15", 27): row, ("2026-03-15", 28): {**row, "url": "v"}}
        assert FV.same_file_problems(dict(base), dict(base)) == [], "같은데 걸림"
        changed = {**base, ("2026-03-15", 27): {**row, "etag": "x"}}
        assert len(FV.same_file_problems(changed, base)) == 1, "ETag 다름을 놓침"
        assert len(FV.same_file_problems({**base, ("2026-03-15", 27): {**row, "last_modified": "y"}}, base)) == 1, "시각 다름을 놓침"
        assert len(FV.same_file_problems({("2026-03-15", 27): row}, base)) == 1, "빠진 행을 놓침"
        good = {"f": 27, "lo": 24, "hi": 27, "disc": 0, "cat": 6, "num": 1, "surface": 10, "stat": 0, "len": 3, "E": 0, "D": 1}
        assert FV.meta_problems(dt.date(2026, 3, 15), [good]) == [], "맞는 머리가 걸림"
        for bad in ({"lo": 18}, {"cat": 4}, {"surface": 214}, {"D": 0}):
            assert FV.meta_problems(dt.date(2026, 3, 15), [{**good, **bad}]), f"{bad}를 놓침"
        return passed("URL·시각·ETag·빠진 행을 모두 잡음, 저장본 머리 점검도 어긋나면 잡음")
    record("G3: 같은 파일 확인·저장본 머리 점검", "통과", g3_same_file)

    def g3_hourly():
        rng = np.random.default_rng(42)
        truth = {f: rng.uniform(1, 99, (25, 21)) for f in range(19, 36)}
        A = np.stack([np.mean([truth[x] for x in range(window_start(f) + 1, f + 1)], axis=0) for f in range(20, 36)])
        got, masks = G.hourly_tcdc(A), G.region_masks()
        assert got.shape == (len(G.HOURS), 7), f"{got.shape}"
        for i, h in enumerate(G.HOURS):
            x = truth[15 + h]
            want = [x.mean()] + [x[masks[G.G3_REGION[k]]].mean() for k in G.G3_FEATS[1:]]
            assert np.allclose(got[i], want, atol=1e-8), f"ts {h} 복원 차이"
        low, high = np.zeros((16, 25, 21)), np.zeros((16, 25, 21))
        low[0] = 10.0                                # ts 6: 3·0 − 2·10 < 0
        high[1] = 100.0                              # ts 6: 3·100 − 2·0 > 100
        assert G.hourly_tcdc(low)[0, 0] == 0.0 and G.hourly_tcdc(high)[0, 0] == 100.0, "0~100으로 자르지 않음"
        return passed("f024→f025·f030→f031 경계 포함 복원, 격자점에서 0~100으로 자른 뒤 평균")
    record("G3: 시간 평균 차분", "통과", g3_hourly)

    def g3_direction():
        lat, lon = G.grid_axes()
        la = np.repeat(lat[None, :, None], 16, axis=0) * np.ones((16, 25, 21))
        lo = np.repeat(lon[None, None, :], 16, axis=0) * np.ones((16, 25, 21)) - 100.0     # 0~100 안에 들도록 뺀다
        want_la = [36.0, 37.625, 37.875, (27 * 36.5 + 2 * 37.0) / 29, 35.125, (42 * 35.375 + 24 * 36.625) / 66, 33.375]
        want_lo = [27.5, 26.875, 28.5, (27 * 27.0 + 2 * 27.875) / 29, 26.875, (42 * 28.75 + 24 * 28.875) / 66, 26.5]
        assert np.allclose(G.hourly_tcdc(la), np.tile(want_la, (len(G.HOURS), 1)), atol=1e-9), "위도 방향이 다름"
        assert np.allclose(G.hourly_tcdc(lo), np.tile(want_lo, (len(G.HOURS), 1)), atol=1e-9), "경도 방향이 다름"
        assert list(G.G3_REGION.values()) == G.G2_FEATS, "권역 순서가 G2와 다름"
        return passed("위도·경도 값을 넣은 합성 A의 사각형·권역 평균이 손 계산과 같음, 권역 표는 G2와 같음")
    record("G3: 격자 방향·권역 평균", "통과", g3_direction)

    days3 = [dt.date(2025, 6, 1), dt.date(2025, 6, 2)]
    tabs3 = {k: pd.DataFrame([[1.0 * (j + 1) + h for h in G.HOURS], [30.0 + j + h for h in G.HOURS]], index=days3, columns=G.HOURS) for j, k in enumerate(G.G3_FEATS)}

    def g3_mapping():
        ts = pd.DatetimeIndex(["2025-06-01 05:00", "2025-06-01 06:00", "2025-06-01 20:00", "2025-06-01 21:00", "2025-06-02 00:00", "2025-06-02 13:00", "2025-06-03 12:00"], tz="Asia/Seoul").as_unit("us")
        c = G.tcdc_columns(ts, tabs3)
        for j, k in enumerate(G.G3_FEATS):
            x = c[k]
            assert np.isnan(x[[0, 3, 4, 6]]).all(), f"{k}: 범위 밖이 NaN이 아님"
            assert x[1] == 1.0 * (j + 1) + 6 and x[2] == 1.0 * (j + 1) + 20 and x[5] == 30.0 + j + 13, f"{k}: {x}"
        return passed("ts 6~20만 값, 자정·ts 21·실행 없는 대상일은 NaN, 대상일을 넘지 않음")
    record("G3: 시각 대응", "통과", g3_mapping)

    def g3_frame():
        ts = pd.DatetimeIndex(["2025-06-01 05:00", "2025-06-01 12:00", "2025-06-02 13:00"], tz="Asia/Seoul").as_unit("us").repeat(3)
        base_fr = pd.DataFrame({"site_id": ["PV1", "PV2", "PV3"] * 3, "ts": ts, "gfs_kt": [np.nan] * 3 + [0.5] * 6, **{k: [np.nan] * 3 + [0.4] * 6 for k in G.G2_FEATS}})
        FR = {17: base_fr.copy(), 10: base_fr.copy()}
        src = G.attach_g3(FR, tabs3, "selftest")
        assert list(FR[17].columns) == [*base_fr.columns, *G.G3_FEATS] and list(FR[10].columns) == list(base_fr.columns), "열 순서·round 10"
        assert src == {k: -665 for k in G.G3_FEATS}, f"{src}"
        assert FR[17][list(base_fr.columns)].equals(base_fr), "기존 열 값이 바뀜"
        bad = check_external_uniform(FR[17], G.G3_FEATS)
        assert not bad, f"F4에 걸림 {bad}"
        for name, wrong in (("결측 위치", base_fr.assign(gfs_kt=0.5)), ("G2 열 없음", base_fr.drop(columns="gfs_kt_jeju"))):
            try:
                G.attach_g3({17: wrong, 10: base_fr.copy()}, tabs3, "selftest")
            except AssertionError:
                continue
            return "다름", f"{name}: 통과함"
        return passed("7개 F4 통과, G2 열 뒤에 붙음, 기존 열·round 10 그대로, 결측 위치가 다르거나 G2 열이 없으면 멈춤")
    record("G3: 같은 시각 같은 값·결측 위치", "통과", g3_frame)

    def g3_same():
        from cv3_fx import FX_FEATS, make_cfg
        cfg = make_cfg({f: -420 for f in FX_FEATS})
        g2 = {**cfg, "extra": list(cfg["extra"]) + G.GFS_FEATS + G.G2_FEATS}
        f2, f3 = P.feats_for(g2), P.feats_for({**g2, "extra": list(g2["extra"]) + G.G3_FEATS})
        assert G.G3_FEATS == ["gfs_tcdc", "gfs_tcdc_sudo", "gfs_tcdc_gangwon", "gfs_tcdc_chungcheong", "gfs_tcdc_honam", "gfs_tcdc_yeongnam", "gfs_tcdc_jeju"], "열 목록"
        assert len(f2) == 163 and len(f3) == 170 and f3[:163] == f2 and f3[163:] == G.G3_FEATS, f"{len(f2)}, {len(f3)}"
        return passed("앞 163개 열 이름·순서가 G2와 같고 전운량 7개가 뒤에 붙어 170개")
    record("G3: G1·G2 불변", "통과", g3_same)

    def g3_kinds():
        assert not LC.kind_problems(G.G3_FEATS, G.G3_KINDS), "G3 종류가 허용되지 않음"
        assert all(v == ("external_gfs",) for v in G.G3_KINDS.values()), "solar_calc가 들어감"
        P.check_no_leak(G.G3_FEATS, {**E4, "extra_src": {k: G.GFS_SRC_MIN for k in G.G3_FEATS}, "extra_kind": G.G3_KINDS}, base, where="selftest")
        return passed("external_gfs만, 원천 시각 −665 누출 검사 통과")
    record("G3: 원천 종류·시각", "통과", g3_kinds)

    def g3_cfg():
        import train_final as TF
        with open(os.path.join(P.ROOT, "config", "csfxg2_cfg.json"), encoding="utf-8") as fh:
            g2 = _json.load(fh)["cfg"]
        with open(os.path.join(P.ROOT, "config", "csfxg3_cfg.json"), encoding="utf-8") as fh:
            g3 = _json.load(fh)["cfg"]
        assert g3 == {**g2, "gfs": "G3"}, f"{g3}"
        for name, c in (("없는 값", {**g2, "gfs": "G9"}), ("H와 함께", {**g3, "lowdemand": "H"})):
            try:
                TF.fx_cfg(c, None, None, None)
            except SystemExit:
                continue
            return "다름", f"{name}: 통과함"
        keep = G.G3_MANIFEST_SHA256
        G.G3_MANIFEST_SHA256 = None
        try:
            G.load_tcdc_tables()
        except ValueError:
            return passed("G2와 gfs 값만 다름, 없는 값·H 조합은 거부, 새 manifest 해시가 없으면 저장본을 읽지 않음")
        finally:
            G.G3_MANIFEST_SHA256 = keep
        return "다름", "해시 없이 저장본을 읽음"
    record("G3: cfg와 저장본 해시 잠금", "통과", g3_cfg)

    # ---- [G4] GEFS 전운량 퍼짐 (합성 값, 저장본 없이)
    import gefs_features as H4
    import fetch_gefs_spr as FG

    def g4_idx():
        run = dt.date(2026, 3, 15)
        cut = "20:300:d=2026031500:TCDC:entire atmosphere:24-30 hour ave fcst:ens std dev\n"
        idx = ("19:200:d=2026031500:HGT:cloud ceiling:30 hour fcst:ens std dev\n" + cut + "21:400:d=2026031500:DSWRF:surface:24-30 hour ave fcst:ens std dev\n")
        got = GG.parse_idx_gespr(idx, run, 30)
        assert got == {"start": 300, "end": 399, "lo": 24, "hi": 30}, f"{got}"
        assert GG.parse_idx_gespr(idx.replace("ens std dev\n21", "ens std dev:\n21"), run, 30)["start"] == 300, "끝 콜론이 있으면 못 읽음"
        bad = {"0줄": idx.replace(cut, ""), "2줄": idx + cut + "23:600:d=2026031500:X:surface:30 hour fcst:ens std dev\n", "구간": idx.replace("24-30", "18-30"),
               "표시": idx.replace("hour ave fcst:ens std dev\n21", "hour ave fcst:ens mean\n21"), "실행": idx.replace("d=2026031500:TCDC", "d=2026031400:TCDC"), "마지막 줄": idx.split(cut)[0] + cut}
        for name, text in bad.items():
            try:
                GG.parse_idx_gespr(text, run, 30)
            except ValueError:
                continue
            return "다름", f"{name}: 통과함"
        return passed("표준편차 평균 줄 한 줄만 고름, 0줄·2줄·구간·표시·실행·마지막 줄이면 실패")
    record("G4: .idx 줄 고르기", "통과", g4_idx)

    def g4_decode():
        s12, s8 = bytearray(60), bytearray(58)
        s12[34], s12[35], s12[48] = 2, 30, 0
        s12[51:55] = (6).to_bytes(4, "big")
        s8[46] = 0
        s8[49:53] = (3).to_bytes(4, "big")
        assert GG.stat_fields(bytes(s12), 12) == {"stat": 0, "len": 6, "derived": 2, "members": 30}, "4.12 위치"
        assert GG.stat_fields(bytes(s8), 8) == {"stat": 0, "len": 3, "derived": None, "members": None}, "4.8 위치"

        def sec(num, body):
            return struct.pack(">IB", 5 + len(body), num) + body
        s = (sec(1, bytes(16)) + sec(3, bytes(70)) + sec(4, b"\0\0" + struct.pack(">H", 12) + bytes(60)) + sec(5, struct.pack(">IH", 100, 3) + bytes(50)) + sec(6, bytes([255])) + sec(7, b""))
        m = b"GRIB\0\0\0\x02" + (16 + len(s) + 4).to_bytes(8, "big") + s + b"7777"
        try:
            GG.decode(m)
        except ValueError as e:
            assert "처리 대상 아님" in str(e), f"{e}"
        else:
            return "다름", "기본 decode가 4.12를 받음"
        try:
            GG.decode(m, pdt12=True)
        except ValueError as e:
            assert "처리 대상 아님" not in str(e), "pdt12에도 4.12를 거부"
        except Exception:
            pass                                     # 합성 메시지라 뒤 단계에서 끝나는 것은 정상
        return passed("기본 decode는 4.12 거부, pdt12=True만 통과, 통계·구간 위치는 템플릿별로 다름")
    record("G4: 제품 템플릿 4.12 (기존 불변)", "통과", g4_decode)

    grid4 = {"ni": GG.NI, "nj": GG.NJ, "la1": 90.0, "lo1": 0.0, "la2": -90.0, "lo2": 359.75, "scan": 0, "ref": (2026, 3, 15, 0), "disc": 0, "cat": 6, "num": 1, "unit": 1,
             "lo": 24, "surface": 10, "pdt": 12, "derived": 2, "members": 30, "stat": 0, "len": 6, "E": 0, "D": 0}

    def g4_meta():
        run = dt.date(2026, 3, 15)
        GG.check_meta_gespr(grid4, run, 30)
        for k, v in (("cat", 4), ("num", 3), ("surface", 214), ("pdt", 8), ("derived", 0), ("members", 31), ("stat", 1), ("len", 3), ("lo", 18), ("E", 1), ("D", -1), ("D", 1)):
            try:
                GG.check_meta_gespr({**grid4, k: v}, run, 30)
            except ValueError:
                continue
            return "다름", f"{k}={v}: 통과함"
        return passed("0.6.1·4.12·파생 2·회원 30·층 10·평균·6시간·E 0·D 0만 통과")
    record("G4: 머리 검사", "통과", g4_meta)

    def g4_check():
        run = dt.date(2026, 3, 15)
        ok = {**grid4, "y": np.full((GG.NJ, GG.NI), 12.0)}
        assert FG.check_message(ok, run, 30).shape == (25, 21), "사각형 크기"
        high, nan = ok["y"].copy(), ok["y"].copy()
        high[GG.ROW0, GG.COL0], nan[GG.ROW1, GG.COL1] = 100.5, np.nan
        for name, o in (("100 초과", {**ok, "y": high}), ("결측", {**ok, "y": nan})):
            try:
                FG.check_message(o, run, 30)
            except ValueError:
                continue
            return "다름", f"{name}: 통과함"
        assert FG.source_minutes("Sun, 15 Mar 2026 00:00:00 GMT", run) == -900.0, "실행 시각"
        assert FG.source_minutes("Sun, 15 Mar 2026 06:59:00 GMT", run) == -481.0, "기준 시각"
        FG.check_times("Sun, 15 Mar 2026 06:59:00 GMT", "Sun, 15 Mar 2026 04:00:00 GMT", run, 30)
        for g, i in (("Sun, 15 Mar 2026 06:59:01 GMT", "Sun, 15 Mar 2026 04:00:00 GMT"), ("Sun, 15 Mar 2026 04:00:00 GMT", "Sun, 15 Mar 2026 08:00:00 GMT")):
            try:
                FG.check_times(g, i, run, 30)
            except ValueError:
                continue
            return "다름", f"{g}, {i}: 통과함"
        good = {"f": 30, "lo": 24, "hi": 30, "disc": 0, "cat": 6, "num": 1, "surface": 10, "stat": 0, "len": 6, "pdt": 12, "derived": 2, "members": 30, "E": 0, "D": 0,
                "last_modified": "Sun, 15 Mar 2026 04:00:00 GMT", "idx_last_modified": "Sun, 15 Mar 2026 04:00:10 GMT"}
        assert FG.meta_problems(run, [good]) == [], "맞는 머리가 걸림"
        for b in ({"lo": 18}, {"D": -1}, {"members": 31}, {"idx_last_modified": "Sun, 15 Mar 2026 09:00:00 GMT"}):
            assert FG.meta_problems(run, [{**good, **b}]), f"{b}를 놓침"
        return passed("값 범위·525점 결측·grib와 .idx 게시 시각 −481분·저장본 머리 점검이 어긋나면 잡음")
    record("G4: 받기 점검", "통과", g4_check)

    def g4_box():
        A = np.zeros((3, 25, 21))
        A[0], A[1], A[2] = 10.0, 25.0, 40.0
        A[1, 0, 0] = 25.0 + 525.0                    # 평균이 정확히 1 오른다
        got = H4.box_means(A)
        assert np.allclose(got, [10.0, 26.0, 40.0]), f"{got}"
        lat, lon = G.grid_axes()
        la = np.repeat(lat[None, :, None], 3, axis=0) * np.ones((3, 25, 21))
        lo = np.repeat(lon[None, None, :], 3, axis=0) * np.ones((3, 25, 21))
        assert np.allclose(H4.box_means(la), [36.0] * 3) and np.allclose(H4.box_means(lo), [127.5] * 3), "사각형 평균"
        return passed("파일마다 525점 단순 평균이고 앞 파일과 차분하지 않음")
    record("G4: 사각형 평균·차분 없음", "통과", g4_box)

    tab4 = pd.DataFrame([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], index=[dt.date(2025, 6, 1), dt.date(2025, 6, 2)], columns=list(GG.GEFS_FS))

    def g4_mapping():
        ts = pd.DatetimeIndex(["2025-06-01 05:00", "2025-06-01 06:00", "2025-06-01 09:00", "2025-06-01 10:00", "2025-06-01 15:00", "2025-06-01 16:00", "2025-06-01 20:00",
                               "2025-06-01 21:00", "2025-06-02 00:00", "2025-06-02 12:00", "2025-06-03 12:00"], tz="Asia/Seoul").as_unit("us")
        x = H4.spr_columns(ts, tab4)["gefs_tcdc_spr"]
        assert np.isnan(x[[0, 7, 8, 10]]).all(), f"범위 밖 {x}"
        assert x[[1, 2, 3, 4, 5, 6, 9]].tolist() == [10.0, 10.0, 20.0, 20.0, 30.0, 30.0, 50.0], f"{x}"
        return passed("ts 6~9 f024, 10~15 f030, 16~20 f036, 그 밖과 실행 없는 대상일은 NaN")
    record("G4: ts 대응", "통과", g4_mapping)

    def g4_late():
        days = GG.gefs_run_days()
        assert len(days) == H4.N_RUNS_G4 == 1882, f"{len(days)}"
        assert len(GG.GEFS_LATE_RUNS) == 10, "늦은 실행 수"
        assert not set(days) & GG.GEFS_LATE_RUNS, "늦은 실행이 목록에 있음"
        assert FG.N_MESSAGES == len(days) * len(GG.GEFS_FS) == 5646, "메시지 수"
        ev = ["2025-06-29 12:00", "2025-12-19 12:00", "2025-12-20 12:00", "2026-01-26 12:00"]
        near = ["2025-06-28 12:00", "2025-06-30 12:00", "2025-12-21 12:00", "2026-01-25 12:00"]
        tr = ["2022-01-07 12:00", "2024-04-17 12:00", "2024-04-18 12:00", "2023-01-21 12:00"]
        gfs = ["2021-06-15 12:00", "2023-05-02 12:00"]
        n = lambda v: H4.expected_nan(pd.DatetimeIndex(v, tz="Asia/Seoul").as_unit("us"))
        assert n(ev).all() and n(tr).all() and n(gfs).all(), "늦은 실행 대상일이 NaN이 아님"
        assert not n(near).any(), "이웃 대상일이 NaN임"
        assert n(["2025-07-01 05:00"]).all() and n(["2025-07-01 21:00"]).all() and not n(["2025-07-01 06:00"]).any(), "ts 범위"
        return passed("1,882회·5,646개, 평가 4일·학습 6일·GFS 늦은 날 NaN, 이웃 날은 값 있음")
    record("G4: 늦은 실행과 결측 위치", "통과", g4_late)

    def g4_frame():
        ts = pd.DatetimeIndex(["2025-06-01 05:00", "2025-06-01 12:00", "2025-06-02 13:00"], tz="Asia/Seoul").as_unit("us").repeat(3)
        base_fr = pd.DataFrame({"site_id": ["PV1", "PV2", "PV3"] * 3, "ts": ts, "gfs_kt": [np.nan] * 3 + [0.5] * 6, **{k: [np.nan] * 3 + [0.4] * 6 for k in G.G2_FEATS}})
        FR = {17: base_fr.copy(), 10: base_fr.copy()}
        src = H4.attach_g4(FR, tab4, "selftest")
        assert list(FR[17].columns) == [*base_fr.columns, "gefs_tcdc_spr"] and list(FR[10].columns) == list(base_fr.columns), "열 순서·round 10"
        assert src == {"gefs_tcdc_spr": -481}, f"{src}"
        assert FR[17][list(base_fr.columns)].equals(base_fr), "기존 열 값이 바뀜"
        assert not check_external_uniform(FR[17], H4.G4_FEATS), "F4에 걸림"
        late = pd.DatetimeIndex(["2025-06-29 12:00"], tz="Asia/Seoul").as_unit("us")
        t2 = pd.DataFrame([[1.0, 2.0, 3.0]], index=[dt.date(2025, 6, 29)], columns=list(GG.GEFS_FS))
        wrong = {17: pd.DataFrame({"site_id": ["PV1"], "ts": late, "gfs_kt": [0.5], **{k: [0.4] for k in G.G2_FEATS}}), 10: None}
        for name, fr, tab in (("늦은 실행에 값이 있음", wrong, t2), ("G2 열 없음", {17: base_fr.drop(columns="gfs_kt_jeju"), 10: base_fr.copy()}, tab4)):
            try:
                H4.attach_g4(fr, tab, "selftest")
            except AssertionError:
                continue
            return "다름", f"{name}: 통과함"
        return passed("F4 통과, G2 열 뒤에 붙음, 기존 열·round 10 그대로, 결측 위치가 다르거나 G2 열이 없으면 멈춤")
    record("G4: 같은 시각 같은 값·결측 위치", "통과", g4_frame)

    def g4_same():
        from cv3_fx import FX_FEATS, make_cfg
        cfg = make_cfg({f: -420 for f in FX_FEATS})
        g2 = {**cfg, "extra": list(cfg["extra"]) + G.GFS_FEATS + G.G2_FEATS}
        f2, f4 = P.feats_for(g2), P.feats_for({**g2, "extra": list(g2["extra"]) + H4.G4_FEATS})
        assert len(f2) == 163 and len(f4) == 164 and f4[:163] == f2 and f4[163:] == ["gefs_tcdc_spr"], f"{len(f2)}, {len(f4)}"
        return passed("앞 163개 열 이름·순서가 G2와 같고 퍼짐 1개가 뒤에 붙어 164개")
    record("G4: G2 불변", "통과", g4_same)

    def g4_kinds():
        assert not LC.kind_problems(H4.G4_FEATS, H4.G4_KINDS), "external_gefs가 허용되지 않음"
        assert "external_gefs" in LC.EXTERNAL_KINDS and "external_gfs" in LC.EXTERNAL_KINDS, "F4 대상"
        assert H4.G4_SRC_MIN == -481, "원천 시각"
        P.check_no_leak(H4.G4_FEATS, {**E4, "extra_src": {"gefs_tcdc_spr": -481}, "extra_kind": H4.G4_KINDS}, base, where="selftest")
        try:
            P.check_no_leak(H4.G4_FEATS, {**E4, "extra_src": {"gefs_tcdc_spr": -419}, "extra_kind": H4.G4_KINDS}, base, where="selftest")
        except AssertionError:
            return passed("external_gefs 허용·F4 대상, −481 통과, −419는 누출 검사 실패")
        return "다름", "−419가 통과함"
    record("G4: 원천 종류·시각", "통과", g4_kinds)

    def g4_cfg():
        import train_final as TF
        with open(os.path.join(P.ROOT, "config", "csfxg2_cfg.json"), encoding="utf-8") as fh:
            g2 = _json.load(fh)["cfg"]
        with open(os.path.join(P.ROOT, "config", "csfxg4_cfg.json"), encoding="utf-8") as fh:
            g4 = _json.load(fh)["cfg"]
        assert g4 == {**g2, "gfs": "G4"}, f"{g4}"
        try:
            TF.fx_cfg({**g4, "lowdemand": "H"}, None, None, None)
        except SystemExit:
            pass
        else:
            return "다름", "H 조합이 통과함"
        keep = H4.G4_MANIFEST_SHA256
        H4.G4_MANIFEST_SHA256 = None
        try:
            H4.load_spr_table()
        except ValueError:
            return passed("G2와 gfs 값만 다름, H 조합은 거부, 새 manifest 해시가 없으면 저장본을 읽지 않음")
        finally:
            H4.G4_MANIFEST_SHA256 = keep
        return "다름", "해시 없이 저장본을 읽음"
    record("G4: cfg와 저장본 해시 잠금", "통과", g4_cfg)

    def g4_path():
        bad = []
        with open(os.path.join(P.ROOT, "src", "gefs_features.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        for n in ast.walk(tree):
            mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            bad += [m for m in mods if m.split(".")[0] in ("http", "urllib", "socket", "requests", "ssl", "ftplib", "aiohttp")]
            if isinstance(n, ast.Attribute) and n.attr == "read_csv":
                bad.append("read_csv")
        return ("다름", str(bad)) if bad else passed("네트워크 import 없음, 표 파일(sites.csv 등) 읽기 없음")
    record("G4: 피처 경로에 네트워크·발전소 자료 읽기 없음", "통과", g4_path)

    # ---- [G5] GEFS 평균 일사 비율 (합성 값, 저장본 없이)
    import fetch_gefs_avg as FA
    import cv3_g5 as C5

    def g5_idx():
        run = dt.date(2026, 3, 15)
        cut = "20:300:d=2026031500:DSWRF:surface:24-30 hour ave fcst:ens mean\n"
        idx = ("19:200:d=2026031500:TCDC:entire atmosphere:24-30 hour ave fcst:ens mean\n" + cut + "21:400:d=2026031500:ULWRF:surface:24-30 hour ave fcst:ens mean\n")
        got = GG.parse_idx_geavg(idx, run, 30)
        assert got == {"start": 300, "end": 399, "lo": 24, "hi": 30}, f"{got}"
        assert GG.parse_idx_geavg(idx.replace("ens mean\n21", "ens mean:\n21"), run, 30)["start"] == 300, "끝 콜론이 있으면 못 읽음"
        bad = {"0줄": idx.replace(cut, ""), "2줄": idx + cut.replace("20:300", "23:600"), "구간": idx.replace("24-30 hour ave fcst:ens mean\n21", "18-30 hour ave fcst:ens mean\n21"),
               "구간(DSWRF)": idx.replace("DSWRF:surface:24-30", "DSWRF:surface:18-30"), "표시": idx.replace("DSWRF:surface:24-30 hour ave fcst:ens mean", "DSWRF:surface:24-30 hour ave fcst:ens std dev"),
               "순간값": idx.replace("DSWRF:surface:24-30 hour ave fcst:ens mean", "DSWRF:surface:30 hour fcst:ens mean"), "실행": idx.replace("d=2026031500:DSWRF", "d=2026031400:DSWRF"),
               "마지막 줄": idx.split(cut)[0] + cut}
        for name, text in bad.items():
            try:
                GG.parse_idx_geavg(text, run, 30)
            except ValueError:
                continue
            return "다름", f"{name}: 통과함"
        return passed("DSWRF surface 평균(ens mean) 줄 한 줄만 고름, 0줄·2줄·구간·std dev·순간값·실행·마지막 줄이면 실패")
    record("G5: .idx 줄 고르기", "통과", g5_idx)

    grid5 = {"ni": GG.NI, "nj": GG.NJ, "la1": 90.0, "lo1": 0.0, "la2": -90.0, "lo2": 359.75, "scan": 0, "ref": (2026, 3, 15, 0), "disc": 0, "cat": 4, "num": 192, "unit": 1,
             "lo": 24, "surface": 1, "pdt": 12, "derived": 0, "members": 30, "stat": 0, "len": 6, "E": 0, "D": 0}

    def g5_meta():
        run = dt.date(2026, 3, 15)
        GG.check_meta_geavg(grid5, run, 30)
        GG.check_meta_geavg({**grid5, "D": -1}, run, 30)                      # 저장 단위 10 W/m²
        for k, v in (("cat", 6), ("num", 1), ("surface", 10), ("pdt", 8), ("derived", 2), ("members", 31), ("stat", 1), ("len", 3), ("lo", 18), ("E", 1), ("D", 1), ("D", -2)):
            try:
                GG.check_meta_geavg({**grid5, k: v}, run, 30)
            except ValueError:
                continue
            return "다름", f"{k}={v}: 통과함"
        return passed("0.4.192·4.12·파생 0·회원 30·층 1·평균·6시간·E 0·D 0 또는 −1만 통과 (저장 단위 1·10 W/m²)")
    record("G5: 머리 검사", "통과", g5_meta)

    def g5_check():
        run = dt.date(2026, 3, 15)
        ok = {**grid5, "y": np.full((GG.NJ, GG.NI), 300.0)}
        assert FA.check_message(ok, run, 30).shape == (25, 21), "사각형 크기"
        FA.check_message({**ok, "y": np.full((GG.NJ, GG.NI), 0.0)}, run, 30)
        FA.check_message({**ok, "y": np.full((GG.NJ, GG.NI), 1400.0), "D": -1}, run, 30)
        high, low, nan = ok["y"].copy(), ok["y"].copy(), ok["y"].copy()
        high[GG.ROW0, GG.COL0], low[GG.ROW1, GG.COL1], nan[GG.ROW1, GG.COL0] = 1400.5, -1.0, np.nan
        for name, o in (("1400 초과", {**ok, "y": high}), ("음수", {**ok, "y": low}), ("결측", {**ok, "y": nan}), ("D −2", {**ok, "D": -2})):
            try:
                FA.check_message(o, run, 30)
            except ValueError:
                continue
            return "다름", f"{name}: 통과함"
        assert FA.source_minutes("Sun, 15 Mar 2026 00:00:00 GMT", run) == -900.0, "실행 시각"
        assert FA.source_minutes("Sun, 15 Mar 2026 07:02:00 GMT", run) == -478.0, "기준 시각"
        FA.check_times("Sun, 15 Mar 2026 07:02:00 GMT", "Sun, 15 Mar 2026 04:00:00 GMT", run, 30)
        for g, i in (("Sun, 15 Mar 2026 07:03:00 GMT", "Sun, 15 Mar 2026 04:00:00 GMT"), ("Sun, 15 Mar 2026 04:00:00 GMT", "Sun, 15 Mar 2026 08:00:00 GMT")):
            try:
                FA.check_times(g, i, run, 30)
            except ValueError:
                continue
            return "다름", f"{g}, {i}: 통과함"
        good = {"f": 30, "lo": 24, "hi": 30, "disc": 0, "cat": 4, "num": 192, "surface": 1, "stat": 0, "len": 6, "pdt": 12, "derived": 0, "members": 30, "E": 0, "D": -1,
                "last_modified": "Sun, 15 Mar 2026 04:00:00 GMT", "idx_last_modified": "Sun, 15 Mar 2026 04:00:10 GMT"}
        assert FA.meta_problems(run, [good]) == [], "맞는 머리가 걸림"
        for b in ({"lo": 18}, {"D": 1}, {"derived": 2}, {"members": 31}, {"idx_last_modified": "Sun, 15 Mar 2026 09:00:00 GMT"}):
            assert FA.meta_problems(run, [{**good, **b}]), f"{b}를 놓침"
        return passed("값 범위 0~1,400 W/m²·525점 결측·grib와 .idx 게시 시각 −478분·저장본 머리 점검이 어긋나면 잡음")
    record("G5: 받기 점검", "통과", g5_check)

    def g5_box():
        A = np.zeros((3, 25, 21))
        A[0], A[1], A[2] = 100.0, 250.0, 400.0
        A[1, 0, 0] = 250.0 + 525.0                    # 평균이 정확히 1 오른다
        got = H4.box_means(A)
        assert np.allclose(got, [100.0, 251.0, 400.0]), f"{got}"
        return passed("파일마다 525점 단순 평균이고 앞 파일과 차분하지 않음")
    record("G5: 사각형 평균·차분 없음", "통과", g5_box)

    def g5_clear():
        direct = lambda a, b, c: float(np.mean([P.ghi_clear_hourly(pd.DatetimeIndex([f"{a} {x:02d}:00"], tz="Asia/Seoul").as_unit("us"), 36.0, 127.5)[0] for x in range(b, c)]))
        u = pd.DatetimeIndex(["2025-06-21 06:00", "2025-06-21 09:00", "2025-06-21 10:00", "2025-06-21 15:00", "2025-06-21 16:00", "2025-06-21 20:00"], tz="Asia/Seoul").as_unit("us")
        h = np.array([6, 9, 10, 15, 16, 20])
        blk = H4.block_of(h)
        got = H4.clear_block(u, h, blk)
        want = [direct("2025-06-21", 4, 10)] * 2 + [direct("2025-06-21", 10, 16)] * 2 + [direct("2025-06-21", 16, 22)] * 2
        assert np.allclose(got, want, rtol=1e-6), f"{got} vs {want}"
        assert got[0] != got[2] != got[4], "구간별 값이 같음"
        return passed("분모는 f024 ts 4~9, f030 ts 10~15, f036 ts 16~21의 6개 청천 일사 평균 (같은 구간 안의 ts는 같은 값)")
    record("G5: 같은 구간 분모", "통과", g5_clear)

    tab5 = pd.DataFrame([[100.0, 500.0, 150.0], [200.0, 600.0, 250.0]], index=[dt.date(2025, 6, 1), dt.date(2025, 6, 2)], columns=list(GG.GEFS_FS))

    def g5_kt():
        ts = pd.DatetimeIndex(["2025-06-01 07:00", "2025-06-01 12:00", "2025-06-01 18:00"], tz="Asia/Seoul").as_unit("us")
        x = H4.avg_columns(ts, tab5)["gefs_kt"].astype("float64")
        u = ts
        h = np.array([7, 12, 18])
        g = H4.clear_block(u, h, H4.block_of(h))
        want = np.minimum(np.array([100.0, 500.0, 150.0]) / np.maximum(g, 50.0), 3.0)
        assert np.allclose(x, want, rtol=1e-6), f"{x} vs {want}"
        # 하한: 겨울 f024는 분모가 50 W/m² 아래라 50으로 올린다. 상한: 3.0
        w = pd.DatetimeIndex(["2025-12-21 07:00"], tz="Asia/Seoul").as_unit("us")
        gw = float(H4.clear_block(w, np.array([7]), np.array([0]))[0])
        assert gw < 50, f"겨울 분모 {gw}"
        t2 = pd.DataFrame([[100.0, 1e6, 0.0]], index=[dt.date(2025, 12, 21)], columns=list(GG.GEFS_FS))
        lo = H4.avg_columns(w, t2)["gefs_kt"][0]
        assert abs(lo - 100.0 / 50.0) < 1e-6, f"하한 {lo}"
        hi = H4.avg_columns(pd.DatetimeIndex(["2025-12-21 12:00"], tz="Asia/Seoul").as_unit("us"), t2)["gefs_kt"][0]
        zero = H4.avg_columns(pd.DatetimeIndex(["2025-12-21 17:00"], tz="Asia/Seoul").as_unit("us"), t2)["gefs_kt"][0]
        assert hi == 3.0 and zero == 0.0, f"상한 {hi}, 0 {zero}"
        return passed("min(Ā ÷ max(Ḡ, 50), 3.0): 하한 50·상한 3.0·0은 0")
    record("G5: 청천 비율 계산·하한·상한", "통과", g5_kt)

    def g5_mapping():
        ts = pd.DatetimeIndex(["2025-06-01 05:00", "2025-06-01 06:00", "2025-06-01 09:00", "2025-06-01 10:00", "2025-06-01 15:00", "2025-06-01 16:00", "2025-06-01 20:00",
                               "2025-06-01 21:00", "2025-06-02 00:00", "2025-06-02 12:00", "2025-06-03 12:00"], tz="Asia/Seoul").as_unit("us")
        units = pd.DataFrame([[1.0, 10.0, 5.0], [10.0, 1.0, 5.0]], index=tab5.index, columns=tab5.columns)
        u = H4.avg_unit_columns(ts, units)
        assert np.isnan(u[[0, 7, 8, 10]]).all(), f"범위 밖 {u}"
        assert u[[1, 2, 3, 4, 5, 6, 9]].tolist() == [1.0, 1.0, 10.0, 10.0, 5.0, 5.0, 1.0], f"{u}"
        x = H4.avg_columns(ts, tab5)["gefs_kt"]
        assert np.isnan(x[[0, 7, 8, 10]]).all() and np.isfinite(x[[1, 2, 3, 4, 5, 6, 9]]).all(), f"{x}"
        return passed("ts 6~9 f024, 10~15 f030, 16~20 f036, 그 밖과 실행 없는 대상일은 NaN")
    record("G5: ts 대응", "통과", g5_mapping)

    def g5_late():
        days = GG.gefs_run_days()
        assert len(days) == H4.N_RUNS_G5 == 1882 == H4.N_RUNS_G4, f"{len(days)}"
        assert FA.N_MESSAGES == len(days) * len(GG.GEFS_FS) == 5646 == FG.N_MESSAGES, "메시지 수"
        assert FA.SRC_LIMIT_MIN == H4.G5_SRC_MIN == -478 and FG.SRC_LIMIT_MIN == H4.G4_SRC_MIN == -481, "원천 시각"
        ev = ["2025-06-29 12:00", "2025-12-19 12:00", "2025-12-20 12:00", "2026-01-26 12:00"]
        near = ["2025-06-28 12:00", "2025-06-30 12:00", "2025-12-21 12:00", "2026-01-25 12:00"]
        tr = ["2022-01-07 12:00", "2024-04-17 12:00", "2024-04-18 12:00", "2023-01-21 12:00"]
        gfs = ["2021-06-15 12:00", "2023-05-02 12:00"]
        n = lambda v: H4.expected_nan(pd.DatetimeIndex(v, tz="Asia/Seoul").as_unit("us"))
        assert n(ev).all() and n(tr).all() and n(gfs).all(), "늦은 실행 대상일이 NaN이 아님"
        assert not n(near).any(), "이웃 대상일이 NaN임"
        return passed("1,882회·5,646개(G4와 같음), 원천 시각 −478(G4는 −481), 평가 4일·학습 6일·GFS 늦은 날 NaN, 이웃 날은 값 있음")
    record("G5: 늦은 실행과 결측 위치", "통과", g5_late)

    def g5_frame():
        ts = pd.DatetimeIndex(["2025-06-01 05:00", "2025-06-01 12:00", "2025-06-02 13:00"], tz="Asia/Seoul").as_unit("us").repeat(3)
        base_fr = pd.DataFrame({"site_id": ["PV1", "PV2", "PV3"] * 3, "ts": ts, "gfs_kt": [np.nan] * 3 + [0.5] * 6, **{k: [np.nan] * 3 + [0.4] * 6 for k in G.G2_FEATS}})
        FR = {17: base_fr.copy(), 10: base_fr.copy()}
        src = H4.attach_g5(FR, tab5, "selftest")
        assert list(FR[17].columns) == [*base_fr.columns, "gefs_kt"] and list(FR[10].columns) == list(base_fr.columns), "열 순서·round 10"
        assert src == {"gefs_kt": -478}, f"{src}"
        assert FR[17][list(base_fr.columns)].equals(base_fr), "기존 열 값이 바뀜"
        assert not check_external_uniform(FR[17], H4.G5_FEATS), "F4에 걸림"
        late = pd.DatetimeIndex(["2025-06-29 12:00"], tz="Asia/Seoul").as_unit("us")
        t2 = pd.DataFrame([[1.0, 2.0, 3.0]], index=[dt.date(2025, 6, 29)], columns=list(GG.GEFS_FS))
        wrong = {17: pd.DataFrame({"site_id": ["PV1"], "ts": late, "gfs_kt": [0.5], **{k: [0.4] for k in G.G2_FEATS}}), 10: None}
        dup = {17: base_fr.assign(gefs_kt=0.1), 10: base_fr.copy()}
        for name, fr, tab in (("늦은 실행에 값이 있음", wrong, t2), ("G2 열 없음", {17: base_fr.drop(columns="gfs_kt_jeju"), 10: base_fr.copy()}, tab5), ("열이 이미 있음", dup, tab5)):
            try:
                H4.attach_g5(fr, tab, "selftest")
            except AssertionError:
                continue
            return "다름", f"{name}: 통과함"
        return passed("F4 통과, G2 열 뒤에 붙음, 기존 열·round 10 그대로, 결측 위치가 다르거나 G2 열이 없거나 열이 이미 있으면 멈춤")
    record("G5: 같은 시각 같은 값·결측 위치", "통과", g5_frame)

    def g5_same():
        from cv3_fx import FX_FEATS, make_cfg
        cfg = make_cfg({f: -420 for f in FX_FEATS})
        g2 = {**cfg, "extra": list(cfg["extra"]) + G.GFS_FEATS + G.G2_FEATS}
        f2, f5 = P.feats_for(g2), P.feats_for({**g2, "extra": list(g2["extra"]) + H4.G5_FEATS})
        assert len(f2) == 163 and len(f5) == 164 and f5[:163] == f2 and f5[163:] == ["gefs_kt"], f"{len(f2)}, {len(f5)}"
        assert "gefs_tcdc_spr" not in f5, "G4 열이 들어감"
        return passed("앞 163개 열 이름·순서가 G2와 같고 gefs_kt 1개가 뒤에 붙어 164개 (G4 열 없음)")
    record("G5: G2 불변", "통과", g5_same)

    def g5_kinds():
        assert not LC.kind_problems(H4.G5_FEATS, H4.G5_KINDS), "external_gefs·solar_calc가 허용되지 않음"
        assert "external_gefs" in LC.EXTERNAL_KINDS, "F4 대상"
        assert H4.G5_SRC_MIN == -478, "원천 시각"
        P.check_no_leak(H4.G5_FEATS, {**E4, "extra_src": {"gefs_kt": -478}, "extra_kind": H4.G5_KINDS}, base, where="selftest")
        try:
            P.check_no_leak(H4.G5_FEATS, {**E4, "extra_src": {"gefs_kt": -419}, "extra_kind": H4.G5_KINDS}, base, where="selftest")
        except AssertionError:
            return passed("external_gefs·solar_calc 허용·F4 대상, −478 통과, −419는 누출 검사 실패")
        return "다름", "−419가 통과함"
    record("G5: 원천 종류·시각", "통과", g5_kinds)

    def g5_cfg():
        import train_final as TF
        with open(os.path.join(P.ROOT, "config", "csfxg2_cfg.json"), encoding="utf-8") as fh:
            g2 = _json.load(fh)["cfg"]
        with open(os.path.join(P.ROOT, "config", "csfxg5_cfg.json"), encoding="utf-8") as fh:
            g5 = _json.load(fh)["cfg"]
        assert g5 == {**g2, "gfs": "G5"}, f"{g5}"
        try:
            TF.fx_cfg({**g5, "lowdemand": "H"}, None, None, None)
        except SystemExit:
            pass
        else:
            return "다름", "H 조합이 통과함"
        keep = H4.G5_MANIFEST_SHA256
        H4.G5_MANIFEST_SHA256 = None
        try:
            H4.load_avg_table()
        except ValueError:
            return passed("G2와 gfs 값만 다름, H 조합은 거부, 새 manifest 해시가 없으면 저장본을 읽지 않음")
        finally:
            H4.G5_MANIFEST_SHA256 = keep
        return "다름", "해시 없이 저장본을 읽음"
    record("G5: cfg와 저장본 해시 잠금", "통과", g5_cfg)

    def g5_gate():
        assert C5.sub_gate("리더보드 후보", -1.2) and C5.sub_gate("리더보드 후보", -3.0), "기준 이하가 막힘"
        assert not C5.sub_gate("리더보드 후보", -1.19) and not C5.sub_gate("차이 없음(유지)", -3.0) and not C5.sub_gate("기각", -3.0), "기준 미달이 통과함"

        def mk(delta, final="리더보드 후보"):
            rows = []
            for s in C5.RUN_SETS:
                for f in C5.JUDGE:
                    rows += [(f"cv3g2:G2:{s}:{f}", "x", 0, 100e6, 0, 0), (f"cv3g5:G5:{s}:{f}", "x", 0, 100e6 + delta * 1e6, 0, 0)]
            rows.append((C5.MEMO, f"[G5] 판정 v2 fold2·3 → 리더보드 후보, 최종 {final}. A {delta}.", "NA", "NA", "NA", "NA"))
            return pd.DataFrame(rows, columns=["experiment", "change", "val_S", "val_W", "val_R", "val_AE_kwh"])
        log, bad = mk(-1.5), mk(-1.0)
        no_memo = log[log.experiment != C5.MEMO]
        assert C5.gate_from_log(log)[0] and not C5.gate_from_log(bad)[0] and not C5.gate_from_log(no_memo)[0], "생성 기준 확인이 다름"
        assert not C5.gate_from_log(mk(-3.0, "차이 없음(유지)"))[0], "판정이 차이 없음인데 통과"
        return passed("리더보드 후보 + A ≤ −1.2M만 통과, 기록이 없거나 A가 모자라면 불통과")
    record("G5: 제출 파일 생성 기준", "통과", g5_gate)

    # ---- [P2] 묶음 모델 50:50 결합 (합성 값, 학습 없음)
    import cv3_p2 as CP
    import make_p2_submission as MP
    import make_dg_submission as MD
    import check_fx_sub as CF
    import diag_fx_gap as DF
    import cv3_site_group as SG
    from cv3_seedsets import SETS

    def p2_blend():
        S, Mo = np.array([10.0, 0.0, 4.0, 8.0]), np.array([20.0, np.nan, 0.0, 8.0])
        got = CP.blend(S, Mo)
        assert np.array_equal(got, [15.0, 0.0, 2.0, 8.0]), f"{got}"
        s_, t, tb = -0.01, np.array([3.0, 3.0, 5.0, 0.5]), 1.0
        a = CP.dg_apply(got, s_, t, tb)
        b = CP.blend(CP.dg_apply(S, s_, t, tb), CP.dg_apply(np.where(np.isnan(Mo), S, Mo), s_, t, tb))
        assert np.allclose(a, b, atol=1e-12), f"순서에 따라 값이 다름 {a} {b}"
        assert np.array_equal(CP.dg_apply(S, 0.0, t, tb), S), "s = 0이면 그대로"
        assert CP.dg_apply(np.array([1.0]), -2.0, np.array([3.0]), 1.0)[0] == 0.0, "0 미만을 자르지 않음"
        return passed("0.5·S + 0.5·M, 모델 없는 시각은 S, 결합 뒤 DG와 DG 뒤 결합의 값이 같고 0 미만은 0")
    record("P2: 결합과 DG 순서", "통과", p2_blend)

    def p2_ratio():
        assert CP.BLEND_WEIGHT == 0.5, f"{CP.BLEND_WEIGHT}"
        for name in ("cv3_p2.py", "make_p2_submission.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
            assert not [a for a in args if "weight" in a or "ratio" in a or "blend" in a], f"{name}: 비율 인자 {args}"
        return passed("비율 0.5 고정, 비율을 바꾸는 인자 없음")
    record("P2: 비율 고정", "통과", p2_ratio)

    def p2_model():
        from cv3_fx import FX_FEATS, make_cfg
        cfg = make_cfg({f: -420 for f in FX_FEATS})
        g2 = {**cfg, "extra": list(cfg["extra"]) + G.GFS_FEATS + G.G2_FEATS}
        e4_in, g2_in = CP.group_inputs(E4), CP.group_inputs(g2)
        assert len(e4_in) == 78 and len(g2_in) == 157, f"{len(e4_in)}, {len(g2_in)}"
        assert set(e4_in) <= set(g2_in) and not set(CP.DROP) & set(g2_in), "입력 구성"
        assert len(CP.group_feats(e4_in)) == 82 and len(CP.group_feats(g2_in)) == 161, "묶음 피처 수"
        assert SG.G_PARAMS == dict(num_leaves=31, min_data_in_leaf=50, learning_rate=0.05) and SG.G_ROUNDS == 500, "묶음 모델 설정"
        assert SETS["S1"] == [2024, 31337, 1234] and SETS["S2"] == [11, 99, 777], "시드"
        return passed("입력 E4 78개 → G2 157개, 묶음 피처 82개 → 161개, 설정·시드는 E4 때와 같음")
    record("P2: 묶음 모델 입력과 설정", "통과", p2_model)

    def p2_eval():
        ts = pd.DatetimeIndex(["2025-06-01 05:00", "2025-06-01 12:00"], tz="Asia/Seoul").as_unit("us").repeat(3)
        fr = pd.DataFrame({"site_id": ["PV1", "PV2", "PV3"] * 2, "ts": ts, "cap": [10.0, 30.0, 20.0] * 2, "elev": [-1.0] * 3 + [40.0] * 3, "x": [9.0] * 3 + [1.0, 2.0, np.nan]})
        comp = pd.Series({"PV1": "G1", "PV2": "G1", "PV3": "G2"})
        g = CP.eval_group_frame({17: fr, 10: fr}, comp, ["x"], both=lambda a, b: a)
        assert len(g) == 2 and (g.ts == ts[3]).all(), f"야간 행이 들어감 {len(g)}"
        a = g.set_index("group")
        assert abs(a.x_g["G1"] - 1.75) < 1e-9 and np.isnan(a.x_g["G2"]), f"가중 평균 {a.x_g.to_dict()}"
        assert a.cap_active.to_dict() == {"G1": 40.0, "G2": 20.0}, f"{a.cap_active.to_dict()}"
        CP.check_eval_frame(g.assign(hour=1, doy_sin=0.0, doy_cos=0.0), ["x"], pd.Series({"G1": 40.0, "G2": 20.0}))
        for name, kw in (("설비용량 다름", {"group_cap": pd.Series({"G1": 41.0, "G2": 20.0})}), ("열 없음", {"group_cap": pd.Series({"G1": 40.0, "G2": 20.0}), "feats": ["y"]})):
            try:
                CP.check_eval_frame(g, kw.get("feats", ["x"]), kw["group_cap"])
            except AssertionError:
                continue
            return "다름", f"{name}: 통과함"
        return passed("태양고도 > 0 행만, 실적 없이 만들고 설비용량 가중 평균, cap_active = 구성 합, 어긋나면 멈춤")
    record("P2: 평가 구간 묶음 프레임", "통과", p2_eval)

    def p2_merge():
        ts = pd.DatetimeIndex(["2025-06-01 05:00", "2025-06-01 12:00"], tz="Asia/Seoul").as_unit("us")
        g = pd.DataFrame({"group": ["G2", "G2", "G1"], "ts": [ts[1], ts[0], ts[1]]})
        gp = pd.DataFrame({"group": ["G1", "G2"], "ts": [ts[1], ts[1]], "fc_group": [7.0, 9.0]})
        got = CP.attach_group(g, gp)
        assert got[0] == 9.0 and np.isnan(got[1]) and got[2] == 7.0, f"{got}"
        try:
            CP.attach_group(g, pd.concat([gp, gp]))
        except Exception:
            pass
        else:
            return "다름", "키가 겹쳐도 통과함"
        fc = pd.DataFrame({"group": ["G1", "G1"], "ts": ["a", "b"], "forecast_kwh": [0.0, 10.0]})
        out = MP.blend_forecast(fc, pd.DataFrame({"group": ["G1"], "ts": ["b"], "fc_group": [20.0]}))
        assert out.forecast_kwh.tolist() == [0.0, 15.0] and out.ts.tolist() == ["a", "b"], f"{out.to_dict()}"
        return passed("행 순서 유지, 없는 시각은 S, 키가 겹치면 멈춤, 제출 파일 결합도 같은 계산")
    record("P2: 묶음 예측 붙이기", "통과", p2_merge)

    def p2_links():
        assert MD.DG_SRC_BLEND[("cs", "F1", "G2", "P2")]["s_row"] == "cv3p2:P2:{}:fold3", "DG 원본"
        assert CF.PRESETS["P2"] == ("[P2-SUB]", "e4csfxgr5_mirror_dg", 60133.6, True) and CF.REPRO_KEY["P2"][0] == "make_p2_submission", "제출 조건"
        d = DF.PRESETS["P2"]
        assert d["blend"] and d["cand_sub"] == "e4csfxgrb5_mirror_dg" and d["base_sub"] == "e4csfxgr5_mirror_dg" and d["base_tag"] == "E4csF1G2", "차이 크기 점검"
        assert not DF.PRESETS["G4"].get("blend"), "기존 항목에 결합 표시가 들어감"
        assert MP.SRC_SHA256 == "6D58DBACF8D0F6D907FE8A18158678E783D20377539BF79368259B999CFACC0D" and MP.SEEDS == [7, 42, 123, 2024, 31337] and MP.DST == "e4csfxgrb5_mirror", "제출 파일 고정값"
        return passed("DG 원본·제출 조건·차이 크기 점검이 P2로 연결됨, 입력 해시와 시드 5개 고정")
    record("P2: 제출 경로 연결", "통과", p2_links)

    def p2_path():
        bad = []
        with open(os.path.join(P.ROOT, "src", "cv3_p2.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        for n in ast.walk(tree):
            mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            bad += [m for m in mods if m.split(".")[0] in ("http", "urllib", "socket", "requests", "ssl", "ftplib", "aiohttp")]
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and "smp.csv" in n.value:
                bad.append(n.value)
        return ("다름", str(bad)) if bad else passed("네트워크 import 없음, 평가 구간 smp.csv 경로 없음")
    record("P2: 네트워크·평가 구간 SMP 읽기 없음", "통과", p2_path)

    # ---- [P1] 저장 예측 앙상블 (합성 값, 학습 없음)
    import json
    import cv3_p1 as C1
    import make_p1_submission as M1

    def p1_mean():
        xs = [np.array([4.0, 0.0, 8.0]), np.array([8.0, 0.0, 8.0]), np.array([0.0, 4.0, 8.0]), np.array([4.0, 0.0, 8.0])]
        got = C1.ensemble(xs)
        assert np.array_equal(got, [4.0, 1.0, 8.0]), f"{got}"
        s_, t, tb = -0.01, np.array([3.0, 5.0, 0.5]), 1.0
        a = CP.dg_apply(got, s_, t, tb)
        b = C1.ensemble([CP.dg_apply(x, s_, t, tb) for x in xs])
        assert np.allclose(a, b, atol=1e-12), f"순서에 따라 값이 다름 {a} {b}"
        for bad in (xs[:3], xs + [xs[0]], [xs[0], xs[1], xs[2], np.array([1.0, np.nan, 2.0])], [xs[0], xs[1], xs[2], np.array([1.0])]):
            try:
                C1.ensemble(bad)
            except ValueError:
                continue
            return "다름", f"잘못된 입력이 통과함 ({len(bad)}개)"
        return passed("네 모델 평균, 평균 뒤 DG와 DG 뒤 평균의 값이 같고, 모델 수·길이·NaN이 어긋나면 멈춤")
    record("P1: 평균과 DG 순서", "통과", p1_mean)

    def p1_bound():
        rng = np.random.default_rng(0)
        a, wt = rng.uniform(0, 50, 200), rng.uniform(0, 5, 200)
        xs = [np.clip(a + rng.normal(0, 8, 200), 0, None) for _ in C1.MODELS]
        ws = [float((wt * np.abs(x - a)).sum()) for x in xs]
        w1 = float((wt * np.abs(C1.ensemble(xs) - a)).sum())
        eff = C1.check_bound(w1, ws)
        assert eff > 0 and abs(eff - (np.mean(ws) - w1)) < 1e-9, f"{eff}"
        assert abs(C1.check_bound(5.0, [5.0, 5.0, 5.0, 5.0])) < 1e-12, "모두 같으면 분산 효과 0"
        try:
            C1.check_bound(np.mean(ws) + 1.0, ws)
        except AssertionError:
            return passed(f"P1 W ≤ 네 모델 W 평균 (합성 분산 효과 {eff:,.1f}), 어긋나면 멈춤")
        return "다름", "상한을 넘어도 통과함"
    record("P1: 상한 부등식", "통과", p1_bound)

    def p1_fixed():
        assert C1.WEIGHT == 0.25 and C1.MODELS == ("G2", "G3", "G4", "H") and C1.BASE == "G2", f"{C1.WEIGHT} {C1.MODELS}"
        assert C1.TAGS == {"G2": "E4csF1G2", "G3": "E4csF1G3", "G4": "E4csF1G4", "H": "E4csF1G2H"}, f"{C1.TAGS}"
        assert C1.LOGS == {"G2": "cv3g2:G2", "G3": "cv3g3:G3", "G4": "cv3g4:G4", "H": "cv3h:H"}, f"{C1.LOGS}"
        for name in ("cv3_p1.py", "make_p1_submission.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
            assert not [a for a in args if "weight" in a or "ratio" in a or "model" in a or "blend" in a], f"{name}: 구성 인자 {args}"
        return passed("가중치 1/4, 모델 네 개, 저장 태그·로그 접두사 고정, 바꾸는 인자 없음")
    record("P1: 가중치와 모델 고정", "통과", p1_fixed)

    def p1_rows():
        ts = pd.DatetimeIndex(["2025-06-01 11:00", "2025-06-01 12:00"], tz="Asia/Seoul").as_unit("us")
        g = pd.DataFrame({"group": ["G1", "G1"], "ts": ts, "actual": [1.0, 2.0]})
        ok = dict.fromkeys(C1.MODELS, g)
        C1.same_rows(ok)
        cases = {"행": {**ok, "H": g.assign(ts=ts[::-1])}, "실적": {**ok, "G4": g.assign(actual=[1.0, 3.0])}, "구성": {m: g for m in C1.MODELS[:3]}}
        for name, fr in cases.items():
            try:
                C1.same_rows(fr)
            except AssertionError:
                continue
            return "다름", f"{name}이 달라도 통과함"
        fc = pd.DataFrame({"group": ["G1", "G1"], "ts": ["a", "b"], "forecast_kwh": [0.0, 8.0]})
        fr = dict.fromkeys(C1.MODELS, fc)
        out = M1.average_forecasts({**fr, "H": fc.assign(forecast_kwh=[4.0, 0.0])})
        assert out.forecast_kwh.tolist() == [1.0, 6.0] and out.ts.tolist() == ["a", "b"], f"{out.to_dict()}"
        for name, bad in (("행", {**fr, "G3": fc.assign(ts=["b", "a"])}), ("열", {**fr, "G4": fc.rename(columns={"forecast_kwh": "x"})}), ("구성", {m: fc for m in C1.MODELS[:3]})):
            try:
                M1.average_forecasts(bad)
            except AssertionError:
                continue
            return "다름", f"제출 파일: {name}이 달라도 통과함"
        return passed("묶음 행·실적·모델 구성이 어긋나면 멈춤, 제출 파일 평균도 같은 계산")
    record("P1: 행 불일치 시 멈춤", "통과", p1_rows)

    def p1_gate():
        assert C1.SUB_A_MAX == -1.2, f"{C1.SUB_A_MAX}"
        cand, keep = "리더보드 후보", "차이 없음(유지)"
        assert C1.sub_gate(cand, -1.2) and C1.sub_gate(cand, -3.0), "기준 안쪽이 막힘"
        assert not C1.sub_gate(cand, -1.19) and not C1.sub_gate(keep, -3.0), "기준 밖이 통과함"
        def lg(w_cand, final):
            rows = [{"experiment": f"cv3p1:P1:{s}:{f}", "change": "x", "val_W": w_cand} for s in ("S1", "S2") for f in ("fold2", "fold3")]
            rows += [{"experiment": f"cv3g2:G2:{s}:{f}", "change": "x", "val_W": 100e6} for s in ("S1", "S2") for f in ("fold2", "fold3")]
            rows.append({"experiment": C1.MEMO, "change": f"판정 v2 fold2·3 → {final}, 최종 {final}. A 값", "val_W": "NA"})
            return pd.DataFrame(rows)
        assert C1.gate_from_log(lg(98.5e6, cand))[0], "A −1.5, 후보인데 막힘"
        assert not C1.gate_from_log(lg(99.5e6, cand))[0], "A −0.5인데 통과"
        assert not C1.gate_from_log(lg(98.5e6, keep))[0], "차이 없음인데 통과"
        assert not C1.gate_from_log(pd.DataFrame(columns=["experiment", "change", "val_W"]))[0], "기록 없음인데 통과"
        return passed("리더보드 후보 + A ≤ −1.2M만 통과, 경계 −1.2 통과·−1.19 막힘, 기록이 없으면 막힘")
    record("P1: 제출 파일 생성 기준", "통과", p1_gate)

    def p1_pairs():
        a = np.arange(1.0, 7.0)
        err = {"G2": a, "G3": 2 * a, "G4": -a, "H": a + np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])}
        fc = {"G2": a, "G3": a + 1.0, "G4": a, "H": a}
        mask = np.array([True] * 5 + [False])
        corr, size = C1.pair_stats(err, fc, mask, 2.0)
        assert len(corr) == 6 and len(size) == 6, f"{len(corr)}"
        assert abs(corr[("G2", "G3")] - 1) < 1e-12 and abs(corr[("G2", "G4")] + 1) < 1e-12, f"{corr}"
        assert abs(size[("G2", "G3")] - 0.5) < 1e-12 and size[("G2", "G4")] == 0.0, f"{size}"
        return passed("6쌍, 한낮 행만 쓰고 상관과 차이 크기 계산이 손 계산과 같음")
    record("P1: 모델 쌍별 참고 출력", "통과", p1_pairs)

    def p1_links():
        assert MD.DG_SRC_BLEND[("cs", "F1", "G2", "P1")]["s_row"] == "cv3p1:P1:{}:fold3", "DG 원본"
        assert CF.PRESETS["P1"] == ("[P1-SUB]", "e4csfxgr5_mirror_dg", 60133.6, True) and CF.REPRO_KEY["P1"][0] == "make_p1_submission", "제출 조건"
        assert CF.P1_INPUTS == tuple(M1.INPUTS[m] for m in C1.MODELS) and CF.P1_SRC_SHA256 == M1.SRC_SHA256, "제출 조건의 입력"
        assert set(CF.REPRO_MANIFEST) >= {"G3", "G4"} and "P1" not in CF.REPRO_MANIFEST, "manifest 경로"
        d = DF.PRESETS["P1"]
        assert d["ensemble"] and not d.get("blend") and d["cand_sub"] == "e4csfxgra5_mirror_dg" and d["base_sub"] == "e4csfxgr5_mirror_dg" and d["cand_log"].startswith("cv3p1:P1:"), "차이 크기 점검"
        assert not DF.PRESETS["P2"].get("ensemble"), "P2에 평균 표시가 들어감"
        assert M1.SRC_SHA256 == "6D58DBACF8D0F6D907FE8A18158678E783D20377539BF79368259B999CFACC0D" and M1.SEEDS == [7, 42, 123, 2024, 31337] and M1.DST == "e4csfxgra5_mirror", "제출 파일 고정값"
        assert M1.INPUTS == {"G2": "e4csfxgr5_mirror", "G3": "e4csfxgv5_mirror", "G4": "e4csfxgs5_mirror", "H": "e4csfxgrh5_mirror"}, "입력 이름"
        for m, name in M1.CONFIGS.items():
            with open(os.path.join(P.ROOT, "config", name), encoding="utf-8") as fh:
                got = json.load(fh)["cfg"]
            assert got.get("gfs") == {"G2": "G2", "G3": "G3", "G4": "G4", "H": "G2"}[m] and got.get("lowdemand") == ("H" if m == "H" else None), f"{name}: {got}"
        return passed("DG 원본·제출 조건·차이 크기 점검이 P1로 연결됨, 입력 이름·설정 파일·해시·시드 고정")
    record("P1: 제출 경로 연결", "통과", p1_links)

    def p1_made():
        cfg = {"gfs": "G3"}
        def row(c, seeds="[7, 42, 123, 2024, 31337]", res="통과"):
            return {"file": f"outputs/submissions/{M1.INPUTS['G3']}/", "method": f"x | cfg={json.dumps(c)} | y | 시드 {seeds} 중앙값 | 생성만(미제출)", "local_S": "NA", "check": res}
        assert M1.check_made(pd.DataFrame([row(cfg)]), "G3", cfg) is None, "정상 기록이 막힘"
        for name, r in (("cfg", row({"gfs": "G2"})), ("시드", row(cfg, seeds="[7, 42, 123]")), ("통과", row(cfg, res="실패"))):
            if M1.check_made(pd.DataFrame([r]), "G3", cfg) is None:
                return "다름", f"{name}이 달라도 통과함"
        if M1.check_made(pd.DataFrame(columns=["file", "method", "local_S", "check"]), "G3", cfg) is None:
            return "다름", "기록이 없어도 통과함"
        return passed("입력의 생성 기록에서 cfg·시드 5개·통과를 확인, 어긋나거나 없으면 멈춤")
    record("P1: 입력 생성 기록 확인", "통과", p1_made)

    def p1_path():
        bad = []
        for name in ("cv3_p1.py", "make_p1_submission.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            for n in ast.walk(tree):
                mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                bad += [m for m in mods if m.split(".")[0] in ("http", "urllib", "socket", "requests", "ssl", "ftplib", "aiohttp")]
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and "smp.csv" in n.value:
                    bad.append(n.value)
        return ("다름", str(bad)) if bad else passed("네트워크 import 없음, 평가 구간 smp.csv 경로 없음")
    record("P1: 네트워크·평가 구간 SMP 읽기 없음", "통과", p1_path)


# ---------------------------------------------------------------- [P3] CatBoost (합성 값, 대회 데이터 학습 없음)
def p3_frames(train_src: dict, cfg: dict, n: int = 1500) -> tuple:
    """train_predict가 요구하는 열을 갖춘 합성 프레임. 반환 (학습 F, 실측 gen_raw, 시작, 끝)."""
    rng = np.random.default_rng(3)
    cols = sorted(set(P.FC_ALL) | {c for c in P.feats_for(cfg) if not c.endswith(("_r10", "_d"))})
    ts = pd.date_range("2023-03-01 00:00", periods=n, freq="h", tz="Asia/Seoul").as_unit("us")
    fr = {}
    for r, off in ((17, 0.0), (10, 0.1)):
        d = pd.DataFrame(rng.normal(size=(n, len(cols))) + off, columns=cols, dtype="float32")
        d["site_id"], d["ts"], d["cap"] = "PV1", ts, 100.0
        d["ghi_cs"] = rng.uniform(0.0, 900.0, n)
        d["elev"] = 30.0
        d["y"] = rng.uniform(0.0, 1.0, n).astype("float32")
        d["exclude"] = False
        fr[r] = d
    fr[10]["ghi_cs"], fr[10]["y"], fr[10]["cap"] = fr[17].ghi_cs, fr[17].y, fr[17].cap
    fr["src"] = train_src
    gen = pd.DataFrame({"site_id": "PV1", "ts": ts, "energy": rng.uniform(0.0, 100.0, n)})
    return fr, gen, ts[1000], ts[1400]


def p3_tests(train_src: dict) -> None:
    import ast, importlib.util, json, math
    import cv3_p3 as C
    from cv3_seedsets import SETS
    smp = P.load_smp_train()
    cfg = {**E4, "target": "cs"}
    F, gen, start, end = p3_frames(train_src, cfg)
    ts = F[17].ts
    tr_mask = (ts < start).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    for r in P.ROUNDS:                               # 야간 행 (태양고도 ≤ 0)은 예측이 0이어야 한다
        PR[r].loc[PR[r].index[:50], "elev"] = -5.0
    real_fit = P.fit

    def same_as_pipeline():
        lgb_fit = lambda X, y, w, seed: real_fit(X, y, w, objective="l1", params={"seed": seed}, n_rounds=10)
        want = P.train_predict({**cfg, "params": {"seed": 7}, "n_rounds": 10}, F, PR, tr_mask, smp)
        got, *_ = C.train_predict_cb({**cfg, "n_rounds": 10}, F, PR, tr_mask, smp, 7, fit_fn=lgb_fit)
        assert np.array_equal(want, got), f"최대 차이 {np.abs(want - got).max()}"
        return passed(f"LightGBM을 주입하면 pipeline.train_predict와 값이 정확히 같음, 행 {len(got):,}개")
    record("P3: 학습 경로가 pipeline.train_predict와 같음", "통과", same_as_pipeline)

    def target_weight():
        seen = {}

        class Stub:
            def predict(self, X):
                return np.full(len(X), 0.5)

        def stub_fit(X, y, w, seed):
            seen.update(X=X, y=np.asarray(y), w=np.asarray(w), seed=seed)
            return Stub()
        p, m, feats, timer = C.train_predict_cb(cfg, F, PR, tr_mask, smp, 11, fit_fn=stub_fit)
        x = F[17][tr_mask]
        d = np.maximum(x.ghi_cs.to_numpy(dtype="float64") / 1000.0, P.CS_FLOOR)
        assert seen["seed"] == 11 and len(seen["y"]) == int(tr_mask.sum()), "시드·학습 행 수"
        assert np.array_equal(seen["y"], np.clip(x.y.to_numpy() / d, 0.0, P.CS_RATIO_MAX)), "목표 r = clip(y ÷ d, 0, 3)"
        assert np.array_equal(seen["w"], P.weights(x, "smpkcap", smp) * d), "가중치 SMP × k × 설비용량 × d"
        assert list(seen["X"].columns) == feats and (seen["X"].dtypes == "float32").all(), "입력 열·dtype"
        dp = np.maximum(PR[17].ghi_cs.to_numpy(dtype="float64") / 1000.0, P.CS_FLOOR)
        want = np.where(PR[17].elev.to_numpy() > 0, np.clip(0.5 * dp, 0.0, 1.2), 0.0) * PR[17].cap.to_numpy()
        assert np.allclose(p, want, atol=1e-9), "예측 clip(p × d, 0, 1.2) × 설비용량, 야간 0"
        assert (p[:50] == 0.0).all() and (p[50:] > 0.0).all(), "야간 행"
        assert timer["fit"] >= 0 and timer["predict"] >= 0, "시간"
        return passed("목표·가중치·입력 float32·클립·야간 0이 cs 경로와 같음")
    record("P3: 목표·가중치·클립·야간 0", "통과", target_weight)

    def formula():
        assert abs(C.expected_reduction(1.0, 1.0)) < 1e-12, "x = 1, ρ = 1이면 이득 0"
        assert abs(C.expected_reduction(1.0, 0.5) - C.n_model_reduction(0.5, 2)) < 1e-12, "n = 2, x = 1이면 두 식이 같음"
        for x, rho in {1.00: 0.964, 1.05: 0.869, 1.10: 0.781, 1.20: 0.620, 1.30: 0.476}.items():
            assert C.screen_pass(C.expected_dw(x, rho - 0.001)) and not C.screen_pass(C.expected_dw(x, rho + 0.001)), f"표 x {x}, ρ {rho}"
        assert C.screen_pass(C.expected_dw(0.95, 0.999)), "x 0.95는 어떤 ρ든 통과"
        assert not C.screen_pass(-1.2) and C.screen_pass(-1.2000001) and not C.screen_pass(-1.19), "경계는 불통과"
        assert abs(-C.n_model_reduction(0.991, 4) * C.G2_MEAN_M - (-0.45)) < 0.01, "P1 검산"
        assert abs(-C.expected_reduction(1.108, 0.90) * C.G2_MEAN_M - 3.6) < 0.05, "P2 검산"
        assert abs(1.2 / C.G2_MEAN_M - 0.009098) < 1e-6 and C.THRESH_M == -1.2, "문턱"
        return passed("예상 감소율 식, 설계 3장 표, 경계 불통과, P1 −0.45M·P2 +3.6M 검산")
    record("P3: 예상 감소율과 문턱", "통과", formula)

    def blend_order():
        S, Co = np.array([10.0, 0.0, 4.0]), np.array([20.0, 0.0, 0.0])
        got = C.blend(S, Co)
        assert np.array_equal(got, [15.0, 0.0, 2.0]), f"{got}"
        s_, t, tb = -0.01, np.array([3.0, 3.0, 5.0]), 1.0
        a, b = C.dg_apply(got, s_, t, tb), C.blend(C.dg_apply(S, s_, t, tb), C.dg_apply(Co, s_, t, tb))
        assert np.allclose(a, b, atol=1e-12), f"순서에 따라 값이 다름 {a} {b}"
        assert C.dg_apply(np.array([1.0]), -2.0, np.array([3.0]), 1.0)[0] == 0.0, "0 미만을 자르지 않음"
        for bad in (np.array([1.0, np.nan, 1.0]), np.array([1.0, 1.0])):
            try:
                C.blend(S, bad)
            except ValueError:
                continue
            return "다름", "NaN이나 길이 차이가 통과함"
        return passed("0.5·S + 0.5·C, 결합 뒤 DG와 DG 뒤 결합의 값이 같고 0 미만은 0, NaN·길이 차이는 멈춤")
    record("P3: 결합과 DG 순서", "통과", blend_order)

    def ratio():
        assert C.BLEND_WEIGHT == 0.5, f"{C.BLEND_WEIGHT}"
        with open(os.path.join(P.ROOT, "src", "cv3_p3.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
        bad = [a for a in args if any(k in a for k in ("weight", "ratio", "blend", "depth", "iter", "lr", "seed", "thresh"))]
        assert not bad, f"비율·설정을 바꾸는 인자 {bad}"
        return passed("비율 0.5 고정, 비율·설정·시드·문턱을 바꾸는 인자 없음")
    record("P3: 비율·설정 인자 없음", "통과", ratio)

    def seeds():
        assert SETS["S1"] == [2024, 31337, 1234] and SETS["S2"] == [11, 99, 777], f"{SETS}"
        assert (C.SCREEN_SET, C.SCREEN_FOLD, C.SCREEN_SEED) == ("S1", "fold3", 2024), "1단계 칸"
        assert C.TAG == "E4csF1G2cb" and C.BASE_TAG == "E4csF1G2", "저장 이름"
        return passed("S1·S2 시드, 1단계 칸 fold3·S1·시드 2024, 저장 이름이 설계와 같음")
    record("P3: 시드 세트와 1단계 칸", "통과", seeds)

    def repro():
        with tempfile.TemporaryDirectory() as td:
            a, b, c, e = (os.path.join(td, f"{n}.parquet") for n in "abce")
            x = pd.DataFrame({"site_id": ["PV1", "PV2"], "kwh_2024": [1.0, 2.0]})
            x.to_parquet(a, index=False)
            x.to_parquet(b, index=False)
            x.assign(kwh_2024=[1.0, 2.0000001]).to_parquet(c, index=False)
            x.assign(other=[5.0, 6.0]).to_parquet(e, index=False)
            got = [C.repro_result(a, p, "kwh_2024")[0] for p in (b, c, e)]
            assert got == ["같음", "값 다름", "파일만 다름"], f"{got}"
        C.stop_on_repro("같음", "")
        for state in ("값 다름", "파일만 다름"):
            try:
                C.stop_on_repro(state, "")
            except SystemExit:
                continue
            return "다름", f"{state}인데 멈추지 않음"
        return passed("같은 파일은 같음, 값이 다르거나 파일만 다르면 잡아내 멈춤")
    record("P3: 재현성 검사가 다른 파일을 잡아냄", "통과", repro)

    def no_catboost():
        had, old = "catboost" in sys.modules, sys.modules.get("catboost")
        sys.modules["catboost"] = None               # import catboost가 ImportError를 내게 한다
        try:
            C.load_catboost()
        except SystemExit as e:
            assert "catboost를 불러올 수 없음" in str(e.code), f"{e.code}"
            return passed("catboost가 없으면 안내 문구와 함께 멈춤")
        finally:
            if had:
                sys.modules["catboost"] = old
            else:
                del sys.modules["catboost"]
        return "다름", "멈추지 않음"
    record("P3: catboost 없으면 명확히 중단", "통과", no_catboost)

    def branch():
        assert C.mode_of(2400.0) == C.MODE3 and C.mode_of(2401.0) == C.MODE1 and C.mode_of(2400.5) == C.MODE1 and C.mode_of(1.0) == C.MODE3, "40분 분기"
        assert C.T1_MAX_SEC == 2400, f"{C.T1_MAX_SEC}"
        return passed("40:00은 3시드, 40:01은 1시드")
    record("P3: 40분 분기", "통과", branch)

    def reuse():
        feats = ["a", "b"]
        now = C.meta_now(feats)
        assert C.reuse_problems({**now, "resolved": {}}, now) == [], "같은 설정인데 막힘"
        for k, bad in (("catboost", "1.2.9"), ("params", {**C.CB_PARAMS, "depth": 6}), ("n_feats", 3), ("feats_sha", C.feats_sha(["a", "c"]))):
            assert C.reuse_problems({**now, k: bad}, now), f"{k} 차이를 못 잡음"
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "s.json")
            try:
                C.stage2_gate(p)
            except SystemExit:
                pass
            else:
                return "다름", "1단계 기록 없이 2단계가 시작됨"
            for j, ok in (({"passed": True, "repro": "같음"}, True), ({"passed": False, "repro": "같음"}, False), ({"passed": True, "repro": "값 다름"}, False)):
                with open(p, "w", encoding="utf-8") as fh:
                    json.dump(j, fh)
                try:
                    C.stage2_gate(p)
                    got = True
                except SystemExit:
                    got = False
                assert got == ok, f"{j}: {got}"
        return passed("설정·버전·피처가 다르면 재사용 안 함, 문턱 불통과·재현성 실패면 2단계 시작 안 함")
    record("P3: 재사용·2단계 시작 검사", "통과", reuse)

    def rule_words():
        with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            text = fh.read()
        assert C.rule_text() in text, f"문구 없음: {C.rule_text()}"
        assert C.RULE_KEY_SCREEN in text and C.RULE_KEY in text, "규칙 머리"
        assert C.CB_PARAMS == dict(loss_function="MAE", leaf_estimation_method="Exact", depth=8, iterations=1200, learning_rate=0.06, bootstrap_type="Bernoulli",
                                   subsample=0.8, rsm=0.8, thread_count=8, allow_writing_files=False), "설정값"
        assert C.PINS == {"catboost": "1.2.10", "numpy": "2.5.3", "pandas": "3.0.6", "lightgbm": "4.7.0"}, "버전"
        try:
            C.check_versions(get=lambda k: "0.0" if k == "catboost" else C.PINS[k])
        except SystemExit:
            return passed("설정값이 CLAUDE.md [P3-SCREEN] 문구와 같고, 버전이 다르면 멈춤")
        return "다름", "버전이 달라도 통과함"
    record("P3: CatBoost 설정이 규칙 문구와 같음", "통과", rule_words)

    def untouched():
        boom = RuntimeError("시험")

        def bad_fit(X, y, w, seed):
            raise boom
        try:
            C.train_predict_cb(cfg, F, PR, tr_mask, smp, 1, fit_fn=bad_fit)
        except RuntimeError:
            pass
        assert P.fit is real_fit, "fit이 복구되지 않음"
        for name in ("pipeline.py", "train_final.py", "cv3.py", "run_all.py", "gfs_features.py", "cv3_fx.py", "make_dg_submission.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            for n in ast.walk(tree):
                mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                bad = [m for m in mods if m.split(".")[0] in ("catboost", "cv3_p3")]
                assert not bad, f"{name}가 {bad}를 불러옴"
        with open(os.path.join(P.ROOT, "requirements.txt"), encoding="utf-8") as fh:
            pins = dict(l.split("#")[0].strip().split("==") for l in fh if "==" in l.split("#")[0])
        with open(os.path.join(P.ROOT, "outputs", "p3_licenses.json"), encoding="utf-8") as fh:
            wheels = json.load(fh)
        assert len(pins) == 20 and len(wheels) == 11 and all(pins.get(k) == v["version"] for k, v in wheels.items()), f"requirements.txt 고정 버전이 설치 기록과 다름 {pins}"
        assert all(pins.get(k) == v for k, v in C.PINS.items()), f"규칙 버전과 다름 {C.PINS}"
        with open(os.path.join(P.ROOT, "src", "cv3_p3.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        top = [m for n in tree.body for m in ([x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else [])]
        assert "catboost" not in top, "cv3_p3가 파일 맨 위에서 catboost를 불러옴 (제출 환경에서 selftest가 깨짐)"
        return passed("학습 뒤(오류 포함) fit 복구, 제출 경로 모듈이 catboost를 직접 불러오지 않음, requirements.txt 20개 버전이 설치 기록·규칙과 같음")
    record("P3: 기존 경로 불변", "통과", untouched)

    def network():
        bad = []
        with open(os.path.join(P.ROOT, "src", "cv3_p3.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        for n in ast.walk(tree):
            mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            bad += [m for m in mods if m.split(".")[0] in ("http", "urllib", "socket", "requests", "ssl", "ftplib", "aiohttp")]
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and "smp.csv" in n.value:
                bad.append(n.value)
        return ("다름", str(bad)) if bad else passed("네트워크 import 없음, 평가 구간 smp.csv 경로 없음")
    record("P3: 네트워크·평가 구간 SMP 읽기 없음", "통과", network)

    def mid_stats():
        t = pd.Series(pd.DatetimeIndex(["2024-07-01 10:00", "2024-07-01 11:00", "2024-07-01 13:00", "2024-07-01 15:00", "2024-07-01 16:00"], tz="Asia/Seoul"))
        assert C.mid_mask(t).tolist() == [False, True, True, True, False], "한낮 칸"
        a, g = np.array([9.0, 10.0, 20.0, 30.0, 9.0]), np.array([1e6, 11.0, 19.0, 33.0, -1e6])
        assert abs(C.rho_mid(a + (g - a), g, a, t) - 1.0) < 1e-12, "같은 오차면 상관 1"
        assert abs(C.rho_mid(a - (g - a), g, a, t) + 1.0) < 1e-12, "반대 오차면 상관 −1 (한낮 밖 큰 값은 무시)"
        got = C.size_mid(g + 1.0, g, t)
        assert abs(got - 1.0 / np.mean([11.0, 19.0, 33.0])) < 1e-12, f"{got}"
        return passed("ts 시 11~15만 쓰고, 오차 상관·예측 차이 크기가 정의와 같음")
    record("P3: 한낮 상관·차이 크기", "통과", mid_stats)

    # ---- [P3-SUB] 제출 경로 (합성 값, 학습 없음)
    import make_p3_submission as M3
    import make_dg_submission as MD
    import check_fx_sub as CF
    import diag_fx_gap as DF

    def sub_links():
        e = MD.DG_SRC_BLEND[("cs", "F1", "G2", "P3")]
        assert e["s_row"] == "cv3p3:P3:{}:fold3" and e["s_log"] == "cv3p3" and e["check_dg"], f"DG 원본 {e}"
        assert CF.PRESETS["P3"] == ("[P3-SUB]", "e4csfxgr5_mirror_dg", 60133.6, True) and CF.REPRO_KEY["P3"][0] == "make_p3_submission", "제출 조건"
        d = DF.PRESETS["P3"]
        assert d["blend_cb"] and d["cand_tag"] == C.TAG and d["base_tag"] == C.BASE_TAG and d["cand_sub"] == "e4csfxgrc5_mirror_dg" and d["base_sub"] == "e4csfxgr5_mirror_dg", "차이 크기 점검"
        assert d["cand_log"].format("S1") == "cv3p3:P3:S1:fold3" and d["base_log"].format("S1") == "cv3g2:G2:S1:fold3", "로그 행"
        assert not any(DF.PRESETS[k].get("blend_cb") for k in DF.PRESETS if k != "P3"), "기존 항목에 표시가 들어감"
        assert M3.SRC_SHA256 == "6D58DBACF8D0F6D907FE8A18158678E783D20377539BF79368259B999CFACC0D" and CF.P3_SRC_SHA256 == M3.SRC_SHA256, "입력 해시"
        assert M3.SEEDS == [7, 42, 123, 2024, 31337] and M3.DST == "e4csfxgrc5_mirror" and M3.SRC == "e4csfxgr5_mirror" and CF.P3_MADE == M3.DST and CF.P3_SRC == M3.SRC, "시드·이름"
        return passed("DG 원본·제출 조건·차이 크기 점검이 P3로 연결됨, 입력 해시와 시드 5개·이름 고정")
    record("P3 제출: 경로 연결", "통과", sub_links)

    def sub_group():
        ts3 = pd.DatetimeIndex(["2025-06-01 05:00", "2025-06-01 12:00"], tz="Asia/Seoul").as_unit("us")
        base = pd.DataFrame({"site_id": ["PV1", "PV2", "PV3"] * 2, "ts": ts3.repeat(3)})
        comp = pd.Series({"PV1": "G2", "PV2": "G1", "PV3": "G2"})
        seeds = np.vstack([np.arange(1.0, 7.0) + d for d in (-2.0, -1.0, 0.0, 1.0, 50.0)])
        kwh = np.median(seeds, axis=0)
        assert np.array_equal(kwh, np.arange(1.0, 7.0)), f"중앙값 {kwh}"
        got = M3.group_forecast(base, kwh, comp)
        assert got.group.tolist() == ["G1", "G1", "G2", "G2"] and got.forecast_kwh.tolist() == [2.0, 5.0, 4.0, 10.0], f"{got.to_dict()}"
        assert got.ts.tolist() == ["2025-06-01 05:00:00+09:00", "2025-06-01 12:00:00+09:00"] * 2, f"{got.ts.tolist()}"
        return passed("시드 5개의 발전소별 중앙값 → 묶음 합, 정렬과 시각 문자열이 train_final과 같음")
    record("P3 제출: 묶음 합과 시각 형식", "통과", sub_group)

    def sub_blend():
        fc = pd.DataFrame({"group": ["G1", "G1"], "ts": ["a", "b"], "forecast_kwh": [0.0, 10.0]})
        cb = pd.DataFrame({"group": ["G1", "G1"], "ts": ["b", "a"], "forecast_kwh": [20.0, 0.0]})
        out = M3.blend_forecast(fc, cb)
        assert out.forecast_kwh.tolist() == [0.0, 15.0] and out.ts.tolist() == ["a", "b"], f"{out.to_dict()}"
        for name, bad in (("행 빠짐", cb.iloc[:1]), ("키 겹침", pd.concat([cb, cb])), ("키 다름", cb.assign(ts=["x", "a"]))):
            try:
                M3.blend_forecast(fc, bad)
            except (AssertionError, ValueError, pd.errors.MergeError):
                continue
            return "다름", f"{name}: 통과함"
        return passed("키로 맞춰 0.5·S + 0.5·C, 행 순서 유지, 행 빠짐·키 겹침·키 다름은 멈춤")
    record("P3 제출: 결합", "통과", sub_blend)

    def sub_gate():
        def mk(dw, final, memo=True, drop=None):
            rows = []
            for s in ("S1", "S2"):
                for f in ("fold2", "fold3"):
                    rows += [{"experiment": f"cv3g2:G2:{s}:{f}", "val_W": 1e8, "change": "x"}, {"experiment": f"cv3p3:P3:{s}:{f}", "val_W": 1e8 + dw * 1e6, "change": "x"}]
            if memo:
                rows.append({"experiment": C.MEMO, "val_W": "NA", "change": f"판정 v2 fold2·3 → {final}, 최종 {final}. A 값"})
            d = pd.DataFrame(rows)
            return d if drop is None else d[d.experiment != drop]
        cand = "리더보드 후보"
        assert C.gate_from_log(mk(-1.985, cand))[0] and C.gate_from_log(mk(-1.2, cand))[0], "기준을 넘는데 막힘"
        for name, d in (("A 부족", mk(-1.19, cand)), ("판정 차이 없음", mk(-3.0, "차이 없음(유지)")), ("판정 기각", mk(-3.0, "기각")), ("기록 없음", mk(-3.0, cand, memo=False)), ("행 없음", mk(-3.0, cand, drop="cv3p3:P3:S1:fold3"))):
            assert not C.gate_from_log(d)[0], f"{name}인데 통과"
        return passed("리더보드 후보 + A ≤ −1.2M만 통과, 기록이 없거나 A가 모자라면 불통과")
    record("P3 제출: 생성 기준", "통과", sub_gate)

    def sub_doc():
        assert CF.p3_doc_missing("AAA\n" + CF.P1_APPENDIX + "\nBBB", {"a": "AAA", "b": "BBB", "c": None}) == ["b", "c"], "본문·부록 구분"
        real = CF.p3_doc_needs(lambda p: "H" * 64)
        wheels = [k for k in real if k.startswith("휠 ")]
        vers = [k for k in real if k.startswith("버전 ")]
        assert len(wheels) == 11 and len(vers) == 11, f"{len(wheels)}, {len(vers)}"
        assert real["버전 catboost"] == "catboost==1.2.10" and real["휠 catboost"] == "5ede858e634d6d0f521bf6dd6fad9374f23d37049ee48e0779ccd2a372632cb1", "catboost 값"
        assert real["CatBoost 설정 문구"] == C.rule_text() and real["입력 G2 해시"] == M3.SRC_SHA256 and real["e4csfxgrc5_mirror 해시"] == "H" * 64, "설정·해시"
        assert CF.p3_doc_missing("\n".join(real.values()), real) == [], "다 있는데 없다고 함"
        return passed("REPRODUCE 본문에서만 찾고, 패키지 11개 버전·휠 해시, 설정 문구, 입력·DG 전 파일 해시를 요구")
    record("P3 제출: REPRODUCE 요구 항목", "통과", sub_doc)

    def sub_files():
        assert M3.precheck_files("__없는_이름__", False) is None, "없는 이름인데 막힘"
        assert M3.precheck_files("e4ens5_mirror", False) is not None, "있는 폴더를 덮어쓰려 함"
        with open(os.path.join(P.ROOT, "src", "make_p3_submission.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
        assert not [x for x in args if any(k in x for k in ("weight", "ratio", "blend", "depth", "iter", "lr", "seed", "thresh"))], f"비율·설정 인자 {args}"
        bad = []
        for n in ast.walk(tree):
            mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            bad += [m for m in mods if m.split(".")[0] in ("http", "urllib", "socket", "requests", "ssl", "ftplib", "aiohttp", "catboost")]
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and "smp.csv" in n.value:
                bad.append(n.value)
        return ("다름", str(bad)) if bad else passed("덮어쓰지 않음, 비율·설정 인자 없음, 네트워크·평가 구간 SMP 없음, catboost는 cv3_p3 안에서만 불러옴")
    record("P3 제출: 덮어쓰기·인자·경로", "통과", sub_files)

    # ---- run_all --with-p3 재현 경로 (학습 없음)
    import inspect, subprocess
    import unittest.mock as um
    import run_all as RA
    import diag_p3_threads as DT

    def repro_links():
        assert RA.EXPECTED[("P3", "forecast")][0] == "1C29DD94E19D5A382E26B4241854152EFA9F92B72A7E91586875D27CA0BEB554", "P3 해시"
        assert RA.EXPECTED[("P3DG", "forecast")][0] == "7D26B6B13153EAC7E97E7E7CF77E775E7B3764995AB3C45D94EB5F688770FB5F", "P3+DG 해시"
        assert RA.EXPECTED[("FXGR", "forecast")][0] == M3.SRC_SHA256, "입력 해시가 G2 기대 해시와 다름"
        assert RA.P3_NEEDS == (M3.SRC,), "입력 폴더"

        def dry(*opt):
            r = subprocess.run([sys.executable, os.path.join(P.ROOT, "src", "run_all.py"), *opt, "--dry-run"], cwd=P.ROOT, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            assert r.returncode == 0, f"{opt}: 종료 코드 {r.returncode} {r.stdout[-200:]}"
            return r.stdout
        out = dry("--with-cs", "--with-g2", "--with-p3")
        g2 = out.index("src/make_dg_submission.py --src e4csfxgr5_mirror --name e4csfxgr5_mirror_dg")
        p3 = out.index("src/make_p3_submission.py --name e4csfxgrc5_mirror --repro")
        dg = out.index("src/make_dg_submission.py --src e4csfxgrc5_mirror --name e4csfxgrc5_mirror_dg")
        assert g2 < p3 < dg, "단계 순서"
        assert out.count("src/fetch_gfs.py --verify") == 1, "GFS 받기·점검이 한 번이 아님"
        assert "11) G2 + CatBoost" in out and "13) 공식 검증기 official_validator (e4csfxgrc5_mirror_dg)" in out, "단계 번호"
        assert "make_p3" not in dry("--with-cs", "--with-g2"), "--with-p3 없이 P3 단계가 들어감"
        return passed("기대 해시 4개, --with-cs --with-g2 --with-p3가 G2 뒤 11~13단계로 P3를 만들고 GFS는 한 번만, 없으면 P3 단계 없음")
    record("P3 재현: run_all --with-p3", "통과", repro_links)

    def repro_no_store():
        body = ast.parse(inspect.getsource(C.check_core)).body[0].body[1:]    # 설명문을 뺀 코드만 본다
        used = {x for b in body for n in ast.walk(b) for x in ((n.id,) if isinstance(n, ast.Name) else (n.attr,) if isinstance(n, ast.Attribute) else ())}
        bad = used & {"plan_regions", "subprocess", "open", "read_csv", "read_parquet", "pred_path", "meta_path", "gate_from_log"}
        assert not bad, f"check_core가 git·규칙 문서·저장본에 기댐: {bad}"
        feats = P.feats_for(C.g2_cfg_plan())
        assert len(feats) == C.N_G2 and C.feats_sha(feats) == C.FEATS_SHA, "입력 열 해시가 고정값과 다름"
        with um.patch("builtins.open", side_effect=AssertionError("저장본을 읽음")):
            assert M3.check_feats(feats, True) is None, "재현 경로에서 같은 열을 막음"
            assert M3.check_feats(feats[:-1], True) and M3.check_feats(feats[::-1], True), "열 수·순서가 달라도 통과"
        src = inspect.getsource(M3.main)
        for guard in ("if a.repro:\n        C.check_core()", "if not a.repro:\n        print(\"  자체 테스트", "if not a.repro:                                  # E4 재현"):
            assert guard in src.replace("\r\n", "\n"), f"재현 경로 분기 없음: {guard[:30]}"
        return passed("재현 경로는 git·규칙 문서·실험 저장본을 읽지 않고, 입력 열은 고정 해시로 비교하며, 어긋나면 멈춤")
    record("P3 재현: 새 폴더에 없는 파일에 기대지 않음", "통과", repro_no_store)

    def thread_check():
        a = np.array([1.0, 2.0, 3.0])
        r = DT.compare(a, a.copy())
        assert r["same"] and r["n_diff"] == 0 and r["max_abs"] == 0.0 and r["rows"] == 3, f"{r}"
        r = DT.compare(a, a + np.array([0.0, 0.0, 0.5]))
        assert not r["same"] and r["n_diff"] == 1 and r["max_abs"] == 0.5, f"{r}"
        try:
            DT.compare(a, a[:2])
        except ValueError:
            pass
        else:
            return "다름", "길이가 달라도 통과함"
        assert (DT.THREADS, DT.SET, DT.FOLD, DT.SEED) == (4, "S1", "fold2", 2024) and C.CB_PARAMS["thread_count"] == 8, "점검 대상"
        with open(os.path.join(P.ROOT, "src", "diag_p3_threads.py"), encoding="utf-8") as fh:
            text = fh.read()
        tree = ast.parse(text)
        writes = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Subscript) and getattr(t.value, "attr", "") in ("CB_PARAMS", "CB_RESOLVED")]
        assert "save_submission" not in text and "to_csv" not in text and not writes, "제출 파일이나 설정을 건드림"
        with open(os.path.join(P.ROOT, "docs", "RUNBOOK.md"), encoding="utf-8") as fh:
            assert "[P3-THREAD]" in fh.read(), "처리 방식이 RUNBOOK에 없음"
        return passed("thread_count 4 vs 8 비교 계산, 점검 대상 고정, 제출 파일·설정을 건드리지 않음, 처리 방식이 RUNBOOK에 있음")
    record("P3 재현: 스레드 수 점검", "통과", thread_check)

    if importlib.util.find_spec("catboost") is None:
        record("P3: 실제 CatBoost 학습 (합성)", "통과", lambda: passed("catboost 없음, 건너뜀 (제출 경로 환경). 실험 사전 확인은 버전 검사에서 멈춘다"))
        return

    def real_cb():
        short = lambda X, y, w, seed: C.cb_fit(X, y, w, seed, iterations=30)
        va, m, feats, timer, n = C.run_seed(cfg, 2024, F, gen, start, end, smp, fit_fn=short)
        assert list(va.columns) == ["site_id", "ts", "energy", "kwh_2024"], f"저장 열 {list(va.columns)}"
        assert n == int(tr_mask.sum()) and len(va) == int(sel.sum()), f"행 {n}, {len(va)}"
        assert not va.kwh_2024.isna().any() and (va.kwh_2024 >= 0).all(), "예측 NaN·음수"
        v2, *_ = C.run_seed(cfg, 2024, F, gen, start, end, smp, fit_fn=short)
        assert np.array_equal(va.kwh_2024.to_numpy(), v2.kwh_2024.to_numpy()), "같은 시드 2회의 값이 다름"
        v3, *_ = C.run_seed(cfg, 31337, F, gen, start, end, smp, fit_fn=short)
        assert not np.array_equal(va.kwh_2024.to_numpy(), v3.kwh_31337.to_numpy()), "시드가 값을 바꾸지 않음"
        quiet = lambda X, y, w, seed: C.load_catboost().CatBoostRegressor(**{**C.CB_PARAMS, "iterations": 30, "random_seed": seed, "verbose": False}).fit(X, np.asarray(y, dtype="float64"), sample_weight=w)
        v4, *_ = C.run_seed(cfg, 2024, F, gen, start, end, smp, fit_fn=quiet)
        assert np.array_equal(va.kwh_2024.to_numpy(), v4.kwh_2024.to_numpy()), "verbose가 값을 바꿈"
        _, m4, _, _, _ = C.run_seed(cfg, 2024, F, gen, start, end, smp, fit_fn=lambda X, y, w, seed: C.cb_fit(X, y, w, seed, iterations=30, thread_count=4))
        assert C.model_params(m4)["thread_count"] == 4 and C.model_params(m)["thread_count"] == 8, "thread_count 지정이 안 됨"
        t = C.gain_table(m, feats)
        assert len(t) == len(feats) and abs(t.share.sum() - 100.0) < 1e-6 and t["rank"].min() == 1, "중요도 표"
        return passed(f"입력 {len(feats)}열로 학습·저장 형식, 같은 시드 2회 값 같음, 시드가 값을 바꿈, 진행 출력은 값에 영향 없음, 중요도 표")
    record("P3: 실제 CatBoost 학습 (합성)", "통과", real_cb)

    def resolved():
        try:
            msg = C.check_settings()
        except SystemExit as e:
            return "실패", str(e.code)
        assert C.resolved_problems({**C.CB_RESOLVED}) == [], "자기 자신과 비교"
        bad = C.resolved_problems({**C.CB_RESOLVED, "nan_mode": "Max"})
        assert bad and "nan_mode" in bad[0], f"{bad}"
        return passed(f"기본값으로 두는 항목까지 규칙과 같음: {msg}")
    record("P3: CatBoost 기본값 확인", "통과", resolved)

    def nan_min():
        cb = C.load_catboost()
        x = np.r_[np.full(1000, np.nan), np.arange(1000.0), np.arange(1000.0) + 1000.0]
        y = np.r_[np.full(1000, 10.0), np.zeros(1000), np.full(1000, 10.0)]
        X = pd.DataFrame({"x": x}).astype("float32")
        m = cb.CatBoostRegressor(loss_function="MAE", leaf_estimation_method="Exact", depth=2, iterations=300, learning_rate=0.3, allow_writing_files=False, verbose=False,
                                 random_seed=1, thread_count=2, bootstrap_type="No", random_strength=0).fit(X, y)
        q = m.predict(pd.DataFrame({"x": [np.nan, 500.0, 1500.0]}).astype("float32"))
        assert m.get_all_params()["nan_mode"] == "Min" and abs(q[0] - 10.0) < 1.0 and abs(q[1]) < 1.0 and abs(q[2] - 10.0) < 1.0, f"{q}"
        return passed("nan_mode Min: NaN은 가장 작은 값 쪽이고, 최솟값과 NaN을 따로 가르는 경계를 만들 수 있음 (설계 2장)")
    record("P3: 결측 처리 동작", "통과", nan_min)


# ---------------------------------------------------------------- [P4] XGBoost (합성 값, 대회 데이터 학습 없음)
def p4_tests(train_src: dict) -> None:
    import ast, importlib.util, json
    import cv3_p3 as C3
    import cv3_p4 as X4
    from cv3_seedsets import SETS
    smp = P.load_smp_train()
    cfg = {**E4, "target": "cs"}
    F, gen, start, end = p3_frames(train_src, cfg)
    ts = F[17].ts
    tr_mask = (ts < start).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    for r in P.ROUNDS:                               # 야간 행 (태양고도 ≤ 0)은 예측이 0이어야 한다
        PR[r].loc[PR[r].index[:50], "elev"] = -5.0
    real_fit = P.fit

    class Stub:
        def predict(self, X):
            return np.full(len(X), 0.5)

    def same_as_pipeline():
        lgb_fit = lambda X, y, w, seed: real_fit(X, y, w, objective="l1", params={"seed": seed}, n_rounds=10)
        want = P.train_predict({**cfg, "params": {"seed": 7}, "n_rounds": 10}, F, PR, tr_mask, smp)
        got, *_ = X4.train_predict_xgb({**cfg, "n_rounds": 10}, F, PR, tr_mask, smp, 7, fit_fn=lgb_fit)
        assert np.array_equal(want, got), f"최대 차이 {np.abs(want - got).max()}"
        return passed(f"LightGBM을 주입하면 pipeline.train_predict와 값이 정확히 같음, 행 {len(got):,}개")
    record("P4: 학습 경로가 pipeline.train_predict와 같음", "통과", same_as_pipeline)

    def target_weight():
        seen = {}

        def stub_fit(X, y, w, seed):
            seen.update(X=X, y=np.asarray(y), w=np.asarray(w), seed=seed)
            return Stub()
        p, m, feats, timer = X4.train_predict_xgb(cfg, F, PR, tr_mask, smp, 11, fit_fn=stub_fit)
        x = F[17][tr_mask]
        d = np.maximum(x.ghi_cs.to_numpy(dtype="float64") / 1000.0, P.CS_FLOOR)
        assert seen["seed"] == 11 and len(seen["y"]) == int(tr_mask.sum()), "시드·학습 행 수"
        assert np.array_equal(seen["y"], np.clip(x.y.to_numpy() / d, 0.0, P.CS_RATIO_MAX)), "목표 r = clip(y ÷ d, 0, 3)"
        assert np.array_equal(seen["w"], P.weights(x, "smpkcap", smp) * d), "가중치 SMP × k × 설비용량 × d"
        assert list(seen["X"].columns) == feats and (seen["X"].dtypes == "float32").all(), "입력 열·dtype"
        dp = np.maximum(PR[17].ghi_cs.to_numpy(dtype="float64") / 1000.0, P.CS_FLOOR)
        want = np.where(PR[17].elev.to_numpy() > 0, np.clip(0.5 * dp, 0.0, 1.2), 0.0) * PR[17].cap.to_numpy()
        assert np.allclose(p, want, atol=1e-9), "예측 clip(p × d, 0, 1.2) × 설비용량, 야간 0"
        assert timer["fit"] >= 0 and timer["predict"] >= 0 and isinstance(timer["nan_only_pred"], list), "시간·결측 기록"
        return passed("목표·가중치·입력 float32·클립·야간 0이 cs 경로와 같음")
    record("P4: 목표·가중치·클립·야간 0", "통과", target_weight)

    def nan_only():
        feats = P.feats_for(cfg)
        c = next(f for f in feats if f in PR[17].columns and f in PR[10].columns and f.startswith("wa_"))
        PRn = {r: PR[r].copy() for r in P.ROUNDS}
        for r in P.ROUNDS:
            PRn[r][c] = np.nan
        *_, timer = X4.train_predict_xgb(cfg, F, PRn, tr_mask, smp, 1, fit_fn=lambda X, y, w, seed: Stub())
        assert c in timer["nan_only_pred"], f"{c} 못 잡음: {timer['nan_only_pred']}"
        *_, t0 = X4.train_predict_xgb(cfg, F, PR, tr_mask, smp, 1, fit_fn=lambda X, y, w, seed: Stub())
        assert c not in t0["nan_only_pred"], "NaN이 없는데 잡힘"
        return passed(f"학습 행 NaN 0개·예측 행 NaN 있는 열을 셈 (시험 열 {c})")
    record("P4: 학습 NaN 없고 예측 NaN 있는 열 기록", "통과", nan_only)

    def formula():
        rng = np.random.default_rng(5)
        for _ in range(5):                           # 식 = 2/3·P3 오차 + 1/3·X 오차 벡터의 크기 (평균 0인 벡터면 정확히 같음)
            e1 = rng.normal(size=1000)
            e1 -= e1.mean()
            e2 = rng.uniform(0.3, 1.0) * e1 + rng.normal(size=1000) * rng.uniform(0.1, 1.0)
            e2 -= e2.mean()
            x, rho = np.linalg.norm(e2) / np.linalg.norm(e1), float(np.corrcoef(e1, e2)[0, 1])
            want = 1.0 - np.linalg.norm(2 / 3 * e1 + 1 / 3 * e2) / np.linalg.norm(e1)
            assert abs(X4.expected_reduction(x, rho) - want) < 1e-9, f"x {x}, ρ {rho}"
        assert abs(X4.expected_reduction(1.0, 1.0)) < 1e-12, "x = 1, ρ = 1이면 이득 0"
        for x, r in {0.98: 0.988, 1.00: 0.959, 1.02: 0.930, 1.05: 0.889, 1.10: 0.824, 1.20: 0.707}.items():
            lim = X4.rho_limit(x)
            assert abs(lim - r) < 0.0006, f"표 x {x}: {lim}"
            assert X4.screen_pass(X4.expected_dw(x, lim - 0.001)) and not X4.screen_pass(X4.expected_dw(x, lim + 0.001)), f"경계 x {x}"
        assert X4.rho_limit(0.95) > 1.0, "x 0.95는 어떤 ρ든 통과"
        assert not X4.screen_pass(-1.2) and X4.screen_pass(-1.2000001) and not X4.screen_pass(-1.19), "경계는 불통과"
        assert X4.P3_MEAN_M == 129.914 and X4.THRESH_M == -1.2 and abs(1.2 / X4.P3_MEAN_M - 0.009237) < 1e-6, "문턱"
        return passed("예상 감소율 식이 벡터 계산과 같음, 설계 3장 표, 경계 불통과")
    record("P4: 예상 감소율과 문턱", "통과", formula)

    def blend_order():
        S, Co, Xo = np.array([9.0, 0.0, 3.0]), np.array([3.0, 0.0, 0.0]), np.array([0.0, 0.0, 6.0])
        got = X4.blend3(S, Co, Xo)
        assert np.array_equal(got, [4.0, 0.0, 3.0]), f"{got}"
        rng = np.random.default_rng(1)
        a, b, c = (rng.uniform(0, 10, 40) for _ in range(3))
        assert np.allclose(X4.blend3(a, b, c), 2 / 3 * C3.blend(a, b) + 1 / 3 * c, atol=1e-12), "P4 = 2/3·P3 + 1/3·X"
        s_, t, tb = -0.01, np.array([3.0, 3.0, 5.0]), 1.0
        d1 = X4.dg_apply(got, s_, t, tb)
        d2 = X4.blend3(X4.dg_apply(S, s_, t, tb), X4.dg_apply(Co, s_, t, tb), X4.dg_apply(Xo, s_, t, tb))
        assert np.allclose(d1, d2, atol=1e-12), f"순서에 따라 값이 다름 {d1} {d2}"
        for bad in ((S, Co, np.array([1.0, np.nan, 1.0])), (S, Co, np.array([1.0, 1.0]))):
            try:
                X4.blend3(*bad)
            except ValueError:
                continue
            return "다름", "NaN이나 길이 차이가 통과함"
        g = pd.DataFrame({"group": ["G1", "G2"], "ts": [1, 2], "actual": [1.0, 2.0]})
        X4.same_rows(g, g.copy())
        try:
            X4.same_rows(g, g.assign(actual=[1.0, 2.5]))
        except SystemExit:
            return passed("(S + C + X) ÷ 3 = 2/3·P3 + 1/3·X, 결합 뒤 DG와 DG 뒤 결합의 값이 같음, NaN·길이·행 차이는 멈춤")
        return "다름", "실적이 달라도 통과함"
    record("P4: 1/3 결합과 DG 순서", "통과", blend_order)

    def fixed():
        assert X4.N_MODELS == 3, f"{X4.N_MODELS}"
        with open(os.path.join(P.ROOT, "src", "cv3_p4.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
        bad = [a for a in args if any(k in a for k in ("weight", "ratio", "blend", "depth", "iter", "lr", "seed", "thresh", "eta", "round", "thread", "model"))]
        assert not bad, f"가중치·설정을 바꾸는 인자 {bad}"
        return passed("가중치 1/3 고정, 가중치·설정·시드·문턱을 바꾸는 인자 없음")
    record("P4: 가중치·설정 인자 없음", "통과", fixed)

    def seeds():
        assert SETS["S1"] == [2024, 31337, 1234] and SETS["S2"] == [11, 99, 777], f"{SETS}"
        assert (X4.SCREEN_SET, X4.SCREEN_FOLD, X4.SCREEN_SEED) == ("S1", "fold3", 2024), "1단계 칸"
        assert (X4.TAG, X4.G2_TAG, X4.CB_TAG) == ("E4csF1G2xg", "E4csF1G2", "E4csF1G2cb"), "저장 이름"
        assert X4.P3_LOGS == [f"cv3p3:P3:{s}:{f}" for s in ("S1", "S2") for f in ("fold2", "fold3")], "기준 로그"
        return passed("S1·S2 시드, 1단계 칸 fold3·S1·시드 2024, 저장 이름·기준 로그가 설계와 같음")
    record("P4: 시드 세트와 1단계 칸", "통과", seeds)

    def no_xgboost():
        had, old = "xgboost" in sys.modules, sys.modules.get("xgboost")
        sys.modules["xgboost"] = None                # import xgboost가 ImportError를 내게 한다
        try:
            X4.load_xgboost()
        except SystemExit as e:
            assert "xgboost를 불러올 수 없음" in str(e.code), f"{e.code}"
            return passed("xgboost가 없으면 안내 문구와 함께 멈춤")
        finally:
            if had:
                sys.modules["xgboost"] = old
            else:
                del sys.modules["xgboost"]
        return "다름", "멈추지 않음"
    record("P4: xgboost 없으면 명확히 중단", "통과", no_xgboost)

    def reuse():
        now = X4.meta_now(["a", "b"])
        assert X4.reuse_problems({**now, "resolved": {}}, now) == [], "같은 설정인데 막힘"
        for k, bad in (("xgboost", "3.4.0"), ("params", {**X4.XGB_PARAMS, "max_depth": 6}), ("n_rounds", 500), ("n_feats", 3), ("feats_sha", C3.feats_sha(["a", "c"]))):
            assert X4.reuse_problems({**now, k: bad}, now), f"{k} 차이를 못 잡음"
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "s.json")
            try:
                X4.stage2_gate(p)
            except SystemExit:
                pass
            else:
                return "다름", "1단계 기록 없이 2단계가 시작됨"
            for j, ok in (({"passed": True, "repro": "같음"}, True), ({"passed": False, "repro": "같음"}, False), ({"passed": True, "repro": "값 다름"}, False)):
                with open(p, "w", encoding="utf-8") as fh:
                    json.dump(j, fh)
                try:
                    X4.stage2_gate(p)
                    got = True
                except SystemExit:
                    got = False
                assert got == ok, f"{j}: {got}"
        assert X4.sub_gate(X4.CAP_TIER, -1.2) and not X4.sub_gate(X4.CAP_TIER, -1.19) and not X4.sub_gate("차이 없음(유지)", -3.0), "[P4-SUB] 기준"
        return passed("설정·버전·피처가 다르면 재사용 안 함, 문턱 불통과·재현성 실패면 2단계 시작 안 함, [P4-SUB] 기준")
    record("P4: 재사용·2단계 시작 검사", "통과", reuse)

    def rule_words():
        with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            text = fh.read()
        assert X4.rule_text() in text, f"문구 없음: {X4.rule_text()}"
        assert X4.RULE_KEY_SCREEN in text and X4.RULE_KEY in text, "규칙 머리"
        assert X4.XGB_PARAMS == dict(objective="reg:absoluteerror", tree_method="hist", max_depth=8, eta=0.06, subsample=0.8, colsample_bytree=0.8, nthread=8), "설정값"
        assert X4.N_ROUNDS == 600 and X4.PINS == {"xgboost": "3.4.1"}, "반복 수·버전"
        with open(os.path.join(P.ROOT, "requirements.txt"), encoding="utf-8") as fh:
            req = dict(l.split("#")[0].strip().split("==") for l in fh if "==" in l.split("#")[0])
        ok = {**req, "xgboost": "3.4.1"}
        X4.check_versions(get=lambda k: ok[k])
        for fake in ({**ok, "xgboost": "3.4.0"}, {**ok, "numpy": "0.0"}):
            try:
                X4.check_versions(get=lambda k: fake[k])
            except SystemExit:
                continue
            return "다름", "버전이 달라도 통과함"
        with tempfile.TemporaryDirectory() as td:
            rp = os.path.join(td, "req.txt")
            with open(rp, "w", encoding="utf-8") as fh:
                fh.write("".join(f"{k}=={v}\n" for k, v in ok.items()))
            try:
                X4.check_versions(get=lambda k: ok[k], req_path=rp)
            except SystemExit:
                return passed("설정값이 CLAUDE.md [P4-SCREEN] 문구와 같고, 버전이 다르거나 requirements.txt가 바뀌면 멈춤")
        return "다름", "requirements.txt에 xgboost가 있어도 통과함"
    record("P4: XGBoost 설정이 규칙 문구와 같음", "통과", rule_words)

    def untouched():
        boom = RuntimeError("시험")

        def bad_fit(X, y, w, seed):
            raise boom
        try:
            X4.train_predict_xgb(cfg, F, PR, tr_mask, smp, 1, fit_fn=bad_fit)
        except RuntimeError:
            pass
        assert P.fit is real_fit, "fit이 복구되지 않음"
        for name in ("pipeline.py", "train_final.py", "cv3.py", "run_all.py", "gfs_features.py", "cv3_fx.py", "make_dg_submission.py",
                     "make_p3_submission.py", "cv3_p3.py", "diag_p3_threads.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            for n in ast.walk(tree):
                mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                bad = [m for m in mods if m.split(".")[0] in ("xgboost", "cv3_p4")]
                assert not bad, f"{name}가 {bad}를 불러옴"
        with open(os.path.join(P.ROOT, "requirements.txt"), encoding="utf-8") as fh:
            pins = dict(l.split("#")[0].strip().split("==") for l in fh if "==" in l.split("#")[0])
        assert len(pins) == 20 and "xgboost" not in pins, f"requirements.txt가 바뀜 {len(pins)}개"
        with open(os.path.join(P.ROOT, "src", "cv3_p4.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        top = [m for n in tree.body for m in ([x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else [])]
        assert "xgboost" not in top, "cv3_p4가 파일 맨 위에서 xgboost를 불러옴"
        return passed("학습 뒤(오류 포함) fit 복구, 제출 경로·P3 모듈이 xgboost·cv3_p4를 불러오지 않음, requirements.txt 20개 그대로")
    record("P4: 기존 경로 불변", "통과", untouched)

    def network():
        bad = []
        with open(os.path.join(P.ROOT, "src", "cv3_p4.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        for n in ast.walk(tree):
            mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            bad += [m for m in mods if m.split(".")[0] in ("http", "urllib", "socket", "requests", "ssl", "ftplib", "aiohttp")]
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and "smp.csv" in n.value:
                bad.append(n.value)
        return ("다름", str(bad)) if bad else passed("네트워크 import 없음, 평가 구간 smp.csv 경로 없음")
    record("P4: 네트워크·평가 구간 SMP 읽기 없음", "통과", network)

    def mid_size():
        t = pd.Series(pd.DatetimeIndex(["2024-07-01 10:00", "2024-07-01 11:00", "2024-07-01 13:00", "2024-07-01 15:00", "2024-07-01 16:00"], tz="Asia/Seoul"))
        g = np.array([1e6, 10.0, 20.0, 30.0, -1e6])
        got = X4.size_mid(g + 2.0, g, t)
        assert abs(got - 2.0 / 20.0) < 1e-12, f"{got}"
        return passed("ts 시 11~15만 쓰고, 예측 차이 크기가 정의와 같음")
    record("P4: 한낮 차이 크기", "통과", mid_size)

    if importlib.util.find_spec("xgboost") is None:
        record("P4: 실제 XGBoost 학습 (합성)", "통과", lambda: passed("xgboost 없음, 건너뜀 (제출 경로 환경). 실험 사전 확인은 버전 검사에서 멈춘다"))
        return

    def real_xgb():
        short = lambda X, y, w, seed: X4.xgb_fit(X, y, w, seed, n_rounds=20, progress=False)
        va, m, feats, timer, n = X4.run_seed(cfg, 2024, F, gen, start, end, smp, fit_fn=short)
        assert list(va.columns) == ["site_id", "ts", "energy", "kwh_2024"], f"저장 열 {list(va.columns)}"
        assert n == int(tr_mask.sum()) and len(va) == int(sel.sum()), f"행 {n}, {len(va)}"
        assert not va.kwh_2024.isna().any() and (va.kwh_2024 >= 0).all(), "예측 NaN·음수"
        v2, *_ = X4.run_seed(cfg, 2024, F, gen, start, end, smp, fit_fn=short)
        assert np.array_equal(va.kwh_2024.to_numpy(), v2.kwh_2024.to_numpy()), "같은 시드 2회의 값이 다름"
        v3, *_ = X4.run_seed(cfg, 31337, F, gen, start, end, smp, fit_fn=short)
        assert not np.array_equal(va.kwh_2024.to_numpy(), v3.kwh_31337.to_numpy()), "시드가 값을 바꾸지 않음"
        loud = lambda X, y, w, seed: X4.xgb_fit(X, y, w, seed, n_rounds=20, progress=True)
        v4, *_ = X4.run_seed(cfg, 2024, F, gen, start, end, smp, fit_fn=loud)
        assert np.array_equal(va.kwh_2024.to_numpy(), v4.kwh_2024.to_numpy()), "진행 출력 콜백이 값을 바꿈"
        bad = X4.resolved_problems(X4.model_params(m), {**X4.XGB_RESOLVED, "n_rounds": 20, "seed": 2024})
        assert not bad, f"설정 {bad}"
        t = X4.gain_table(m, feats)
        assert len(t) == len(feats) and abs(t.share.sum() - 100.0) < 1e-6 and t["rank"].min() == 1, "중요도 표"
        return passed(f"입력 {len(feats)}열로 학습·저장 형식, 같은 시드 2회 값 같음, 시드가 값을 바꿈, 진행 출력은 값에 영향 없음, 설정 기본값, 중요도 표")
    record("P4: 실제 XGBoost 학습 (합성)", "통과", real_xgb)

    def resolved():
        try:
            msg = X4.check_settings()
        except SystemExit as e:
            return "실패", str(e.code)
        assert X4.resolved_problems({k: str(v) for k, v in X4.XGB_RESOLVED.items()}) == [], "자기 자신과 비교"
        bad = X4.resolved_problems({**{k: str(v) for k, v in X4.XGB_RESOLVED.items()}, "grow_policy": "lossguide", "min_child_weight": "2"})
        assert len(bad) == 2, f"{bad}"
        return passed(f"기본값으로 두는 항목까지 규칙과 같음: {msg}")
    record("P4: XGBoost 기본값 확인", "통과", resolved)

    def nan_dir():
        import lightgbm as lgb
        rng = np.random.default_rng(0)
        n = 4000
        Xa = rng.normal(size=(n, 3)).astype("float32")
        y = 2.0 * (Xa[:, 0] > 0) + 0.3 * Xa[:, 1] + rng.normal(scale=0.1, size=n)
        w = rng.uniform(1e3, 3e4, size=n)
        cols = ["a", "b", "c"]
        probe = pd.DataFrame(np.array([[np.nan, 0, 0], [0, 0, 0], [-1, 0, 0], [1, 0, 0]], dtype="float32"), columns=cols)
        Xm = Xa.copy()
        miss = rng.random(n) < 0.3
        Xm[miss, 0] = np.nan
        ym = np.where(miss, 2.0 + 0.3 * Xa[:, 1], y)
        pa = X4.xgb_fit(pd.DataFrame(Xm, columns=cols), ym, w, 1, n_rounds=50, progress=False).predict(probe)
        assert pa[0] > 1.5 and pa[2] < 0.5, f"학습에 NaN 있음: NaN을 큰 쪽으로 보내지 않음 {pa}"
        pb = X4.xgb_fit(pd.DataFrame(Xa, columns=cols), y, w, 1, n_rounds=50, progress=False).predict(probe)
        lb = lgb.train(dict(objective="l1", verbose=-1, seed=1, num_leaves=31, min_data_in_leaf=20, learning_rate=0.06), lgb.Dataset(Xa, y, weight=w), 50).predict(probe.to_numpy())
        assert abs(lb[0] - lb[1]) < 1e-12, f"LightGBM: 학습에 없던 NaN이 0과 같지 않음 {lb}"
        assert abs(pb[0] - pb[1]) > 0.5 and abs(pb[0] - pb[3]) < 0.2, f"XGBoost: 학습에 없던 NaN이 기본 방향(합성 데이터에서 오른쪽)이 아님 {pb}"
        return passed(f"학습에 NaN 있음: 방향 학습(NaN {pa[0]:.3f}). 학습에 NaN 없음: XGBoost는 기본 방향(NaN {pb[0]:.3f} ≈ x=+1 {pb[3]:.3f}), LightGBM은 0으로 바꿈(NaN {lb[0]:.3f} = x=0 {lb[1]:.3f}) (설계 2장)")
    record("P4: 결측 처리 동작", "통과", nan_dir)


def p5_tests(train_src: dict) -> None:
    import ast, importlib.util, json
    import cv3_p3 as C3
    import cv3_p5 as Q5
    from cv3 import FOLDS
    from cv3_seedsets import SETS
    from scoring import k_of, PENALTY_RATE
    smp = P.load_smp_train()
    cfg = {**E4, "target": "cs"}

    def configs():
        assert list(Q5.CONFIGS) == ["p3", "d6l3", "d6l10", "d8l3", "d8l10", "d10l3", "d10l10"], f"{list(Q5.CONFIGS)}"
        assert C3.CB_PARAMS == dict(loss_function="MAE", leaf_estimation_method="Exact", depth=8, iterations=1200, learning_rate=0.06, bootstrap_type="Bernoulli",
                                    subsample=0.8, rsm=0.8, thread_count=8, allow_writing_files=False), "P3 설정이 바뀜"
        assert Q5.CONFIGS["p3"] == C3.CB_PARAMS and "l2_leaf_reg" not in Q5.CONFIGS["p3"], "기준 = 현재 P3 설정"
        for n in Q5.CANDS:
            c = Q5.CONFIGS[n]
            diff = {k for k in set(c) | set(C3.CB_PARAMS) if c.get(k) != C3.CB_PARAMS.get(k)}
            assert diff <= {"depth", "l2_leaf_reg", "iterations", "learning_rate"}, f"{n}: P3와 다른 항목 {diff}"
            assert c["iterations"] == 2000 and c["learning_rate"] == 0.04 and n == f"d{c['depth']}l{c['l2_leaf_reg']}", n
        assert {(Q5.CONFIGS[n]["depth"], Q5.CONFIGS[n]["l2_leaf_reg"]) for n in Q5.CANDS} == {(d, l) for d in (6, 8, 10) for l in (3, 10)}, "격자"
        assert Q5.ORDER[0] == "p3" and len(Q5.ORDER) == 7 and len(Q5.CANDS) == 6, "학습 순서"
        assert Q5.resolved_want("p3") == C3.CB_RESOLVED and Q5.resolved_want("d10l10")["l2_leaf_reg"] == 10 and Q5.resolved_want("d6l3")["depth"] == 6, "기본값 포함 설정"
        assert Q5.tag_of("d8l10") == "E4csF1G2cb5d8l10" and Q5.G2_TAG == "E4csF1G2" and Q5.P3_CB_TAG == "E4csF1G2cb", "저장 이름"
        return passed("후보 6개 = depth {6, 8, 10} × l2_leaf_reg {3, 10}, 2000회·0.04, 나머지 P3와 같음, 기준 p3 = cv3_p3 설정 그대로, 저장 이름")
    record("P5: 설정 표", "통과", configs)

    def rule_words():
        with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            text = fh.read()
        assert Q5.rule_text() in text, f"문구 없음: {Q5.rule_text()}"
        assert Q5.RULE_KEY_SELECT in text and Q5.RULE_KEY in text, "규칙 머리"
        with open(os.path.join(P.ROOT, "requirements.txt"), encoding="utf-8") as fh:
            req = dict(l.split("#")[0].strip().split("==") for l in fh if "==" in l.split("#")[0])
        Q5.check_versions(get=lambda k: req[k])
        for fake in ({**req, "catboost": "1.2.9"}, {**req, "numpy": "0.0"}):
            try:
                Q5.check_versions(get=lambda k: fake[k])
            except SystemExit:
                continue
            return "다름", "버전이 달라도 통과함"
        return passed("설정이 CLAUDE.md [P5-SELECT] 문구와 같고, 버전이 다르면 멈춤")
    record("P5: 설정이 규칙 문구와 같음", "통과", rule_words)

    def fold1_def():
        name, start, end = FOLDS[0]
        assert (name, start, end) == ("fold1", pd.Timestamp("2022-06-01 01:00", tz="Asia/Seoul"), pd.Timestamp("2023-06-01 00:00", tz="Asia/Seoul")), f"{FOLDS[0]}"
        assert Q5.fold_of("fold1") == FOLDS[0] and (Q5.SEL_SET, Q5.SEL_FOLD) == ("S1", "fold1"), "고르는 칸"
        assert SETS["S1"] == [2024, 31337, 1234] and SETS["S2"] == [11, 99, 777], f"{SETS}"
        return passed("고르는 fold = src/cv3.py fold1 (검증 2022-06-01 01:00~2023-06-01 00:00), 시드 S1 2024·31337·1234")
    record("P5: 고르는 fold와 시드", "통과", fold1_def)

    def select_rule():
        w = {n: 100e6 for n in Q5.CONFIGS}
        assert Q5.choose({**w, "p3": 1.0, "d8l10": 48e6, "d10l3": 48e6 + 0.5}) == "d8l10", "1원 이내 동률이면 depth 작은 쪽, 기준 p3는 고르지 않음"
        assert Q5.choose({**w, "d10l10": 47e6, "d6l10": 47e6 + 0.9, "d6l3": 47e6 + 0.9}) == "d6l3", "동률이면 depth, 그다음 l2 작은 쪽"
        assert Q5.choose({**w, "d10l10": 47e6, "d6l10": 47e6 + 1.5}) == "d10l10", "1원 넘게 차이 나면 낮은 쪽"
        assert Q5.gate(49e6, 50e6) and not Q5.gate(49e6 + 1.0, 50e6) and Q5.gate(30e6, 50e6) and not Q5.gate(50e6, 50e6), "문턱 1.0M (경계는 통과)"
        try:
            Q5.choose({"d8l3": 1.0})
        except ValueError:
            return passed("가장 낮은 후보, 1원 이내 동률은 depth·l2 작은 쪽, P3 설정 대비 1.0M 이상 낮아야 통과(경계 통과)")
        return "다름", "설정 구성이 달라도 통과함"
    record("P5: 선택·동률·문턱", "통과", select_rule)

    def fold1_blend():
        ts = pd.Series(smp.index[5000:5003])
        g = pd.DataFrame({"group": ["G1"] * 3 + ["G2"] * 3, "ts": pd.concat([ts, ts], ignore_index=True), "actual": [10.0, 20.0, 0.0, 5.0, 8.0, 1.0]})
        S, C = np.array([12.0, 18.0, 0.0, 4.0, 10.0, 2.0]), np.array([9.0, 23.0, 1.0, 5.0, 6.0, 0.0])
        smp_df = smp.rename("smp").reset_index()
        r = Q5.blend_w(g.assign(forecast=S), g.assign(forecast=C), smp_df)
        wt = PENALTY_RATE * g.ts.map(smp).to_numpy() * k_of(g.ts)
        a = g.actual.to_numpy()
        for key, fc in (("W_blend", 0.5 * S + 0.5 * C), ("W_cb", C), ("W_g2", S)):
            assert abs(r[key] - float((wt * np.abs(fc - a)).sum())) < 1e-6, f"{key}: {r[key]}"
        try:
            Q5.blend_w(g.assign(forecast=S), g.assign(forecast=C, actual=a + 1.0), smp_df)
        except SystemExit:
            return passed("W = 0.1 × SMP × k × |0.5 × S + 0.5 × C − 실적| 합 (DG 없음), 단독 W도 같은 식, 실적이 다르면 멈춤")
        return "다름", "실적이 달라도 통과함"
    record("P5: fold1 결합 W (DG 없음)", "통과", fold1_blend)

    def fixed():
        with open(os.path.join(P.ROOT, "src", "cv3_p5.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
        bad = [a for a in args if any(k in a for k in ("weight", "ratio", "blend", "depth", "iter", "lr", "l2", "seed", "thresh", "margin", "config", "fold", "thread", "-tag", "choose"))]
        assert not bad, f"설정·문턱을 바꾸는 인자 {bad}"
        assert C3.BLEND_WEIGHT == 0.5 and Q5.MARGIN_M == 1.0 and Q5.TIE_WON == 1.0 and Q5.SUB_A_MAX == -1.2 and Q5.P3_MEAN_M == 129.914, "고정값"
        return passed("비율 50:50·문턱 1.0M·동률 1원·[P5-SUB] −1.2M 고정, 설정·시드·문턱을 바꾸는 인자 없음")
    record("P5: 설정·문턱 인자 없음", "통과", fixed)

    def gates():
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "s.json")
            cases = [(None, False), ({"passed": False, "chosen": "d8l10", "params": Q5.CONFIGS["d8l10"]}, False),
                     ({"passed": True, "chosen": "p3", "params": Q5.CONFIGS["p3"]}, False),
                     ({"passed": True, "chosen": "d8l10", "params": Q5.CONFIGS["d8l3"]}, False),
                     ({"passed": True, "chosen": "d8l10", "params": Q5.CONFIGS["d8l10"]}, True)]
            for j, ok in cases:
                if j is not None:
                    with open(p, "w", encoding="utf-8") as fh:
                        json.dump(j, fh)
                try:
                    got = Q5.stage2_gate(p) == "d8l10"
                except SystemExit:
                    got = False
                assert got == ok, f"{j}: {got}"
        f = ["a", "b"]
        assert C3.reuse_problems({**Q5.meta_now("d8l10", f), "seed": 1}, Q5.meta_now("d8l10", f)) == [], "같은 설정인데 막힘"
        assert C3.reuse_problems(Q5.meta_now("d8l3", f), Q5.meta_now("d8l10", f)), "다른 설정을 재사용함"
        assert C3.reuse_problems(Q5.meta_now("d8l10", ["a", "c"]), Q5.meta_now("d8l10", f)), "다른 피처를 재사용함"
        assert Q5.sub_gate(Q5.CAP_TIER, -1.2) and not Q5.sub_gate(Q5.CAP_TIER, -1.19) and not Q5.sub_gate("차이 없음(유지)", -3.0), "[P5-SUB] 기준"
        return passed("1단계 기록 없음·미달·기준 설정·설정 불일치면 2단계 시작 안 함, 설정·피처가 다르면 재사용 안 함, [P5-SUB] 기준")
    record("P5: 2단계 시작·재사용 검사", "통과", gates)

    def untouched():
        for name in ("pipeline.py", "train_final.py", "cv3.py", "run_all.py", "gfs_features.py", "cv3_fx.py", "make_dg_submission.py",
                     "make_p3_submission.py", "cv3_p3.py", "cv3_p4.py", "diag_p3_threads.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            for n in ast.walk(tree):
                mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                assert "cv3_p5" not in [m.split(".")[0] for m in mods], f"{name}가 cv3_p5를 불러옴"
        with open(os.path.join(P.ROOT, "src", "cv3_p5.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        mods = [m for n in ast.walk(tree) for m in ([x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else [])]
        assert not [m for m in mods if m.split(".")[0] in ("catboost", "xgboost", "cv3_p4")], f"cv3_p5가 직접 불러옴: {mods}"
        with open(os.path.join(P.ROOT, "requirements.txt"), encoding="utf-8") as fh:
            pins = dict(l.split("#")[0].strip().split("==") for l in fh if "==" in l.split("#")[0])
        assert len(pins) == 20 and pins.get("catboost") == "1.2.10" and "xgboost" not in pins, f"requirements.txt가 바뀜 {len(pins)}개"
        return passed("제출 경로·P3·P4 모듈이 cv3_p5를 불러오지 않음, cv3_p5는 catboost를 cv3_p3로만 불러옴, requirements.txt 20개 그대로")
    record("P5: 기존 경로 불변", "통과", untouched)

    def network():
        bad = []
        with open(os.path.join(P.ROOT, "src", "cv3_p5.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        for n in ast.walk(tree):
            mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            bad += [m for m in mods if m.split(".")[0] in ("http", "urllib", "socket", "requests", "ssl", "ftplib", "aiohttp")]
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and "smp.csv" in n.value:
                bad.append(n.value)
        return ("다름", str(bad)) if bad else passed("네트워크 import 없음, 평가 구간 smp.csv 경로 없음")
    record("P5: 네트워크·평가 구간 SMP 읽기 없음", "통과", network)

    if importlib.util.find_spec("catboost") is None:
        record("P5: 실제 CatBoost 학습 (합성)", "통과", lambda: passed("catboost 없음, 건너뜀 (제출 경로 환경). 실험 사전 확인은 버전 검사에서 멈춘다"))
        return

    def real_cb():
        F, gen, start, end = p3_frames(train_src, cfg)
        va, m, feats, timer, n = C3.run_seed(cfg, 2024, F, gen, start, end, smp, fit_fn=Q5.make_fit("d10l10", iterations=5))
        assert list(va.columns) == ["site_id", "ts", "energy", "kwh_2024"], f"저장 열 {list(va.columns)}"
        assert not va.kwh_2024.isna().any() and (va.kwh_2024 >= 0).all(), "예측 NaN·음수"
        bad = C3.resolved_problems(C3.model_params(m), {**Q5.resolved_want("d10l10"), "iterations": 5, "random_seed": 2024})
        assert not bad, f"설정 {bad}"
        v2, *_ = C3.run_seed(cfg, 2024, F, gen, start, end, smp, fit_fn=Q5.make_fit("d10l10", iterations=5))
        assert np.array_equal(va.kwh_2024.to_numpy(), v2.kwh_2024.to_numpy()), "같은 시드 2회의 값이 다름"
        v3, *_ = C3.run_seed(cfg, 2024, F, gen, start, end, smp, fit_fn=Q5.make_fit("d6l10", iterations=5))
        assert not np.array_equal(va.kwh_2024.to_numpy(), v3.kwh_2024.to_numpy()), "depth가 값을 바꾸지 않음"
        msg = Q5.check_settings()
        return passed(f"설정 d10l10으로 학습·저장 형식, 같은 시드 2회 값 같음, depth가 값을 바꿈, 7개 설정 기본값 확인: {msg[:60]}…")
    record("P5: 실제 CatBoost 학습 (합성)", "통과", real_cb)


# ---------------------------------------------------------------- [P6] G2t 목표 정규화 (합성 값, 대회 데이터 학습 없음)
def p6_tests(train_src: dict) -> None:
    import ast, json
    import cv3_p3 as C3
    import cv3_p6 as Q6
    import gfs_features as GF
    smp = P.load_smp_train()

    def denom():
        d = pd.DataFrame({"ghi_cs": [0.0, 30.0, 200.0, 800.0, 800.0, 800.0, 30.0],
                          "gfs_kt": np.array([np.nan, 2.0, 0.5, 1.0, 0.0, 3.0, np.nan], dtype="float32")})
        got = P.cskt_denom(d)
        want = np.array([0.05, 0.06, 0.1, 0.8, 0.05, 2.4, 0.05])
        assert np.allclose(got, want, rtol=0, atol=1e-12), f"{got}"
        cs = P.cs_denom(d)
        assert np.array_equal(got[[0, 3, 6]], cs[[0, 3, 6]]), "kt NaN·1인 행이 cs 분모와 비트 단위로 다름"
        assert got[1] == 0.06 and np.maximum(30.0 / 1000.0, 0.05) * 2.0 == 0.1, "하한은 곱한 뒤 한 번만"
        assert P.TARGET_DENOM == {"cs": P.cs_denom, "cskt": P.cskt_denom} and (P.CS_FLOOR, P.CS_RATIO_MAX) == (0.05, 3.0), "목표 표"
        return passed("d' = max(ghi_cs/1000 × kt, 0.05), kt NaN → 1(cs 분모와 비트 단위로 같음), 하한은 곱한 뒤 한 번")
    record("P6: 목표 분모 수식", "통과", denom)

    def same_as_cs():
        kinds = {"gfs_kt": GF.GFS_KINDS["gfs_kt"]}
        cfg_c = {**E4, "target": "cs", "extra": ["gfs_kt"], "extra_src": {"gfs_kt": GF.GFS_SRC_MIN}, "extra_kind": kinds}
        cfg_k = {**cfg_c, "target": "cskt"}
        F, _, start, end = p3_frames(train_src, cfg_c)
        ts = F[17].ts
        tr_mask = (ts < start).to_numpy()
        sel = ((ts >= start) & (ts <= end)).to_numpy()

        def pred(cfg, kt):
            for r in P.ROUNDS:
                F[r]["gfs_kt"] = np.asarray(kt, dtype="float32")
            PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
            PR[17].loc[PR[17].index[:30], "elev"] = -5.0
            PR[10].loc[PR[10].index[:30], "elev"] = -5.0
            return P.train_predict({**cfg, "params": {"seed": 7}, "n_rounds": 10}, F, PR, tr_mask, smp)
        n = len(ts)
        base = pred(cfg_c, np.full(n, np.nan))
        assert np.array_equal(pred(cfg_k, np.full(n, np.nan)), base), "kt 전부 NaN인데 cs와 다름"
        assert np.array_equal(pred(cfg_k, np.ones(n)), pred(cfg_c, np.ones(n))), "kt 전부 1인데 cs와 다름"
        half = pred(cfg_k, np.full(n, 0.5))
        assert not np.array_equal(half, pred(cfg_c, np.full(n, 0.5))), "kt 0.5인데 cs와 같음"
        assert (half[:30] == 0).all() and (half >= 0).all() and (half <= 1.2 * 100.0 + 1e-9).all(), "야간 0·0~1.2×설비용량"
        try:
            P.train_predict({**E4, "target": "cskt", "params": {"seed": 7}, "n_rounds": 10}, F, {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}, tr_mask, smp)
        except ValueError:
            return passed("kt가 모두 NaN·1이면 target cskt 예측 = cs 예측(정확히 같음), kt 0.5면 다름, 야간 0, gfs_kt가 피처에 없으면 멈춤")
        return "다름", "gfs_kt가 피처에 없는데 학습함"
    record("P6: kt NaN이면 cs와 같은 예측", "통과", same_as_cs)

    def sub_rule():
        th = {r: Q6.sub_threshold(r) for r in (20, 12, 7, 6, 5, 4, 3, 2, 1, 0)}
        assert th == {20: -0.3, 12: -0.3, 7: -0.3, 6: -0.6, 5: -0.6, 4: -1.2, 3: -1.2, 2: None, 1: None, 0: None}, f"{th}"
        g = Q6.sub_gate
        assert g("차이 없음(유지)", [], -0.31, 12) and g("리더보드 후보", [], -0.3, 12), "차이 없음도 생성, 경계 포함"
        assert not g("차이 없음(유지)", [], -0.29, 12) and not g("기각", [], -3.0, 12) and not g("리더보드 후보", ["fold2"], -1.0, 12), "기준 미달·기각·가드 위반"
        assert not g("리더보드 후보", [], -5.0, 2) and g("리더보드 후보", [], -0.61, 6) and not g("리더보드 후보", [], -0.59, 6) and not g("리더보드 후보", [], -1.1, 4), "남은 횟수별 기준"
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "s.csv")
            rows = [{"date": "d", "file": "f", "method": f"리더보드 제출 #{i}/20 | 제출", "local_S": "NA", "check": "제출 완료"} for i in (1, 2, 3)]
            rows.append({"date": "d", "file": "f", "method": "생성만", "local_S": "NA", "check": "통과"})
            pd.DataFrame(rows).to_csv(p, index=False, encoding="utf-8")
            assert Q6.remaining_submissions(p) == 17, "남은 횟수"
            pd.DataFrame([rows[0], rows[2]]).to_csv(p, index=False, encoding="utf-8")
            try:
                Q6.remaining_submissions(p)
            except SystemExit:
                return passed("남은 7회 이상 −0.3M·5~6회 −0.6M·3~4회 −1.2M·2회 이하 없음, 차이 없음도 생성, 기각·가드 위반·기준 미달이면 안 만듦, 회차가 끊기면 멈춤")
        return "다름", "회차가 끊겨도 통과함"
    record("P6: 제출 기준 [SUB-1106]", "통과", sub_rule)

    def nan_days():
        ts = pd.Series(pd.to_datetime(["2023-05-02 12:00", "2024-06-10 12:00", "2024-06-10 05:00", "2024-06-10 20:00"]).tz_localize("Asia/Seoul").as_unit("us"))
        day, row = Q6.nan_masks(ts)
        assert list(day) == [True, False, False, False] and list(row) == [True, False, True, False], f"{list(day)}, {list(row)}"
        return passed("늦은 실행 2023-05-01의 대상일은 NaN 날, ts 5시는 NaN 행(날은 아님), ts 20시는 값 있음")
    record("P6: kt NaN 날·행 구분", "통과", nan_days)

    def fixed():
        with open(os.path.join(P.ROOT, "src", "cv3_p6.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
        bad = [a for a in args if any(k in a for k in ("weight", "ratio", "blend", "target", "floor", "seed", "thresh", "kt", "fold", "-tag", "sub"))]
        assert not bad, f"목표·비율·기준을 바꾸는 인자 {bad}"
        assert (Q6.TARGET, Q6.TAG, Q6.G2_TAG, Q6.CB_TAG, Q6.RULE_COMMIT) == ("cskt", "E4csF1G2kt", "E4csF1G2", "E4csF1G2cb", "68a7727"), "이름"
        assert C3.BLEND_WEIGHT == 0.5 and Q6.P3_MEAN_M == 129.914 and Q6.SUB_RULE == ((7, -0.3), (5, -0.6), (3, -1.2)) and Q6.SUB_KEEP == 2 and Q6.N_SUBMIT == 20, "고정값"
        with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            text = fh.read()
        assert Q6.RULE_KEY in text and Q6.TARGET_TEXT in text, "CLAUDE.md [P6] 문구"
        try:
            Q6.g2t_cfg({**E4})
        except ValueError:
            return passed("비율 50:50·[SUB-1106] 기준 고정, 목표·비율·기준을 바꾸는 인자 없음, 목표 문구가 CLAUDE.md [P6]와 같음, G2 cfg가 cs가 아니면 멈춤")
        return "다름", "cs가 아닌 cfg에서 G2t를 만듦"
    record("P6: 고정값·인자 없음", "통과", fixed)

    def untouched():
        for name in ("pipeline.py", "train_final.py", "cv3.py", "run_all.py", "gfs_features.py", "cv3_fx.py", "make_dg_submission.py",
                     "make_p3_submission.py", "cv3_p3.py", "cv3_p5.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            for n in ast.walk(tree):
                mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                assert "cv3_p6" not in [m.split(".")[0] for m in mods], f"{name}가 cv3_p6을 불러옴"
        with open(os.path.join(P.ROOT, "src", "cv3_p6.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        bad = []
        for n in ast.walk(tree):
            mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            bad += [m for m in mods if m.split(".")[0] in ("catboost", "xgboost", "cv3_p4", "http", "urllib", "socket", "requests", "ssl")]
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and "smp.csv" in n.value:
                bad.append(n.value)
        assert not bad, f"cv3_p6 금지 import·경로: {bad}"
        return passed("제출 경로·P3·P5 모듈이 cv3_p6을 불러오지 않음, cv3_p6은 catboost·네트워크를 직접 불러오지 않고 평가 구간 smp.csv 경로 없음")
    record("P6: 기존 경로 불변·네트워크 없음", "통과", untouched)


def p8_tests(train_src: dict) -> None:
    import ast
    import cv3_p3 as C3
    import cv3_p8 as Q8
    smp = P.load_smp_train()
    TZ = "Asia/Seoul"
    base = {**E4, "target": "cs"}
    F, _, start, _ = p3_frames(train_src, Q8.teacher_cfg(base, pd.Timestamp("2099-01-01", tz=TZ)))
    T = {r: F[r][(F[r].ts < start).to_numpy()].reset_index(drop=True) for r in P.ROUNDS}
    T["src"] = train_src
    cfg_T = {**Q8.teacher_cfg(base, start), "n_rounds": 5}

    def clean():
        ts = pd.to_datetime(["2021-10-05 12:00", "2021-10-05 12:00", "2021-10-05 13:00", "2021-10-05 14:00"]).tz_localize(TZ).as_unit("us")
        a = pd.DataFrame({"wa_station": "A1", "ts": ts, "wa_cloud": [10.0, 30.0, 150.0, 50.0], "wa_temp": [1.0, 3.0, 20.0, 20.0],
                          "wa_humidity": 50.0, "wa_rain": 0.0, "wa_wind_speed": [1.0, 1.0, 9999.0, 2.0]})
        ca, sa = Q8.clean_obs(a, "wa_station", Q8.OBS_A, "A")
        assert sa["dup_keys"] == 1 and len(ca) == 3, f"중복 {sa['dup_keys']}, 행 {len(ca)}"
        assert ca.obs_wa_cloud.iloc[0] == 20.0 and ca.obs_wa_temp.iloc[0] == 2.0, "중복 키 평균"
        assert np.isnan(ca.obs_wa_cloud.iloc[1]) and np.isnan(ca.obs_wa_wind_speed.iloc[1]) and ca.obs_wa_temp.iloc[1] == 20.0, "범위 밖만 NaN"
        assert ca.obs_wa_cloud.iloc[2] == 50.0 and sa["range_wa_cloud"] == 1 and sa["range_wa_wind_speed"] == 1, "범위 안 값 그대로"
        tb = pd.to_datetime(["2021-11-01 00:00", "2021-11-01 01:00", "2021-11-20 12:00", "2021-12-01 00:00", "2021-12-01 01:00"]).tz_localize(TZ).as_unit("us")
        b = pd.DataFrame({"wb_station": "B1", "ts": tb, **{c: 5.0 for c in Q8.OBS_B}})
        cb, sb = Q8.clean_obs(b, "wb_station", Q8.OBS_B, "B")
        nanrow = cb[[P.OBS_PREFIX + c for c in Q8.OBS_B]].isna().all(axis=1).tolist()
        assert nanrow == [False, True, True, True, False], f"2021-11 B 구간: {nanrow}"
        assert list(cb.columns) == ["wb_station", "ts"] + [P.OBS_PREFIX + c for c in Q8.OBS_B] and sb["b_window_rows"] == 3, "열 이름·구간 행 수"
        return passed("A 중복 키 평균, 범위 밖(운량 150·풍속 9999)만 NaN, B 실측은 2021-11-01 01:00~12-01 00:00(양끝 포함)만 전체 NaN, 열 이름 obs_")
    record("P8: 실측 정리", "통과", clean)

    def blocks():
        rng = np.random.default_rng(5)
        d0 = np.arange(np.datetime64("2023-01-01"), np.datetime64("2023-03-02"))
        days = np.repeat(d0, rng.integers(20, 30, len(d0)))
        tr = rng.uniform(size=len(days)) > 0.05
        b = Q8.block_bounds(days, tr)
        blk = Q8.block_of(days, b)
        cnt = Q8.block_check(blk, days, tr)
        assert (pd.Series(blk).groupby(days).nunique() == 1).all(), "하루가 두 블록에 걸침"
        u, n = np.unique(days[tr], return_counts=True)
        before = np.concatenate([[0], np.cumsum(n)[:-1]]) / n.sum()
        for k in range(1, 4):
            i = int(np.searchsorted(u, b[k - 1]))
            assert days[blk == k].min() == b[k - 1] and before[i] >= k / 4 > before[i - 1], f"경계 {k}"
        days2 = np.concatenate([days, np.repeat(np.datetime64("2023-01-10"), 3000)])
        tr2 = np.ones(len(days2), bool)
        try:
            Q8.block_check(Q8.block_of(days2, Q8.block_bounds(days2, tr2)), days2, tr2)
        except AssertionError:
            return passed(f"블록 4개, 날짜 단위·연속, 앞쪽 누적 비율이 k/4 이상인 첫날이 경계, 학습 행 {cnt}, 한 날에 몰려 4등분이 안 되면 멈춤")
        return "다름", "치우친 블록을 통과시킴"
    record("P8: OOF 블록 경계", "통과", blocks)

    def oof_outside():
        days = Q8.target_days(T[17].ts)
        tr = (~T[17].exclude).to_numpy()
        blk = Q8.block_of(days, Q8.block_bounds(days, tr))
        calls, real = [], P.train_predict

        def spy(cfg, TR, PR, tr_mask, smp_, return_models=False):
            calls.append((set(TR[17].ts[tr_mask]), PR[17].ts.tolist()))
            return real(cfg, TR, PR, tr_mask, smp_, return_models=return_models)
        P.train_predict = spy
        try:
            kwh, info = Q8.teacher_oof(cfg_T, T, blk, tr, smp, 7, power=lambda: True)
        finally:
            P.train_predict = real
        assert len(calls) == 4 and all(not (a & set(p)) for a, p in calls), "블록 학습 행과 예측 행이 겹침"
        pred = sorted(t for _, p in calls for t in p)
        assert pred == sorted(T[17].ts.tolist()) and len(pred) == len(set(pred)), "모든 행을 정확히 한 번 예측하지 않음"
        assert not np.isnan(kwh).any() and len(info) == 4 and all(i["obs_gain_share"] is not None for i in info), "OOF 값·정보"
        return passed(f"(c) 블록 4개 각각 블록 밖 행으로만 학습해 블록 행을 예측, 모든 행 정확히 한 번, 학습 행 {[i['train_rows'] for i in info]}")
    record("P8 (c): 교사 OOF는 블록 밖 행만 학습", "통과", oof_outside)

    def before_guard():
        refused = []
        sel_after = (F[17].ts >= start).to_numpy()
        PR_after = {r: F[r][sel_after].reset_index(drop=True) for r in P.ROUNDS}
        PR_in = {r: T[r].iloc[:50].reset_index(drop=True) for r in P.ROUNDS}
        full = {**F, "src": train_src}
        for lab, fn in (("학습 프레임에 fold 시작 이후 행", lambda: P.train_predict({**cfg_T, "params": {"seed": 7}}, full, PR_in, (full[17].ts < start).to_numpy(), smp)),
                        ("예측 프레임에 fold 시작 이후 행", lambda: P.train_predict({**cfg_T, "params": {"seed": 7}}, T, PR_after, np.ones(len(T[17]), bool), smp))):
            try:
                fn()
            except AssertionError:
                refused.append(lab)
        sites_s = pd.DataFrame({"site_id": ["PV1"], "wa_station": ["A1"], "wb_station": ["B1"]})
        ts3 = pd.Series(pd.to_datetime(["2024-05-31 22:00", "2024-05-31 23:00", "2024-06-01 00:00"]).tz_localize(TZ).as_unit("us"))
        bef = pd.Timestamp("2024-06-01 01:00", tz=TZ)
        oa = pd.DataFrame({"wa_station": "A1", "ts": ts3.iloc[:2], **{P.OBS_PREFIX + c: [1.0, 2.0] for c in Q8.OBS_A}})
        ob = pd.DataFrame({"wb_station": "B1", "ts": ts3, **{P.OBS_PREFIX + c: [3.0, 4.0, 5.0] for c in Q8.OBS_B}})
        T17s = pd.DataFrame({"site_id": "PV1", "ts": ts3})
        out = Q8.attach_obs(T17s, {"A": oa, "B": ob}, sites_s, bef)
        assert list(out.columns) == ["site_id", "ts"] + Q8.OBS and out.obs_wa_cloud.tolist()[:2] == [1.0, 2.0] and np.isnan(out.obs_wa_cloud.iloc[2]), "실측 붙이기"
        assert out.obs_wb_vis.tolist() == [3.0, 4.0, 5.0] and len(out) == 3, "B 실측 붙이기"
        late = pd.Timestamp("2024-06-01 01:00", tz=TZ)
        for lab, fn in (("교사 프레임에 fold 시작 이후 행", lambda: Q8.attach_obs(pd.DataFrame({"site_id": "PV1", "ts": pd.Series([late])}), {"A": oa, "B": ob}, sites_s, bef)),
                        ("실측 표에 fold 시작 이후 행", lambda: Q8.attach_obs(T17s, {"A": oa, "B": pd.concat([ob, ob.iloc[[0]].assign(ts=late)])}, sites_s, bef))):
            try:
                fn()
            except AssertionError:
                refused.append(lab)
        assert len(refused) == 4, f"거부한 경우 {refused}"
        f3 = next(x for x in Q8.FOLDS if x[0] == "fold3")[1]
        obs, st = Q8.load_obs(f3)
        assert all(o.ts.max() < f3 for o in obs.values()) and all(pd.Timestamp(s["ts_max"]) < f3 for s in st.values()), "실제 실측 읽기에 fold 시작 이후 행"
        for w, (_, _, cols) in Q8.OBS_FILES.items():
            for c in cols:
                v = obs[w][P.OBS_PREFIX + c].to_numpy(dtype="float64")
                lo, hi = Q8.RANGE[c]
                assert not (~np.isnan(v) & ((v < lo) | (v > hi))).any(), f"정리 뒤 범위 밖 {c}"
        return passed(f"(d) 거부 {len(refused)}건({', '.join(refused)}), 실제 실측은 행 필터로 fold3 시작 전만 읽음(A 최대 {st['A']['ts_max']}), 정리 뒤 범위 밖 0")
    record("P8 (d): 교사는 검증·평가 구간 행을 읽지 않음", "통과", before_guard)

    def student_paths():
        plan = C3.g2_cfg_plan()
        f = P.feats_for(Q8.student_cfg(plan))
        assert len(f) == C3.N_G2 and C3.feats_sha(f) == C3.FEATS_SHA, "(a) 학생 피처 해시 ≠ G2"
        ct = Q8.teacher_cfg(plan, start)
        fT = P.feats_for(ct)
        assert fT[:C3.N_G2] == f and fT[C3.N_G2:] == Q8.OBS, "교사 피처 = G2 163열 + 실측 13열"
        TR = {"src": train_src}
        P.check_no_leak(fT, ct, TR, where="selftest 교사(플래그)")
        noflag = {k: v for k, v in ct.items() if k != "teacher_obs"}
        bad_kind = {**ct, "extra_kind": {**ct["extra_kind"], "obs_wa_cloud": ("forecast_A",)}}
        lag = {**ct, "extra": ct["extra"] + ["energy_lag1"], "extra_src": {**ct["extra_src"], "energy_lag1": -1440},
               "extra_kind": {**ct["extra_kind"], "energy_lag1": ("actual_energy",)}, "teacher_obs": {"cols": Q8.OBS + ["energy_lag1"], "before": start}}
        cases = (("학생 cfg에 교사 플래그", lambda: Q8.student_cfg(ct)),
                 ("학생 cfg에 실측 열", lambda: Q8.student_cfg({**plan, "extra": plan["extra"] + ["obs_wa_cloud"]})),
                 ("플래그 없는 cfg의 실측 열", lambda: P.check_no_leak(fT, noflag, TR)),
                 ("플래그에 obs_가 아닌 금지 열", lambda: P.check_no_leak(P.feats_for(lag), lag, TR)),
                 ("실측 열 종류를 바꿈", lambda: P.check_no_leak(fT, bad_kind, TR)),
                 ("학생 프레임에 실측 열", lambda: Q8.frames_clean({10: pd.DataFrame({"a": [1.0]}), 17: pd.DataFrame({"obs_wa_cloud": [1.0]})})))
        refused = []
        for lab, fn in cases:
            try:
                fn()
            except (ValueError, AssertionError):
                refused.append(lab)
        assert len(refused) == len(cases), f"통과시킨 경우: {[l for l, _ in cases if l not in refused]}"
        return passed(f"(a) 학생 피처 163개 해시 = G2, (b) 교사 플래그 있으면 통과·{len(refused)}가지 우회는 모두 멈춤({', '.join(refused)})")
    record("P8 (a)(b): 학생 = G2 피처, 실측 열 없음", "통과", student_paths)

    def fixed():
        with open(os.path.join(P.ROOT, "src", "cv3_p8.py"), encoding="utf-8") as fh:
            src = fh.read()
        tree = ast.parse(src)
        args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
        bad = [a for a in args if any(k in a for k in ("weight", "ratio", "blend", "seed", "thresh", "block", "obs", "fold", "-tag", "sub", "teacher", "range"))]
        assert not bad, f"정의·비율·문턱을 바꾸는 인자 {bad}"
        assert Q8.screen_pass(-600_000.0) and Q8.screen_pass(-600_001.0) and not Q8.screen_pass(-599_999.0) and not Q8.screen_pass(5.0), "문턱 ≤ −0.6M"
        assert (Q8.TAG, Q8.G2_TAG, Q8.CB_TAG, Q8.RULE_COMMIT, Q8.N_BLOCKS, Q8.SCREEN_SET, Q8.SCREEN_FOLD, Q8.OBS_SRC) == \
               ("E4csF1G2ds", "E4csF1G2", "E4csF1G2cb", "b15ac94", 4, "S1", "fold3", 1440), "이름·고정값"
        assert Q8.teacher_seed("S1") == 2024 and Q8.teacher_seed("S2") == 11 and C3.BLEND_WEIGHT == 0.5 and len(Q8.OBS) == 13 and Q8.OBS_A == P.WA_BASE, "시드·비율·열"
        with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            text = fh.read()
        assert all(k in text for k in (Q8.RULE_KEY, Q8.RULE_KEY2, Q8.OBS_TEXT, Q8.SCREEN_TEXT)), "CLAUDE.md [P8-SCREEN]·[P8] 문구"
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "load_obs"]
        kw = [k.arg for n in ast.walk(calls[0]) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "read_parquet" for k in n.keywords]
        assert "filters" in kw, "실측을 행 필터 없이 읽음"
        return passed("문턱 ≤ −0.6M(경계 포함), 블록 4·교사 시드 S1 2024·S2 11·비율 50:50 고정, 바꾸는 인자 없음, CLAUDE.md 문구와 같음, 실측은 행 필터로 읽음")
    record("P8: 고정값·인자 없음", "통과", fixed)

    def stage2():
        from cv3_fx import RUN_SETS, JUDGE
        cells = list(Q8.STAGE2_CELLS) + [(Q8.SCREEN_SET, Q8.SCREEN_FOLD)]
        assert len(Q8.STAGE2_CELLS) == 3 and sorted(cells) == sorted((s, f) for s in RUN_SETS for f in JUDGE), f"2단계 칸 {Q8.STAGE2_CELLS}"
        with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            text = fh.read()
        assert Q8.STAGE2_TEXT in text and text.index(Q8.STAGE2_TEXT) > text.index(Q8.RULE_KEY2), "CLAUDE.md [P8]에 사용자 승인 표시 없음"
        with open(os.path.join(P.ROOT, "src", "cv3_p8.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        run_fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "run")
        blk = next(n for n in ast.walk(run_fn) if isinstance(n, ast.If) and isinstance(n.test, ast.Attribute) and n.test.attr == "train2")
        calls = sorted((n.lineno, n.func.id) for n in ast.walk(blk) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                       and n.func.id in ("stage2_ok", "precheck", "train_cell"))
        order = [c for _, c in calls]
        assert order == ["stage2_ok", "precheck", "train_cell"], f"2단계 순서 {order}"
        assert Q8.MEMO == "memo:증류 P8 판정", "기록 이름"
        return passed("2단계 = 나머지 세 칸(fold3·S2, fold2·S1, fold2·S2) + 1단계 칸 = 4칸, CLAUDE.md [P8]에 승인 표시, 승인·문턱 확인 → 사전 확인 → 학습 순서")
    record("P8: 2단계 칸·승인 표시", "통과", stage2)

    def untouched():
        for name in ("pipeline.py", "train_final.py", "cv3.py", "run_all.py", "gfs_features.py", "cv3_fx.py", "make_dg_submission.py", "make_p3_submission.py",
                     "cv3_p3.py", "cv3_p5.py", "cv3_p6.py", "cv3_seedsets.py", "check_availability.py", "validators.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            for n in ast.walk(tree):
                mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                assert "cv3_p8" not in [m.split(".")[0] for m in mods], f"{name}가 cv3_p8을 불러옴"
        with open(os.path.join(P.ROOT, "src", "cv3_p8.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        bad = []
        for n in ast.walk(tree):
            mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            bad += [m for m in mods if m.split(".")[0] in ("catboost", "xgboost", "cv3_p4", "http", "urllib", "socket", "requests", "ssl")]
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and ("smp.csv" in n.value or ("observed" in n.value and "test" in n.value)):
                bad.append(n.value)
        assert not bad, f"cv3_p8 금지 import·경로: {bad}"
        return passed("제출·학습 공통 경로가 cv3_p8을 불러오지 않음(학생·추론 경로에 교사 코드 없음), cv3_p8은 catboost·네트워크를 직접 불러오지 않고 평가 구간 smp.csv·실측 경로 없음")
    record("P8: 기존 경로 불변·네트워크 없음", "통과", untouched)

    def sub_gate_log():
        from cv3_fx import RUN_SETS, JUDGE

        def mk(a_m: float, guard: str = "없음", raw: str = "차이 없음(유지)", memo: bool = True) -> pd.DataFrame:
            rows = []
            for s in RUN_SETS:
                for f in JUDGE:
                    rows += [{"experiment": f"cv3p3:P3:{s}:{f}", "change": "", "val_W": 100e6}, {"experiment": f"cv3p8:P8:{s}:{f}", "change": "", "val_W": 100e6 + a_m * 1e6}]
            if memo:
                rows.append({"experiment": Q8.MEMO, "change": f"[P8] 학생(…, 정답만 교사 OOF: …) + CatBoost, 판정 v2 fold2·3 → {raw}, 최종 {raw}. A {a_m:+.3f}M, 가드 위반 {guard}. 참고", "val_W": "NA"})
            return pd.DataFrame(rows)
        got = {k: Q8.gate_from_log(lg, rem)[0] for k, (lg, rem) in {
            "충족": (mk(-0.455), 12), "경계": (mk(-0.3), 12), "A 부족": (mk(-0.2), 12), "가드 위반": (mk(-0.9, "fold3"), 12), "기각": (mk(-3.0, raw="기각"), 12),
            "남은 6회": (mk(-0.455), 6), "남은 2회": (mk(-2.0), 2), "기록 없음": (mk(-0.9, memo=False), 12)}.items()}
        want = {"충족": True, "경계": True, "A 부족": False, "가드 위반": False, "기각": False, "남은 6회": False, "남은 2회": False, "기록 없음": False}
        assert got == want, f"{got}"
        return passed("기록의 판정·가드 문구와 로그 4칸 A로 [SUB-1106] 기준 적용: A −0.455M·12회 충족, 경계 −0.3M 포함, A 부족·가드 위반·기각·6회(−0.6M)·2회·기록 없음은 불충족")
    record("P8 제출: 생성 조건을 기록에서 읽기", "통과", sub_gate_log)

    def sub_path():
        import check_fx_sub as CK
        import diag_fx_gap as DG
        import make_dg_submission as MD
        import make_p8_submission as M8
        import train_final as TF_
        assert (M8.DST, M8.SEEDS, M8.TEACHER_SEED, M8.CB_SRC) == ("e4csfxgrdc5_mirror", [7, 42, 123, 2024, 31337], 7, "e4csfxgrc5_mirror"), "이름·시드"
        assert M8.CB_SRC_SHA256 == CK.P8_CB_SHA256 and M8.G2_SRC_SHA256 == CK.P3_SRC_SHA256, "입력 해시"
        assert M8.BEFORE == TF_.TRAIN_END + pd.Timedelta(hours=1) == pd.Timestamp("2025-06-01 01:00", tz=TZ), "교사 경계 = 평가 구간 첫 시각"
        assert CK.PRESETS["P8"] == ("[P8-SUB]", "e4csfxgrc5_mirror_dg", 60094.2, True) and CK.REPRO_KEY["P8"][0] == "make_p8_submission", "check_fx_sub P8"
        g = DG.PRESETS["P8"]
        assert (g["cand_sub"], g["base_sub"], g["cand_log"], g["base_log"], g.get("p8")) == ("e4csfxgrdc5_mirror_dg", "e4csfxgrc5_mirror_dg", "cv3p8:P8:{}:fold3", "cv3p3:P3:{}:fold3", True), "diag_fx_gap P8"
        assert MD.DG_SRC_BLEND[("cs", "F1", "G2", "P8")]["s_row"] == "cv3p8:P8:{}:fold3", "make_dg_submission P8"
        with open(os.path.join(P.ROOT, "src", "make_p8_submission.py"), encoding="utf-8") as fh:
            src = fh.read()
        with open(os.path.join(P.ROOT, "src", "train_final.py"), encoding="utf-8") as fh:
            tf_src = fh.read()
        seed_line = 'c = {**cfg, "params": {**cfg.get("params", {}), "seed": sd}}'
        assert seed_line in src and seed_line in tf_src and "P.train_predict(c, TR, PR, mask, smp)" in src and "P.train_predict(c, TR, PR, mask, smp)" in tf_src, "학생 학습이 train_final과 같은 호출이 아님"
        tree = ast.parse(src)
        args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
        assert sorted(args) == ["--check-only", "--name", "--no-other-training", "--repro", "--resume"], f"인자 {args}"
        bad = []
        for n in ast.walk(tree):
            mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            bad += [m for m in mods if m.split(".")[0] in ("catboost", "xgboost", "http", "urllib", "socket", "requests", "ssl")]
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and "smp.csv" in n.value:
                bad.append(n.value)
        assert not bad, f"금지 import·경로 {bad}"
        for need in ("Q8.student_cfg(cfg)", "Q8.frames_clean(TR)", "Q8.frames_clean(PR)", "P.check_no_leak(feats, cfg, TR, PR", "availability(cfg, TR, PR, mask",
                     "Q8.teacher_frames(TR, sites, BEFORE)", "Q8.obs_check(", "Q8.gate_from_log(", "cb_share("):
            assert need in src, f"제출 경로에 없음: {need}"
        return passed("이름 e4csfxgrdc5_mirror(_dg)·학생 시드 5개·교사 시드 7·입력 해시 2개 고정, 교사 경계 = 2025-06-01 01:00, 학생 학습 = train_final과 같은 호출, "
                      "학생 cfg·프레임 실측 열 없음·누출·가용성 검사 연결, check_fx_sub·diag_fx_gap·make_dg_submission에 P8 등록, 바꾸는 인자·catboost·네트워크 없음")
    record("P8 제출: 경로·고정값", "통과", sub_path)

    def repro_p8():
        import inspect, subprocess
        import run_all as RA
        import make_p8_submission as M8
        assert RA.EXPECTED[("P8", "forecast")][0] == "760ED735F61E8E1FB8F0DD0EAF0B74667961A9D000196558AD879A272CFAF032", "P8 해시"
        assert RA.EXPECTED[("P8DG", "forecast")][0] == "B41A651FB824833540E27D4D09E9E2ACCBE78DD9547E1C325BC0B71937FC6B72", "P8+DG 해시"
        assert RA.EXPECTED[("P3", "forecast")][0] == M8.CB_SRC_SHA256 and RA.EXPECTED[("FXGR", "forecast")][0] == M8.G2_SRC_SHA256, "입력 해시가 G2·P3 기대 해시와 다름"
        assert RA.P8_NEEDS == (M8.G2_SRC, M8.CB_SRC), "입력 폴더"
        body = ast.parse(inspect.getsource(M8.check_core)).body[0].body[1:]    # 설명문을 뺀 코드만 본다
        src = "\n".join(ast.unparse(n) for n in body)
        assert all(x not in src for x in ("CLAUDE.md", "git", "experiment_log", "plan_regions", "check_rule")), "재현 경로 확인이 git·CLAUDE.md·기록에 기댐"

        def dry(*opt):
            r = subprocess.run([sys.executable, os.path.join(P.ROOT, "src", "run_all.py"), *opt, "--dry-run"], cwd=P.ROOT, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            return r.returncode, r.stdout
        rc, out = dry("--with-cs", "--with-g2", "--with-p3", "--with-p8")
        assert rc == 0, f"종료 코드 {rc}"
        p3dg = out.index("src/make_dg_submission.py --src e4csfxgrc5_mirror --name e4csfxgrc5_mirror_dg")
        p8 = out.index("src/make_p8_submission.py --name e4csfxgrdc5_mirror --repro")
        dg = out.index("src/make_dg_submission.py --src e4csfxgrdc5_mirror --name e4csfxgrdc5_mirror_dg")
        assert p3dg < p8 < dg, "단계 순서"
        assert out.count("src/fetch_gfs.py --verify") == 1 and "requirements.txt 20개 = 설치 버전" in out, "GFS 한 번·requirements 확인"
        assert "14) 증류" in out and "16) 공식 검증기 official_validator (e4csfxgrdc5_mirror_dg)" in out, "단계 번호"
        assert "make_p8" not in dry("--with-cs", "--with-g2", "--with-p3")[1], "--with-p8 없이 P8 단계가 들어감"
        assert dry("--with-cs", "--with-g2", "--with-p3", "--with-p8", "--p3-name", "x")[0] != 0, "P3 이름이 기본값이 아닌데 멈추지 않음"
        return passed("기대 해시 4개(P8·P8+DG), --with-cs --with-g2 --with-p3 --with-p8이 P3 뒤 14~16단계로 P8을 만들고 GFS는 한 번·requirements 확인, "
                      "없으면 P8 단계 없음, P3 이름이 다르면 멈춤, 재현 경로 확인은 git·CLAUDE.md·기록에 기대지 않음")
    record("P8 재현: run_all --with-p8", "통과", repro_p8)


def p9_tests(train_src: dict) -> None:
    import ast
    import lightgbm as lgb_
    import cv3_p9 as Q9
    smp = P.load_smp_train()

    def synth():
        res = Q9.synthetic_check()
        return passed("⓪ " + " / ".join(x.split(":")[0] for x in res) + " — 가중치 2배 행 grad·hess 2배, 엔진 잎 값 = Σw·sign ÷ Σw × 학습률, 시작값 래퍼")
    record("P9 ⓪: 가중치 합성 시험", "통과", synth)

    def alpha_def():
        rng = np.random.default_rng(4)
        n = 600
        k = rng.integers(0, 40, n)
        capd, r, w = rng.uniform(1, 50, n), rng.uniform(0, 3, n), rng.uniform(1, 9, n)
        preds = rng.uniform(0, 3, n)
        e = capd * (preds - r)
        E = np.bincount(k, weights=e, minlength=40)
        g0, h0 = Q9.make_fobj(k, 40, capd, r, w, 0.0)(preds, None)
        g1, _ = Q9.make_fobj(k, 40, capd, r, w, 1.0)(preds, None)
        g5, h5 = Q9.make_fobj(k, 40, capd, r, w, 0.5)(preds, None)
        assert np.array_equal(g0, w * np.sign(e)) and np.array_equal(h0, w) and np.array_equal(h5, w), "α = 0·헤시안"
        assert np.array_equal(g1, w * np.sign(E[k])), "α = 1 = 묶음 부호"
        assert np.allclose(g5, w * (0.5 * np.sign(e) + 0.5 * np.sign(E[k])), rtol=0, atol=1e-12), "α = 0.5"
        same = pd.Series(np.sign(g1 / w)).groupby(k).nunique()
        assert (same == 1).all(), "같은 칸의 묶음 부호가 다름"
        assert Q9.weighted_median(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 5.0])) == 3.0 and Q9.weighted_median(np.array([3.0, 1.0, 2.0]), np.ones(3)) == 2.0, "가중 중앙값"
        return passed("α = 0 = w·sign(e), α = 1 = w·sign(E_칸), α = 0.5 = 반반, hess = w, 같은 칸은 묶음 부호 같음, 가중 중앙값(보간 없음)")
    record("P9: 목적함수 정의", "통과", alpha_def)

    def renew_diff():
        rng = np.random.default_rng(8)
        n = 2000
        X = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc")).astype("float32")
        r, w = rng.uniform(0, 3, n), rng.uniform(1, 5, n)
        ex = {"bagging_fraction": 1.0, "bagging_freq": 0, "feature_fraction": 1.0, "min_data_in_leaf": 100}
        m = Q9.fit_mix(X, r, w, 7, 0.0, np.arange(n), n, np.ones(n), n_rounds=1, params_extra=ex)
        b = lgb_.train({**P.LGB_PARAMS, "seed": 7, **ex, "objective": "l1"}, lgb_.Dataset(X, r, weight=w), num_boost_round=1)
        mine, theirs = m.predict(X), b.predict(X)
        assert not np.allclose(mine, theirs, rtol=1e-6, atol=1e-9), "내장 L1과 사용자 정의 α = 0의 첫 그루가 같음 (잎 보정이 빠지지 않음?)"
        return passed(f"내장 L1(잎 보정·시작값 있음)과 사용자 정의 α = 0의 첫 그루 예측이 다름 (최대 차이 {np.abs(mine - theirs).max():.3f}) → 1단계 α = 0 대조군으로 구현 손실을 잼")
    record("P9: 내장 L1 잎 보정 차이 기록", "통과", renew_diff)

    def index_path():
        cfg = {**E4, "target": "cs", "n_rounds": 5}
        F, _, start, end = p3_frames(train_src, cfg)
        ts = F[17].ts
        tr_mask = (ts < start).to_numpy()
        sel = ((ts >= start) & (ts <= end)).to_numpy()
        PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
        mirror = pd.Series({"PV1": "G1"})
        real = P.fit
        p, m, feats, timer = Q9.train_predict_mix(cfg, F, PR, tr_mask, smp, 7, 0.5, mirror)
        assert P.fit is real and isinstance(m, Q9.Mixed) and len(p) == len(PR[17]) and (p >= 0).all(), "학습 뒤 fit 복귀·예측"
        assert "칸" in timer["check"], "학습 직전 색인·목적함수 확인이 돌지 않음"
        try:
            Q9.train_predict_mix(cfg, F, PR, tr_mask, smp, 7, 0.5, pd.Series({"PVX": "G1"}))
        except AssertionError:
            pass
        else:
            return "다름", "mirror에 없는 발전소를 통과시킴"
        assert P.fit is real, "예외 뒤 fit이 복귀하지 않음"
        site = F[17].site_id.to_numpy()
        ti = F[17].ts.dt.tz_localize(None).to_numpy().astype("datetime64[us]").view("int64")
        idx = np.flatnonzero(tr_mask)
        k, K = Q9.bundle_keys(idx, tr_mask, site, ti, mirror)
        assert K == len(np.unique(ti[idx])) and len(k) == len(idx), "칸 수 = 학습 시각 수 (발전소 1곳·묶음 1개)"
        try:
            Q9.bundle_keys(idx[::-1], tr_mask, site, ti, mirror)
        except AssertionError:
            return passed(f"X.index = 학습 행 위치로 (묶음, ts) 칸 {K}개, 학습 직전 확인({timer['check'][:30]}…), 학습·예외 뒤 pipeline.fit 복귀, 행 순서가 바뀌거나 mirror에 없으면 멈춤")
        return "다름", "행 순서가 바뀐 색인을 통과시킴"
    record("P9: 학습 행 색인·fit 복귀", "통과", index_path)

    def base_and_gate():
        real = Q9.pred_path
        Q9.pred_path = lambda *a_: os.path.join(tempfile.gettempdir(), "p9_none.parquet")
        try:
            Q9.check_p8_base({}, None, None, None, None, pd.DataFrame())
        except SystemExit:
            pass
        else:
            return "다름", "기준 저장본이 없어도 멈추지 않음"
        finally:
            Q9.pred_path = real
        assert Q9.screen_pass(-300_001.0) and not Q9.screen_pass(-300_000.0) and not Q9.screen_pass(-299_999.0) and not Q9.screen_pass(1.0), "문턱 < −0.3M(경계 불통과)"
        return passed("기준 P8+DG 저장본이 없으면 멈춤, 문턱 −300,001원 통과·−300,000원 이상 불통과")
    record("P9: 기준 P8+DG 확인·문턱", "통과", base_and_gate)

    def fixed():
        with open(os.path.join(P.ROOT, "src", "cv3_p9.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
        bad = [a_ for a_ in args if any(x in a_ for x in ("alpha", "weight", "ratio", "blend", "seed", "thresh", "fold", "-tag", "sub", "base"))]
        assert not bad, f"α·비율·기준을 바꾸는 인자 {bad}"
        assert (Q9.ALPHA, Q9.TAGS, Q9.RULE_COMMIT, Q9.P8_MEAN_M, Q9.SCREEN_THR, Q9.ST_TAG, Q9.CB_TAG) == \
               (0.5, {0.0: "E4csF1G2j0", 0.5: "E4csF1G2j5"}, "9f51d73", 129.459, -300_000.0, "E4csF1G2ds", "E4csF1G2cb"), "고정값"
        assert Q9.STAGE2_CELLS == [("S2", "fold3"), ("S1", "fold2"), ("S2", "fold2")], "2단계 칸"
        with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            text = fh.read()
        assert all(x in text for x in (Q9.RULE_KEY, Q9.RULE_KEY2, Q9.OBJ_TEXT, Q9.SCREEN_TEXT, Q9.STAGE2_TEXT)), "CLAUDE.md [P9] 문구"
        bad = []
        for n in ast.walk(tree):
            mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            bad += [m for m in mods if m.split(".")[0] in ("catboost", "xgboost", "http", "urllib", "socket", "requests", "ssl")]
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and "smp.csv" in n.value:
                bad.append(n.value)
        assert not bad, f"금지 import·경로 {bad}"
        for name in ("pipeline.py", "train_final.py", "cv3.py", "run_all.py", "cv3_seedsets.py", "check_availability.py", "validators.py", "cv3_p3.py", "cv3_p8.py",
                     "make_p8_submission.py", "make_p3_submission.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                t2 = ast.parse(fh.read())
            for n in ast.walk(t2):
                mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                assert "cv3_p9" not in [m.split(".")[0] for m in mods], f"{name}가 cv3_p9를 불러옴"
        return passed("α 0.5·대조군 0·문턱 −0.3M·기준 P8(129.459M)·2단계 칸 고정, 바꾸는 인자 없음, CLAUDE.md 문구(사전 승인 포함)와 같음, 공통 경로가 cv3_p9를 불러오지 않음, catboost·네트워크·평가 SMP 없음")
    record("P9: 고정값·인자 없음·경로 불변", "통과", fixed)


def p11_tests(train_src: dict) -> None:
    import ast, datetime as dt_, importlib.util, math
    import cv3_p11 as N11
    from cv3_p2 import dg_apply
    smp = P.load_smp_train()
    has_torch = importlib.util.find_spec("torch") is not None
    skip = lambda: passed("torch 없음, 건너뜀 (제출 경로 환경, requirements.txt 밖). 실험 사전 확인은 torch 검사에서 멈춘다")

    def synth():
        res = N11.synthetic_check()
        return passed("⓪ " + " / ".join(x.split(":")[0] for x in res) + " — 가중치 2배 행 기울기 2배, 같은 시드 예측 바이트 같음·다른 시드 다름, 가중치 평균 1 정규화, 조기 종료 E*")
    record("P11 ⓪: 합성 시험", "통과", synth if has_torch else skip)

    def prep():
        rng = np.random.default_rng(2)
        Xs = rng.normal(size=(400, 5)).astype("float32")
        Xs[::7, 0] = np.nan                               # 통계 행에 NaN이 있는 열 → 결측 표시 열
        Xs[:, 3] = 2.5                                    # 표준편차 0
        Xs[:, 4] = np.nan                                 # 통계 행이 모두 NaN → 0으로 채움
        Xs[5, 1] = 1e6                                    # 자르기 확인용
        Xo = rng.normal(size=(300, 5)).astype("float32")
        Xo[::5, 2] = np.nan                               # 다른 행에만 NaN
        p = N11.Prep.fit(Xs)
        assert list(p.ind) == [0, 4] and p.n_rows == 400 and p.med[4] == 0.0 and p.std[3] == 1.0, "결측 표시 열·채우기·표준편차 0 처리"
        assert abs(p.med[0] - float(np.nanmedian(Xs[:, 0]))) < 1e-6, "중앙값"
        zs = p.transform(Xs)
        assert zs.shape == (400, 7) and zs.dtype == np.float32 and np.abs(zs[:, :5]).max() <= 10.0 and zs[5, 1] == 10.0, "±10 자르기·모양"
        assert np.array_equal(zs[:, 5], np.isnan(Xs[:, 0]).astype("float32")) and np.all(zs[:, 3] == 0.0), "결측 표시 값·상수 열"
        assert p.other_nan(Xo) == 1 and p.transform(Xo).shape == (300, 7) and not np.isnan(p.transform(Xo)).any(), "다른 행에만 NaN인 열 수"
        p2 = N11.Prep.fit(Xs)
        Xo2 = Xo * 100.0 + 5.0
        _ = p2.transform(Xo2)
        assert p2.sha() == p.sha(), "통계 행이 같으면 통계가 같음 (다른 행 값은 통계에 안 들어감)"
        return passed("통계 행에 NaN 있는 열만 결측 표시 열, 중앙값 채우기(모두 NaN이면 0), 표준편차 0 → 1, ±10 자르기, 다른 행에만 NaN인 열 1개 셈, 다른 행 값과 무관")
    record("P11: 전처리 통계·결측 표시 열", "통과", prep)

    def holdout():
        ts = pd.Series(pd.date_range("2024-01-01 06:00", "2024-05-31 19:00", freq="h", tz="Asia/Seoul").as_unit("us"))
        ts = ts[ts.dt.hour.between(6, 19)].reset_index(drop=True)
        hold, txt = N11.holdout_split(ts, dt_.date(2024, 5, 31))
        td = pd.to_datetime(P.target_date(ts))
        assert hold.sum() > 0 and td[hold].min() == pd.Timestamp("2024-04-01") and td[~hold].max() == pd.Timestamp("2024-03-31"), "4월 1일 포함·3월 31일 제외"
        assert N11.expect_last_of(pd.Timestamp("2024-06-01 01:00", tz="Asia/Seoul")) == dt_.date(2024, 5, 31), "fold3 마지막 대상일"
        for bad_ts, last in ((ts, dt_.date(2024, 5, 30)), (ts[(td < pd.Timestamp("2024-04-20")) | (td > pd.Timestamp("2024-04-21"))].reset_index(drop=True), dt_.date(2024, 5, 31)),
                             (ts[td >= pd.Timestamp("2024-04-01")].reset_index(drop=True), dt_.date(2024, 5, 31))):
            try:
                N11.holdout_split(bad_ts, last)
            except AssertionError:
                continue
            return "다름", "마지막 날 다름·빠진 날·적합 행 없음을 통과시킴"
        return passed(f"61일 = 2024-04-01~05-31 ({txt}), fold 시작 01:00 → 전날이 마지막 대상일, 마지막 날이 다르거나 날이 빠지거나 적합 행이 없으면 멈춤")
    record("P11: 홀드아웃 61일", "통과", holdout)

    def index_path():
        cfg = {**E4, "target": "cs", "n_rounds": 5}
        F, _, _, _ = p3_frames(train_src, cfg, n=24 * 130)
        ts = F[17].ts
        start, end = ts.iloc[24 * 110], ts.iloc[24 * 130 - 1]
        tr_mask = (ts < start).to_numpy()
        sel = ((ts >= start) & (ts <= end)).to_numpy()
        PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
        real = P.fit
        p, m, feats, info = N11.train_predict_nn(cfg, F, PR, tr_mask, smp, 7, N11.expect_last_of(start), max_epochs=2)
        assert P.fit is real and isinstance(m, N11.NNModel) and len(p) == len(PR[17]) and (p >= 0).all(), "학습 뒤 fit 복귀·예측"
        assert 1 <= info["E_star"] <= 2 and info["train_rows"] == int(tr_mask.sum()) and 0 < info["fit_rows"] < info["train_rows"] and "61일" in info["holdout"], "A·B단계·홀드아웃"
        try:
            N11.train_predict_nn(cfg, F, PR, tr_mask, smp, 7, N11.expect_last_of(start) - dt_.timedelta(days=1), max_epochs=2)
        except AssertionError:
            pass
        else:
            return "다름", "마지막 대상일이 다른데 통과시킴"
        assert P.fit is real, "예외 뒤 fit이 복귀하지 않음"
        return passed(f"pipeline.train_predict hook으로 A단계(E* {info['E_star']}) → B단계, {info['holdout']}, 학습·예외 뒤 pipeline.fit 복귀")
    record("P11: 학습 경로·fit 복귀", "통과", index_path if has_torch else skip)

    def gate_blend():
        assert N11.screen_pass(-300_001.0) and not N11.screen_pass(-300_000.0) and not N11.screen_pass(-299_999.0) and not N11.screen_pass(1.0), "문턱"
        rng = np.random.default_rng(6)
        S, C, Nn = (rng.uniform(0, 100, 50) for _ in range(3))
        t = rng.uniform(2.0, 5.0, 50)
        assert np.allclose(N11.blend3(S, C, Nn), (S + C + Nn) / 3.0, rtol=0, atol=1e-12), "1/3 결합"
        a1 = dg_apply(N11.blend3(S, C, Nn), -0.005, t, 4.0)
        a2 = N11.blend3(*(dg_apply(v, -0.005, t, 4.0) for v in (S, C, Nn)))
        assert np.abs(a1 - a2).max() < 1e-9, "평균 뒤 DG = DG 뒤 평균"
        try:
            N11.blend3(S, C, np.r_[Nn[:-1], np.nan])
        except ValueError:
            pass
        else:
            return "다름", "NaN 결합 입력을 통과시킴"
        assert N11.expected_q(1.0, 1.0) == 1.0 and abs(N11.expected_q(1.1, 0.9) - math.sqrt((4 + 1.21 + 3.96) / 9)) < 1e-12, "1/3 공식"
        return passed("문턱 −300,001원 통과·−300,000원 이상 불통과, (S + C + N) ÷ 3, 평균 뒤 DG = DG 뒤 평균, NaN이면 멈춤, q(1, 1) = 1")
    record("P11: 문턱·1/3 결합·공식", "통과", gate_blend)

    def meta_keys():
        import json as js_
        feats = [f"c{i}" for i in range(163)]
        now = N11.meta_now(feats)
        info = {k: f"v_{k}" for k in N11.SEED_INFO_KEYS}
        info.update({"torch_setup": "스레드 8, interop 1, 결정적 연산 True", "fit": 1.0, "predict": 2.0})
        assert not set(N11.SEED_INFO_KEYS) & set(now) and "torch" not in N11.SEED_INFO_KEYS, "학습 정보 키와 설정 키가 겹침"
        m = js_.loads(js_.dumps(N11.make_seed_meta(feats, 7, info, 3.0), ensure_ascii=False))
        assert {k: m.get(k) for k in now} == now and m["torch"] == N11.TORCH_VER and m["torch_setup"].startswith("스레드"), "저장 메타의 설정 값(재사용 판단)이 meta_now와 다름"
        real = N11.SEED_INFO_KEYS
        N11.SEED_INFO_KEYS = real + ("torch",)
        try:
            N11.make_seed_meta(feats, 7, {**info, "torch": "덮어쓰는 값"}, 3.0)
        except AssertionError:
            return passed("학습 정보는 별도 키(torch_setup 등), \"torch\" = 2.15.0 유지, JSON으로 쓰고 읽어도 설정 값 = meta_now, 같은 키를 덮어쓰면 파일을 쓰기 전에 멈춤")
        finally:
            N11.SEED_INFO_KEYS = real
        return "다름", "설정 키를 덮어쓰는 메타를 통과시킴"
    record("P11: 시드 메타 키 덮어쓰기", "통과", meta_keys)

    def fixed():
        with open(os.path.join(P.ROOT, "src", "cv3_p11.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
        bad = [a_ for a_ in args if any(x in a_ for x in ("epoch", "lr", "batch", "hidden", "drop", "weight", "ratio", "blend", "seed", "thresh", "fold", "-tag", "sub", "base", "hold", "thread"))]
        assert not bad, f"설정·비율·기준을 바꾸는 인자 {bad}"
        assert (N11.NN, N11.TAG, N11.RULE_COMMIT, N11.P8_MEAN_M, N11.SCREEN_THR, N11.ST_TAG, N11.CB_TAG, N11.TORCH_VER, N11.REP_SEED) == \
               ({"hidden": (256, 256, 128), "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4, "batch": 2048, "max_epochs": 60, "patience": 6, "clip_z": 10.0,
                 "std_floor": 1e-12, "holdout_days": 61, "threads": 8, "interop": 1}, "E4csF1G2nn", "aef34b6", 129.459, -300_000.0, "E4csF1G2ds", "E4csF1G2cb", "2.15.0", 2024), "고정값"
        assert N11.STAGE2_CELLS == [("S2", "fold3"), ("S1", "fold2"), ("S2", "fold2")], "2단계 칸"
        with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            text = fh.read()
        assert all(x in text for x in (N11.RULE_KEY, N11.RULE_KEY2, N11.ARCH_TEXT, N11.TRAIN_TEXT, N11.STAGE_TEXT, N11.DET_TEXT, N11.SCREEN_TEXT, N11.STAGE2_TEXT)), "CLAUDE.md [P11] 문구"
        top = [x.name for n in tree.body if isinstance(n, ast.Import) for x in n.names] + [n.module or "" for n in tree.body if isinstance(n, ast.ImportFrom)]
        assert "torch" not in [m.split(".")[0] for m in top], "torch를 모듈 맨 위에서 불러옴 (함수 안에서만)"
        bad = []
        for n in ast.walk(tree):
            mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            bad += [m for m in mods if m.split(".")[0] in ("catboost", "xgboost", "http", "urllib", "socket", "requests", "ssl")]
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and "smp.csv" in n.value:
                bad.append(n.value)
        assert not bad, f"금지 import·경로 {bad}"
        for name in ("pipeline.py", "train_final.py", "cv3.py", "run_all.py", "cv3_seedsets.py", "check_availability.py", "validators.py", "cv3_p3.py", "cv3_p8.py",
                     "make_p8_submission.py", "make_p3_submission.py", "cv3_p9.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                t2 = ast.parse(fh.read())
            for n in ast.walk(t2):
                mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                assert "cv3_p11" not in [m.split(".")[0] for m in mods] and "torch" not in [m.split(".")[0] for m in mods], f"{name}가 cv3_p11·torch를 불러옴"
        return passed("구조·학습 설정·홀드아웃·스레드·문턱 −0.3M·기준 P8(129.459M)·2단계 칸·torch 2.15.0 고정, 바꾸는 인자 없음, CLAUDE.md 문구(사전 승인 포함)와 같음, "
                      "torch는 함수 안에서만, 공통 경로가 cv3_p11·torch를 불러오지 않음, catboost·네트워크·평가 SMP 없음")
    record("P11: 고정값·인자 없음·경로 불변", "통과", fixed)


# ---------------------------------------------------------------- [P12] B 운량 지연 5열 (합성 값, 학습 없음)
def p12_tests(train_src: dict) -> None:
    import ast
    import cv3_p12 as B
    import cv3_p3 as C3_
    H = pd.Timedelta(hours=1)
    ts = pd.date_range("2024-03-01 01:00", "2024-03-03 00:00", freq="h", tz="Asia/Seoul").as_unit("us")   # 대상일 3/1·3/2
    hole = pd.Timestamp("2024-03-02 10:00", tz="Asia/Seoul")
    parts = [pd.DataFrame({"wb_station": st, "round": r, "ts": ts, "wb_cloud": base + np.arange(len(ts)) + off})
             for st, base in (("WB_A", 0.0), ("WB_B", 1000.0)) for r, off in ((17, 0.0), (10, 0.5))]
    f = pd.concat(parts, ignore_index=True)
    f = f[~((f["round"] == 17) & (f.wb_station == "WB_A") & (f.ts == hole))].reset_index(drop=True)   # round 17 빈칸 (round 10은 있음)
    t17, t10 = B.round_table(f, 17), B.round_table(f, 10)
    pos = {t: i for i, t in enumerate(ts)}

    def lag_rule():
        q = pd.Series(ts[24:])                                  # 대상일 3/2의 01:00 … 3/3 00:00
        v = B.lag_values(np.array(["WB_A"] * len(q)), q, t17)
        n_nan_time = n_hole = 0
        for k in B.LAGS:
            col = v[f"wb_cloud_lag{k}"]
            for j, t in enumerate(q):
                h = 24 if t.hour == 0 else t.hour
                src = t - k * H
                if h <= k:
                    assert np.isnan(col[j]), f"lag{k} {t}: 전날 대상일인데 값이 있음"
                    n_nan_time += 1
                elif src == hole:
                    assert np.isnan(col[j]), f"lag{k} {t}: round 17 빈칸을 채움"
                    n_hole += 1
                else:
                    assert col[j] == float(pos[src]), f"lag{k} {t}: {col[j]} ≠ {pos[src]}"
        vb = B.lag_values(np.array(["WB_B", "WB_Z"]), pd.Series([ts[36], ts[36]]), t17)
        assert vb["wb_cloud_lag1"][0] == 1000.0 + 35 and np.isnan(vb["wb_cloud_lag1"][1]), "다른 관측소·없는 관측소"
        try:
            B.round_table(pd.concat([f, f[f["round"] == 17].iloc[:1]]), 17)
        except AssertionError:
            pass
        else:
            return "다름", "(관측소, ts) 중복을 통과시킴"
        return passed(f"같은 관측소·같은 대상일·round 17 값만, 대상일 밖 NaN {n_nan_time}칸(h ≤ k), round 17 빈칸 NaN {n_hole}칸(round 10 있어도 안 채움), "
                      "없는 관측소 NaN, 중복이면 멈춤")
    record("P12: 지연 열 값·대상일 경계·채우지 않음", "통과", lag_rule)

    def attach_check():
        sites = pd.DataFrame({"site_id": ["PV1", "PV2"], "wb_station": ["WB_A", "WB_B"]})
        base = pd.DataFrame({"site_id": np.repeat(["PV1", "PV2"], 24), "ts": np.tile(ts[24:], 2), "x": 0.0})
        FR = {17: base.copy(), 10: base.copy()}
        src = B.attach_lag(FR, t17, sites)
        assert src == {c: -420 for c in B.LAG_FEATS} and list(FR[17].columns[-5:]) == B.LAG_FEATS and "wb_cloud_lag1" not in FR[10], "원천 시각·열 순서·round 10 프레임"
        stt = B.check_lag(FR[17], sites, t17, t10, "시험")
        assert stt["wb_cloud_lag1"]["r10_only"] == 1 and stt["wb_cloud_lag1"]["nan_time"] == 2 and stt["wb_cloud_lag5"]["nan_time"] == 10, f"집계 {stt['wb_cloud_lag1']}"
        bad = {17: FR[17].copy(), 10: FR[10]}
        r = bad[17].index[(bad[17].site_id == "PV1") & (bad[17].ts == hole + H)][0]
        bad[17].loc[r, "wb_cloud_lag1"] = float(pos[hole]) + 0.5        # round 10 값으로 채운 경우
        for fr_, why in ((bad, "round 10으로 채운 칸"),):
            try:
                B.check_lag(fr_[17], sites, t17, t10, "시험")
            except AssertionError:
                continue
            return "다름", f"{why}을 통과시킴"
        try:
            B.attach_lag(FR, t17, sites)
        except AssertionError:
            pass
        else:
            return "다름", "두 번 붙이기를 통과시킴"
        return passed("FR[17]에만 뒤에 5열, 원천 시각 −420(round 17 발행), 다른 방법(키 병합) 재계산과 값·NaN 같음, round 10 값이 들어간 칸·두 번 붙이기는 멈춤")
    record("P12: 붙이기·다른 방법 재계산·원천 시각", "통과", attach_check)

    def leak_reg():
        base = {"src": {"both": {"x": -420}}}
        kinds = {c: B.LAG_KIND for c in B.LAG_FEATS}
        leak = lambda src, kd: P.check_no_leak(B.LAG_FEATS, {**E4, "extra_src": src, "extra_kind": kd}, base, where="selftest")
        leak({c: -420 for c in B.LAG_FEATS}, kinds)
        for src, kd, why in (({c: -419 for c in B.LAG_FEATS}, kinds, "원천 −419"), ({}, kinds, "원천 미등록"),
                             ({c: -420 for c in B.LAG_FEATS}, {}, "종류 미등록"), ({c: -420 for c in B.LAG_FEATS}, {c: ("observed_weather",) for c in B.LAG_FEATS}, "종류 실측")):
            try:
                leak(src, kd)
            except AssertionError:
                continue
            return "다름", f"{why}을 통과시킴"
        cfg = B.cfg_plan_b()
        assert all(cfg["extra_src"][c] == -420 and cfg["extra_kind"][c] == ("forecast_B",) for c in B.LAG_FEATS) and B.LAG_SRC == LC.issue_minutes(17), "cfg 등록"
        assert not LC.kind_problems(B.LAG_FEATS, kinds), "forecast_B 허용"
        return passed("원천 −420·forecast_B 통과, −419·원천 미등록·종류 미등록·실측 종류는 누출 검사 실패, G2b cfg 등록 = −420·forecast_B")
    record("P12: 누출 등록 (원천 −420·forecast_B)", "통과", leak_reg)

    def feats():
        fb, f2 = P.feats_for(B.cfg_plan_b()), P.feats_for(C3_.g2_cfg_plan())
        assert len(fb) == 168 and fb[:163] == f2 and fb[163:] == B.LAG_FEATS, f"{len(fb)}"
        assert C3_.feats_sha(fb) == B.FEATS_SHA_B and C3_.feats_sha(f2) == C3_.FEATS_SHA, "해시"
        B.check_feats_b(B.cfg_plan_b(), C3_.g2_cfg_plan())
        try:
            B.lag_cfg(B.cfg_plan_b(), {c: -420 for c in B.LAG_FEATS})
        except ValueError:
            return passed(f"168열 = G2 163열(해시 그대로) + 지연 5열, 해시 {B.FEATS_SHA_B[:16]}…, 두 번 더하면 멈춤")
        return "다름", "지연 열을 두 번 더한 cfg를 통과시킴"
    record("P12: 168열 해시·G2 불변", "통과", feats)

    def gate():
        assert B.screen_pass(-500_001.0) and not B.screen_pass(-500_000.0) and not B.screen_pass(-499_999.0) and not B.screen_pass(0.0), "문턱"
        g = np.random.default_rng(5)
        S, C = g.uniform(0, 100, 30), g.uniform(0, 100, 30)
        assert np.allclose(C3_.blend(S, C), 0.5 * S + 0.5 * C, rtol=0, atol=1e-12), "50:50"
        return passed("두 칸 평균 −500,001원 통과, −500,000원 이상 불통과, 2단계 결합 0.5·0.5")
    record("P12: 1단계 문턱 경계·결합", "통과", gate)

    def fixed():
        with open(os.path.join(P.ROOT, "src", "cv3_p12.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
        bad = [a_ for a_ in args if any(x in a_ for x in ("lag", "ratio", "blend", "seed", "thresh", "fold", "-tag", "sub", "base", "round", "cell"))]
        assert not bad, f"설정·비율·기준을 바꾸는 인자 {bad}"
        assert (B.LAGS, B.LAG_FEATS, B.LAG_KIND, B.LAG_SRC, B.N_B, B.SCREEN_THR, B.RULE_COMMIT, B.P8_MEAN_M, B.G2B_TAG, B.STB_TAG, B.CBB_TAG, B.ST_TAG, B.CB_TAG) == \
               ((1, 2, 3, 4, 5), [f"wb_cloud_lag{k}" for k in range(1, 6)], ("forecast_B",), -420, 168, -500_000.0, "95e594d", 129.459,
                "E4csF1G2b", "E4csF1G2dsb", "E4csF1G2cbb", "E4csF1G2ds", "E4csF1G2cb"), "고정값"
        assert B.SCREEN_CELLS == [("S1", "fold2"), ("S1", "fold3")] and B.STAGE2_CELLS == [("S1", "fold2"), ("S2", "fold2"), ("S1", "fold3"), ("S2", "fold3")], "칸"
        with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            text = fh.read()
        assert all(x in text for x in (B.RULE_KEY, B.RULE_KEY2, B.LAG_TEXT, B.FILL_TEXT, B.SRC_TEXT, B.SCREEN_TEXT, B.BLEND_TEXT, B.STAGE2_TEXT, B.FEATS_SHA_B)), "CLAUDE.md [P12] 문구"
        bad = []
        for n in ast.walk(tree):
            mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            bad += [m for m in mods if m.split(".")[0] in ("catboost", "xgboost", "torch", "http", "urllib", "socket", "requests", "ssl")]
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and "smp.csv" in n.value:
                bad.append(n.value)
        assert not bad, f"금지 import·경로 {bad}"
        for name in ("pipeline.py", "train_final.py", "cv3.py", "run_all.py", "cv3_seedsets.py", "check_availability.py", "validators.py", "cv3_p3.py", "cv3_p8.py",
                     "make_p8_submission.py", "make_p3_submission.py", "cv3_p9.py", "cv3_p11.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                t2 = ast.parse(fh.read())
            for n in ast.walk(t2):
                mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                assert "cv3_p12" not in [m.split(".")[0] for m in mods], f"{name}가 cv3_p12를 불러옴"
        return passed("지연 1~5·원천 −420·forecast_B·168열·문턱 −0.5M·태그·칸 고정, 바꾸는 인자 없음, CLAUDE.md 문구(사전 승인·168열 해시 포함)와 같음, "
                      "공통 경로가 cv3_p12를 불러오지 않음, catboost·torch·네트워크·평가 SMP 없음")
    record("P12: 고정값·인자 없음·경로 불변", "통과", fixed)


# ---------------------------------------------------------------- [P13] 학습량 (합성 값, 대회 데이터 학습 없음)
def p13_tests(train_src: dict) -> None:
    import ast
    import cv3_p13 as N
    smp = P.load_smp_train()
    cfg = {**E4, "target": "cs"}
    F, gen, start, end = p3_frames(train_src, cfg)
    ts = F[17].ts
    tr_mask = (ts < start).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    real = P.fit

    def lgb_cut():
        p_full, p_ref, m, feats, _ = N.train_two("lgb", {**cfg, "n_rounds": 30}, F, PR, tr_mask, smp, 7, total=30, ref=10)
        a30 = P.train_predict({**cfg, "n_rounds": 30, "params": {"seed": 7}}, F, PR, tr_mask, smp)
        a10 = P.train_predict({**cfg, "n_rounds": 10, "params": {"seed": 7}}, F, PR, tr_mask, smp)
        assert P.fit is real and m.current_iteration() == 30, "fit 복귀·반복 수"
        assert np.array_equal(p_full, a30) and np.array_equal(p_ref, a10), f"절단 예측 ≠ 짧게 학습: {np.abs(p_ref - a10).max():.3e}"
        assert not np.array_equal(p_full, p_ref), "끝·절단 시점이 같음"
        try:
            N.train_two("lgb", {**cfg, "n_rounds": 30}, F, PR, tr_mask, smp, 7, total=40, ref=10)
        except ValueError:
            pass
        else:
            return "다름", "cfg 라운드와 다른 값을 통과시킴"
        assert P.fit is real, "예외 뒤 fit 복귀"
        return passed("LightGBM 한 번 학습(30) → 끝 시점 = 30라운드 학습, 10라운드 절단 = 10라운드 학습(바이트 같음), cfg 라운드가 다르면 멈춤, fit 복귀")
    record("P13: 절단 예측 = 짧게 학습 (LightGBM)", "통과", lgb_cut)

    def cb_cut():
        import cv3_p3 as C3_
        p_full, p_ref, m, feats, _ = N.train_two("cb", cfg, F, PR, tr_mask, smp, 7, total=20, ref=10)
        b10 = C3_.train_predict_cb(cfg, F, PR, tr_mask, smp, 7, fit_fn=lambda X, y, w, sd: N.cb_fit_m(X, y, w, sd, iterations=10))[0]
        assert P.fit is real and m.tree_count_ == 20, "fit 복귀·나무 수"
        assert np.abs(p_ref - b10).max() <= N.TRUNC_TOL, f"절단 예측 ≠ 짧게 학습: {np.abs(p_ref - b10).max():.3e}"
        assert not np.array_equal(p_full, p_ref), "끝·절단 시점이 같음"
        bad = C3_.resolved_problems(C3_.model_params(m), {**C3_.CB_RESOLVED, "iterations": 20, "random_seed": 7})
        assert not bad, f"CatBoost 설정 {bad}"
        return passed(f"CatBoost 한 번 학습(20) → 10회 절단 = 10회 학습(최대 차이 {np.abs(p_ref - b10).max():.1e}), 반복 수 말고는 P3 설정(기본값 포함), fit 복귀")
    record("P13: 절단 예측 = 짧게 학습 (CatBoost)", "통과", cb_cut)

    def gate():
        rows = []
        for s_, f_, d in (("S1", "fold2", -0.5), ("S1", "fold3", -0.3), ("S2", "fold2", -0.4), ("S2", "fold3", -0.2)):
            rows += [{"experiment": f"cv3p8:P8:{s_}:{f_}", "change": "", "val_W": 100e6}, {"experiment": f"cv3p13:P13:{s_}:{f_}", "change": "", "val_W": 100e6 + d * 1e6}]
        memo = "… 판정 v2 fold2·3 → 차이 없음(유지), 최종 차이 없음(유지). A -0.350M, 가드 위반 없음. ΔW …"
        lg = pd.DataFrame(rows + [{"experiment": N.MEMO, "change": memo, "val_W": "NA"}])
        ok1, t1 = N.gate_from_log(lg, remaining=11)
        ok2, _ = N.gate_from_log(lg, remaining=5)                          # 5~6회 → −0.6M
        ok3, _ = N.gate_from_log(lg.assign(change=lg.change.str.replace("가드 위반 없음", "가드 위반 fold2")), remaining=11)
        ok4, _ = N.gate_from_log(lg[lg.experiment != N.MEMO], remaining=11)
        assert ok1 and "A -0.350M" in t1 and not ok2 and not ok3 and not ok4, f"{ok1} {ok2} {ok3} {ok4} {t1}"
        return passed("A = 로그 4칸 (P13 − P8) 평균 −0.350M: 11회 남음(−0.3M) 충족, 5회 남음(−0.6M) 불충족, 가드 위반·memo 없음이면 불충족")
    record("P13: 생성 조건 계산", "통과", gate)

    def tools():
        import make_dg_submission as MD
        import diag_fx_gap as DF
        import check_fx_sub as CF
        assert ("cs", "F1", "G2", "P13") in MD.DG_SRC_BLEND and MD.DG_SRC_BLEND[("cs", "F1", "G2", "P13")]["s_row"] == "cv3p13:P13:{}:fold3", "DG 표"
        p = DF.PRESETS["P13"]
        assert p["p13"] and p["cand_sub"] == "e4csfxgrdcm5_mirror_dg" and p["base_sub"] == "e4csfxgrdc5_mirror_dg" and p["base_log"] == "cv3p8:P8:{}:fold3", "차이 크기 preset"
        assert CF.PRESETS["P13"] == ("[P13-SUB]", "e4csfxgrdc5_mirror_dg", 60072.5, True) and CF.REPRO_KEY["P13"][0] == "make_p13_submission", "점검 preset"
        assert CF.P13_TEACHER_SHA256.startswith("90AA9C07") and CF.P13_COMP_SHA256.startswith("CE8A2F44"), "입력 해시"
        return passed("make_dg_submission DG 표·diag_fx_gap preset(P13+DG vs P8+DG)·check_fx_sub preset(60,072.5 MWh, 교사 OOF·구성 해시)에 P13 한 줄씩")
    record("P13: 공통 도구 항목", "통과", tools)

    def repro_p13():
        import subprocess
        import run_all as RA
        assert RA.EXPECTED[("P13", "forecast")][0] == "277A03E716A3CC663C9E5736FE9FA23F991D3689256B73B6A97003AFC843801B", "P13 해시"
        assert RA.EXPECTED[("P13DG", "forecast")][0] == "24B90D986432B3538CFCB04598458E48ACA73C15E9D849FFBC710CB0D2AB1FA2", "P13+DG 해시"
        assert (RA.P13_NAME, RA.P13_DG_NAME) == ("e4csfxgrdcm5_mirror", "e4csfxgrdcm5_mirror_dg") and RA.P13_NEEDS == ("e4csfxgrdc5_mirror_dg",), "이름"
        with open(os.path.join(P.ROOT, "src", "make_p13_submission.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
        assert "--repro" in args, "make_p13_submission --repro 없음"

        def dry(*opt):
            r = subprocess.run([sys.executable, os.path.join(P.ROOT, "src", "run_all.py"), *opt, "--dry-run"], cwd=P.ROOT, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            return r.returncode, r.stdout
        rc, out = dry("--with-cs", "--with-g2", "--with-p3", "--with-p8", "--with-p13")
        assert rc == 0, f"종료 코드 {rc}"
        p8dg = out.index("src/make_dg_submission.py --src e4csfxgrdc5_mirror --name e4csfxgrdc5_mirror_dg")
        p13 = out.index("src/make_p13_submission.py --repro")
        dg = out.index("src/make_dg_submission.py --src e4csfxgrdcm5_mirror --name e4csfxgrdcm5_mirror_dg")
        assert p8dg < p13 < dg, "단계 순서"
        assert out.count("src/fetch_gfs.py --verify") == 1 and "requirements.txt 20개 = 설치 버전" in out, "GFS 한 번·requirements 확인"
        assert "17) 학습량" in out and "19) 공식 검증기 official_validator (e4csfxgrdcm5_mirror_dg)" in out, "단계 번호"
        assert "make_p13" not in dry("--with-cs", "--with-g2", "--with-p3", "--with-p8")[1], "--with-p13 없이 P13 단계가 들어감"
        assert dry("--with-cs", "--with-g2", "--with-p3", "--with-p8", "--with-p13", "--p8-name", "x")[0] != 0, "P8 이름이 기본값이 아닌데 멈추지 않음"
        return passed("기대 해시 4개(P13·P13+DG), --with-p13이 P8 뒤 17~19단계로 P13을 만들고 GFS는 한 번·requirements 확인, 없으면 P13 단계 없음, "
                      "P8 이름이 다르면 멈춤, make_p13_submission에 --repro")
    record("P13 재현: run_all --with-p13", "통과", repro_p13)

    def fixed():
        for fname in ("cv3_p13.py", "make_p13_submission.py"):
            with open(os.path.join(P.ROOT, "src", fname), encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
            bad = [a_ for a_ in args if any(x in a_ for x in ("round", "iter", "ratio", "blend", "seed", "thresh", "fold", "-tag", "base", "name", "cell"))]
            assert not bad, f"{fname}: 설정·비율·기준을 바꾸는 인자 {bad}"
            mods = []
            for n in ast.walk(tree):
                mods += [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and "smp.csv" in n.value and "train" not in n.value:
                    mods.append(n.value)
            assert not [m for m in mods if m.split(".")[0] in ("xgboost", "torch", "http", "urllib", "socket", "requests", "ssl") or "smp.csv" in m], f"{fname}: 금지 import·경로"
        assert (N.LGB_ROUNDS, N.LGB_REF, N.CB_ITERS, N.CB_REF, N.TRUNC_TOL, N.RULE_COMMIT, N.P8_MEAN_M, N.STM_TAG, N.CBM_TAG, N.ST_TAG, N.CB_TAG) == \
               (1800, 600, 2400, 1200, 1e-6, "5fd3540", 129.459, "E4csF1G2dsm", "E4csF1G2cbm", "E4csF1G2ds", "E4csF1G2cb"), "고정값"
        assert N.CELLS == [("S1", "fold2"), ("S2", "fold2"), ("S1", "fold3"), ("S2", "fold3")] and P.N_ROUNDS == 600, "칸·기본 라운드"
        with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            text = fh.read()
        assert all(x in text for x in (N.RULE_KEY, N.CHANGE_TEXT, N.BLEND_TEXT, N.TRUNC_TEXT, N.SUB_APPROVAL)), "CLAUDE.md [P13] 문구"
        for name in ("pipeline.py", "train_final.py", "cv3.py", "run_all.py", "cv3_seedsets.py", "check_availability.py", "validators.py", "cv3_p3.py", "cv3_p8.py",
                     "make_p8_submission.py", "make_p3_submission.py", "cv3_p12.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                t2 = ast.parse(fh.read())
            for n in ast.walk(t2):
                mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                assert not {"cv3_p13", "make_p13_submission"} & {m.split(".")[0] for m in mods}, f"{name}가 P13 모듈을 불러옴"
        return passed("1800·600·2400·1200·허용 1e-6·태그·칸 고정, 라운드·비율·이름을 바꾸는 인자 없음, CLAUDE.md 문구(제출 사전 승인 포함)와 같음, "
                      "공통 경로가 P13 모듈을 불러오지 않음, xgboost·torch·네트워크·평가 SMP 없음")
    record("P13: 고정값·인자 없음·경로 불변", "통과", fixed)


def p14_tests(train_src: dict) -> None:
    import ast
    import cv3_p14 as N
    import cv3_p3 as C3_
    smp = P.load_smp_train()
    cfg = {**E4, "target": "cs"}
    F, gen, start, end = p3_frames(train_src, cfg)
    ts = F[17].ts
    tr_mask = (ts < start).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    real = P.fit

    def lgb_lr():
        p1, m, feats, _ = N.train_one("lgb", {**cfg, "n_rounds": 30}, F, PR, tr_mask, smp, 7, total=30, lr=0.03)
        p2, _, _, _ = N.train_one("lgb", {**cfg, "n_rounds": 30}, F, PR, tr_mask, smp, 7, total=30, lr=0.03)
        a03 = P.train_predict({**cfg, "n_rounds": 30, "params": {"seed": 7, "learning_rate": 0.03}}, F, PR, tr_mask, smp)
        a06 = P.train_predict({**cfg, "n_rounds": 30, "params": {"seed": 7}}, F, PR, tr_mask, smp)
        assert P.fit is real and P.LGB_PARAMS["learning_rate"] == 0.06, "fit 복귀·기본 학습률"
        assert np.array_equal(p1, a03) and N.arr_sha(p1) == N.arr_sha(p2), "학습률 0.03 경로 ≠ 직접 학습, 또는 같은 시드 2회가 다름"
        assert not np.array_equal(p1, a06), "학습률 0.03과 0.06 예측이 같음 (덮어쓰기 안 됨)"
        assert m.params["learning_rate"] == 0.03 and not N.lgb_problems(m, 7, 0.03, 30), f"설정 {N.lgb_problems(m, 7, 0.03, 30)}"
        assert N.lgb_problems(m, 7, 0.06, 30) and N.lgb_problems(m, 7, 0.03, 40) and N.lgb_problems(m, 8, 0.03, 30), "다른 학습률·나무 수·시드를 통과시킴"
        try:
            N.train_one("lgb", {**cfg, "n_rounds": 30}, F, PR, tr_mask, smp, 7, total=40, lr=0.03)
        except ValueError:
            pass
        else:
            return "다름", "cfg 라운드와 다른 값을 통과시킴"
        assert P.fit is real, "예외 뒤 fit 복귀"
        return passed("LightGBM 학습률 0.03 덮어쓰기 = 직접 학습(바이트 같음), 0.06과 다름, 같은 시드 2회 값 해시 같음, Booster 설정 = LGB_PARAMS(학습률·시드만 다름), "
                      "다른 학습률·나무 수·시드는 설정 확인 실패, 기본 학습률 0.06 그대로, fit 복귀")
    record("P14: 학생 학습률 덮어쓰기·설정 확인·결정성 (LightGBM)", "통과", lgb_lr)

    def cb_lr():
        p1, m, feats, _ = N.train_one("cb", cfg, F, PR, tr_mask, smp, 7, total=20, lr=0.03)
        p2, _, _, _ = N.train_one("cb", cfg, F, PR, tr_mask, smp, 7, total=20, lr=0.03)
        b03 = C3_.train_predict_cb(cfg, F, PR, tr_mask, smp, 7, fit_fn=lambda X, y, w, sd: N.cb_fit_mm(X, y, w, sd, iterations=20, lr=0.03))[0]
        b06 = C3_.train_predict_cb(cfg, F, PR, tr_mask, smp, 7, fit_fn=lambda X, y, w, sd: N.cb_fit_mm(X, y, w, sd, iterations=20, lr=0.06))[0]
        assert P.fit is real and C3_.CB_PARAMS["learning_rate"] == 0.06 and C3_.CB_PARAMS["iterations"] == 1200, "fit 복귀·기본 설정"
        assert np.abs(p1 - b03).max() <= 1e-6 and N.arr_sha(p1) == N.arr_sha(p2), "학습률 0.03 경로 ≠ 직접 학습, 또는 같은 시드 2회가 다름"
        assert np.abs(p1 - b06).max() > 1e-6, "학습률 0.03과 0.06 예측이 같음"
        bad = C3_.resolved_problems(C3_.model_params(m), {**C3_.CB_RESOLVED, "iterations": 20, "learning_rate": 0.03, "random_seed": 7})
        assert not bad and m.tree_count_ == 20, f"CatBoost 설정 {bad}"
        assert C3_.resolved_problems(C3_.model_params(m), {**C3_.CB_RESOLVED, "iterations": 20, "random_seed": 7}), "학습률 0.06 기준을 통과시킴"
        return passed("CatBoost 학습률 0.03·반복 수 덮어쓰기 = 직접 학습, 0.06과 다름, 같은 시드 2회 값 해시 같음, 실제 설정 = P3(학습률·반복·시드만 다름), "
                      "CB_PARAMS 그대로, fit 복귀")
    record("P14: CatBoost 학습률 덮어쓰기·설정 확인·결정성", "통과", cb_lr)

    def gate():
        rows = []
        for s_, f_, d in (("S1", "fold2", -0.5), ("S1", "fold3", -0.3), ("S2", "fold2", -0.4), ("S2", "fold3", -0.2)):
            rows += [{"experiment": f"cv3p13:P13:{s_}:{f_}", "change": "", "val_W": 100e6}, {"experiment": f"cv3p14:P14:{s_}:{f_}", "change": "", "val_W": 100e6 + d * 1e6}]
        memo = "… 판정 v2 fold2·3 → 차이 없음(유지), 최종 차이 없음(유지). A -0.350M, 가드 위반 없음. ΔW …"
        lg = pd.DataFrame(rows + [{"experiment": N.MEMO, "change": memo, "val_W": "NA"}])
        ok1, t1 = N.gate_from_log(lg, remaining=10)
        ok2, _ = N.gate_from_log(lg, remaining=5)                          # 5~6회 → −0.6M
        ok3, _ = N.gate_from_log(lg.assign(change=lg.change.str.replace("가드 위반 없음", "가드 위반 fold2")), remaining=10)
        ok4, _ = N.gate_from_log(lg[lg.experiment != N.MEMO], remaining=10)
        assert ok1 and "A -0.350M" in t1 and "P14 − P13" in t1 and not ok2 and not ok3 and not ok4, f"{ok1} {ok2} {ok3} {ok4} {t1}"
        return passed("A = 로그 4칸 (P14 − P13) 평균 −0.350M: 10회 남음(−0.3M) 충족, 5회 남음(−0.6M) 불충족, 가드 위반·memo 없음이면 불충족")
    record("P14: 생성 조건 계산", "통과", gate)

    def tools():
        import make_dg_submission as MD
        import diag_fx_gap as DF
        import check_fx_sub as CF
        assert MD.DG_SRC_BLEND[("cs", "F1", "G2", "P14")]["s_row"] == "cv3p14:P14:{}:fold3", "DG 표"
        p = DF.PRESETS["P14"]
        assert p["p14"] and p["cand_sub"] == "e4csfxgrdcmm5_mirror_dg" and p["base_sub"] == "e4csfxgrdcm5_mirror_dg" and p["base_log"] == "cv3p13:P13:{}:fold3", "차이 크기 preset"
        assert DF.P13DG_SHA_PREFIX == "24B90D986432B353", "P13+DG 해시"
        assert CF.PRESETS["P14"] == ("[P14-SUB]", "e4csfxgrdcm5_mirror_dg", 60042.9, True) and CF.REPRO_KEY["P14"][0] == "make_p14_submission", "점검 preset"
        return passed("make_dg_submission DG 표·diag_fx_gap preset(P14+DG vs P13+DG, 기준 해시 24B90D98…)·check_fx_sub preset(60,042.9 MWh)에 P14 한 줄씩")
    record("P14: 공통 도구 항목", "통과", tools)

    def fixed():
        for fname in ("cv3_p14.py", "make_p14_submission.py"):
            with open(os.path.join(P.ROOT, "src", fname), encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
            bad = [a_ for a_ in args if any(x in a_ for x in ("round", "iter", "ratio", "blend", "seed", "thresh", "fold", "-tag", "base", "name", "cell", "lr", "rate"))]
            assert not bad, f"{fname}: 설정·비율·기준을 바꾸는 인자 {bad}"
            mods = []
            for n in ast.walk(tree):
                mods += [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and "smp.csv" in n.value and "train" not in n.value:
                    mods.append(n.value)
            assert not [m for m in mods if m.split(".")[0] in ("xgboost", "torch", "http", "urllib", "socket", "requests", "ssl") or "smp.csv" in m], f"{fname}: 금지 import·경로"
        assert (N.BASE_LR, N.LGB_LR, N.LGB_ROUNDS, N.CB_LR, N.CB_ITERS, N.RULE_COMMIT, N.P13_MEAN_M, N.STMM_TAG, N.CBMM_TAG, N.STM_TAG, N.CBM_TAG, N.DET_CELL, N.DET_SEED) == \
               (0.06, 0.03, 3600, 0.03, 4800, "3d8b1b0", 128.834, "E4csF1G2dsmm", "E4csF1G2cbmm", "E4csF1G2dsm", "E4csF1G2cbm", ("S1", "fold2"), 2024), "고정값"
        assert N.CELLS == [("S1", "fold2"), ("S2", "fold2"), ("S1", "fold3"), ("S2", "fold3")] and P.N_ROUNDS == 600 and P.LGB_PARAMS["learning_rate"] == 0.06, "칸·기본값"
        with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            text = fh.read()
        assert all(x in text for x in (N.RULE_KEY, N.CHANGE_TEXT, N.BLEND_TEXT, N.SETTING_TEXT, N.DET_TEXT, N.SUB_APPROVAL)), "CLAUDE.md [P14] 문구"
        for name in ("pipeline.py", "train_final.py", "cv3.py", "run_all.py", "cv3_seedsets.py", "check_availability.py", "validators.py", "cv3_p3.py", "cv3_p8.py",
                     "make_p8_submission.py", "make_p3_submission.py", "cv3_p12.py", "cv3_p13.py", "make_p13_submission.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                t2 = ast.parse(fh.read())
            for n in ast.walk(t2):
                mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                assert not {"cv3_p14", "make_p14_submission"} & {m.split(".")[0] for m in mods}, f"{name}가 P14 모듈을 불러옴"
        return passed("학습률 0.06 → 0.03·3600·4800·태그·칸·결정성 칸 고정, 학습률·라운드·비율·이름을 바꾸는 인자 없음, CLAUDE.md 문구(제출 사전 승인 포함)와 같음, "
                      "공통 경로가 P14 모듈을 불러오지 않음, xgboost·torch·네트워크·평가 SMP 없음")
    record("P14: 고정값·인자 없음·경로 불변", "통과", fixed)


def p15_tests(train_src: dict) -> None:
    import ast
    import site_ratio as SR
    import cv3_p15 as N
    import cv3_p13 as N13_
    import cv3_p3 as C3_
    import cv3_p8 as Q8_

    def sr_frame():
        """발전소 A~E(C는 학습 구간 행 없음), 대상일 2024-01-01 ~ 2024-04-30, ts 10·11·12시. 학습 구간 = 2024-03-16 01:00 앞(검증 행 3월은 학습 구간과 같은 월)."""
        rng = np.random.default_rng(11)
        days = pd.date_range("2024-01-01", "2024-04-30", freq="D")
        rows = []
        for sid in ("A", "B", "C", "D", "E"):
            for d0 in days:
                for h in (10, 11, 12):
                    rows.append((sid, pd.Timestamp(d0, tz="Asia/Seoul") + pd.Timedelta(hours=h)))
        d = pd.DataFrame(rows, columns=["site_id", "ts"])
        d["ts"] = d.ts.dt.as_unit("us")
        d["y"] = rng.uniform(0.0, 1.0, len(d))
        d["ghi_cs"] = rng.uniform(100.0, 900.0, len(d))
        d["exclude"] = rng.uniform(size=len(d)) < 0.05
        before = pd.Timestamp("2024-03-16 01:00", tz="Asia/Seoul")
        d = d[~((d.site_id == "C") & (d.ts < before))].reset_index(drop=True)        # C: 학습 구간 행 없음 → 빈 칸
        a12 = (d.site_id == "A") & (d.ts.dt.hour == 12) & (d.ts.dt.month == 2)       # A·12시·2월: 행 6개만 → 행 수 미달
        d = d[~a12 | (d.ts.dt.day <= 6)].reset_index(drop=True)
        d.loc[(d.ts.dt.hour == 11) & (d.ts.dt.month == 3), "y"] = 0.0                # 11시·3월: 전체 비율 0 → 결측 칸
        h10 = d.ts.dt.hour == 10
        d.loc[h10 & (d.site_id == "B"), "y"] *= 9.0                                  # B·10시: 비율이 3을 넘어 3으로 잘림
        d.loc[h10 & d.site_id.isin(["A", "D", "E"]), "y"] *= 0.05
        d["y"] = d.y.clip(0, 1.2)
        return d, before

    def manual(d, use, sid, h, mon):
        x = d[use]
        c = x[(x.site_id == sid) & (x.ts.dt.hour == h) & (pd.DatetimeIndex(SR.target_days(x.ts)).month == mon)]
        g = x[(x.ts.dt.hour == h) & (pd.DatetimeIndex(SR.target_days(x.ts)).month == mon)]
        den = np.maximum(c.ghi_cs / 1000, 0.05)
        gden = np.maximum(g.ghi_cs / 1000, 0.05)
        if len(c) < 10 or gden.sum() <= 0 or g.y.sum() <= 0:
            return 1.0
        return float(np.clip((c.y.sum() / den.sum()) / (g.y.sum() / gden.sum()), 0.0, 3.0))

    def stat_fn():
        d, before = sr_frame()
        sites = ["A", "B", "C", "D", "E"]
        early = (d.ts < before).to_numpy()
        tr = ~d.exclude.to_numpy()
        days = SR.target_days(d.ts)
        bounds = Q8_.block_bounds(days[early], tr[early])
        cell = SR.cell_index(d.site_id, d.ts, sites)
        v, rep = SR.fold_values(cell, d.y.to_numpy(), P.cs_denom(d), early & tr, early, days, bounds, len(sites))
        block = rep["block"]
        assert len(bounds) == 3 and set(np.unique(block[early])) == {0, 1, 2, 3} and (block[~early] == -1).all(), "블록 번호"
        rng = np.random.default_rng(5)
        checked = 0
        for i in rng.choice(np.flatnonzero(early), 60, replace=False).tolist() + rng.choice(np.flatnonzero(~early), 40, replace=False).tolist():
            r = d.iloc[i]
            use = (early & tr & (block != block[i])) if early[i] else (early & tr)
            want = manual(d, use, r.site_id, r.ts.hour, int(pd.DatetimeIndex(SR.target_days(d.ts.iloc[[i]])).month[0]))
            assert abs(v[i] - want) <= 1e-9, f"행 {i} 블록 {block[i]}: {v[i]} ≠ 손 계산 {want}"
            checked += 1
        late = ~early
        mon = pd.DatetimeIndex(days).month.to_numpy()
        assert (v[late & (d.site_id == "C").to_numpy()] == 1.0).all(), "학습 이력 없는 발전소(빈 칸) ≠ 1.0"
        assert (v[late & (mon == 4)] == 1.0).all(), "학습 구간에 없는 월(빈 칸) ≠ 1.0"
        a12 = (d.site_id == "A").to_numpy() & (d.ts.dt.hour == 12).to_numpy() & (mon == 2)
        h11m3 = (d.ts.dt.hour == 11).to_numpy() & (mon == 3)
        b10 = late & (d.site_id == "B").to_numpy() & (d.ts.dt.hour == 10).to_numpy() & (mon == 3)
        assert (v[a12] == 1.0).all(), "행 수 미달 칸 ≠ 1.0"
        assert (v[h11m3] == 1.0).all(), "전체 비율 0 칸 ≠ 1.0"
        assert b10.any() and (v[b10] == 3.0).all() and v.max() <= 3.0 and v.min() >= 0.0, "3으로 자르기"
        assert ((v > 0) & (v < 3) & (v != 1.0)).sum() > 100, "채우지 않은 보통 칸이 너무 적음 (시험 자료 설계 오류)"
        assert rep["full"]["under"] >= 1 and rep["full"]["empty"] > 0 and rep["full"]["hm_bad_nonempty"] >= 1, f"칸 보고 {rep['full']}"
        y2 = d.y.to_numpy().copy()
        y2[~tr] = 1.2                                     # exclude 행 값을 바꿔도 결과가 같아야 한다
        v2, _ = SR.fold_values(cell, y2, P.cs_denom(d), early & tr, early, days, bounds, len(sites))
        assert np.array_equal(v, v2), "exclude 행이 통계에 들어감"
        y3 = d.y.to_numpy().copy()
        bb = int(block[early].max())                      # 마지막 블록(3월 학습 행이 있음)
        inb = early & (block == bb)
        y3[inb] = 0.0                                     # 블록 bb 행의 실적을 바꾸면 블록 bb 행 값은 그대로, 같은 칸의 다른 블록·검증 행은 바뀜
        v3, _ = SR.fold_values(cell, y3, P.cs_denom(d), early & tr, early, days, bounds, len(sites))
        cells_b = np.unique(cell[early & tr & (block == bb)])
        other = early & (block != bb) & np.isin(cell, cells_b)
        late3 = late & (mon == 3)
        assert np.array_equal(v[inb], v3[inb]), "블록 밖 계산이 아님 (자기 블록 실적이 값에 들어감)"
        assert other.any() and not np.array_equal(v[other], v3[other]) and not np.array_equal(v[late3], v3[late3]), "다른 블록·검증 행이 블록 bb 실적을 쓰지 않음"
        ve, rep_e = SR.eval_values(cell[late], cell, d.y.to_numpy(), P.cs_denom(d), early & tr, len(sites))
        assert np.array_equal(ve, v[late]) and rep_e["eval_rows"] == int(late.sum()), "평가 구간 값 = 학습 구간 전체 통계"
        bad = d.y.to_numpy().copy()
        bad[np.flatnonzero(early & tr)[0]] = np.nan
        try:
            SR.fold_values(cell, bad, P.cs_denom(d), early & tr, early, days, bounds, len(sites))
        except ValueError:
            pass
        else:
            return "다름", "통계 행 NaN 이용률을 통과시킴"
        try:
            SR.cell_index(pd.Series(["Z"]), d.ts.iloc[:1].reset_index(drop=True), sites)
        except ValueError:
            pass
        else:
            return "다름", "목록에 없는 발전소를 통과시킴"
        ov = SR.overlap(rep, v, early & tr, d.assign(lat=1.0 + d.index % 3, lon=2.0 + d.index % 5, cap=100.0 + d.index % 7), len(sites))
        assert 0.0 <= ov["one_share_all"] <= 1.0 and set(ov["corr"]) == {"lat", "lon", "cap"}, "겹침 점검"
        return passed(f"블록 b 행 = 블록 b 밖 통계 행만으로 손 계산한 값, 검증 행 = 학습 구간 전체 통계(손 계산 {checked}행 1e-9 이내), "
                      "빈 칸·행 수 미달(6행)·전체 비율 0 → 1.0, 3으로 자르기, exclude 행 제외, 자기 블록 실적 무관, 평가 값 = 전체 통계, NaN·모르는 발전소는 실패")
    record("P15: site_ratio 블록 밖 계산·채움·자르기", "통과", stat_fn)

    def leak():
        g2 = C3_.g2_cfg_plan()
        cfg_t = N.sr_cfg(g2)
        ft = N.check_feats_t(cfg_t, g2)
        assert ft[-1] == SR.COL and len(ft) == 164 and C3_.feats_sha(ft) == N.FEATS_SHA_T, "164열"
        kinds = P.kind_map_for(cfg_t)
        assert not LC.kind_problems([SR.COL], kinds) and LC.kinds_of(kinds[SR.COL]) == ("train_stat",), "종류 등록"
        TR = {"src": train_src}
        P.check_no_leak(ft, cfg_t, TR, None, where="selftest P15")
        N.leak_negative(ft, cfg_t, TR, None)                       # actual_energy로 등록하면 실패해야 통과
        for bad in ({**cfg_t, "extra_src": {**cfg_t["extra_src"], SR.COL: 0}},):
            try:
                P.check_no_leak(ft, bad, TR, None, where="selftest P15 늦은 원천")
            except AssertionError:
                pass
            else:
                return "다름", "원천 시각 대상일 0시(> 전일 17:00)를 통과시킴"
        try:
            N.check_feats_t({**cfg_t, "extra": list(cfg_t["extra"])[:-1] + ["x", SR.COL]}, g2)
        except ValueError:
            pass
        else:
            return "다름", "열 순서가 다른 cfg를 통과시킴"
        return passed("site_ratio 원천 시각 PAST·종류 train_stat 누출 검사 통과, actual_energy·원천 시각 늦음은 실패, 164열 해시 = 규칙 값, 다른 열 구성은 실패")
    record("P15: 누출·종류 등록·164열 해시", "통과", leak)

    smp = P.load_smp_train()
    cfg = {**E4, "target": "cs", "extra": [SR.COL], "extra_src": {SR.COL: SR.SRC}, "extra_kind": {SR.COL: SR.KIND}}
    F, gen, start, end = p3_frames(train_src, cfg)
    ts = F[17].ts
    tr_mask = (ts < start).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    real = P.fit

    def lgb_path():
        p1, m, feats, _, imp = N.train_one("lgb", {**cfg, "n_rounds": 30}, F, PR, tr_mask, smp, 7, total=30)
        p2 = N.train_one("lgb", {**cfg, "n_rounds": 30}, F, PR, tr_mask, smp, 7, total=30)[0]
        a = P.train_predict({**cfg, "n_rounds": 30, "params": {"seed": 7}}, F, PR, tr_mask, smp)
        assert P.fit is real, "fit 복귀"
        assert feats[-1] == SR.COL and np.array_equal(p1, a) and N.arr_sha(p1) == N.arr_sha(p2), "학생t 경로 ≠ 직접 학습, 또는 같은 시드 2회가 다름"
        assert 0.0 <= imp["share"] <= 1.0 and 1 <= imp["rank"] <= imp["n"] == len(feats), f"중요도 {imp}"
        for bad_cfg, tot in (({**cfg, "n_rounds": 30}, 40), ({**cfg, "n_rounds": 30, "extra": []}, 30)):
            try:
                N.train_one("lgb", bad_cfg, F, PR, tr_mask, smp, 7, total=tot)
            except ValueError:
                pass
            else:
                return "다름", "라운드가 다르거나 끝 열이 site_ratio가 아닌 학습을 통과시킴"
            assert P.fit is real, "예외 뒤 fit 복귀"
        return passed("학생t 경로(시드만 덮어씀) = 직접 학습(바이트 같음), 같은 시드 2회 값 해시 같음, 끝 열 site_ratio, 중요도 비중·순위, 라운드 불일치·끝 열 없음은 실패, fit 복귀")
    record("P15: 학생t 학습 경로·설정 확인·결정성 (LightGBM)", "통과", lgb_path)

    def cb_path():
        p1, m, feats, _, imp = N.train_one("cb", cfg, F, PR, tr_mask, smp, 7, total=20)
        p2 = N.train_one("cb", cfg, F, PR, tr_mask, smp, 7, total=20)[0]
        b = C3_.train_predict_cb(cfg, F, PR, tr_mask, smp, 7, fit_fn=lambda X, y, w, sd: N13_.cb_fit_m(X, y, w, sd, iterations=20))[0]
        assert P.fit is real and C3_.CB_PARAMS["iterations"] == 1200 and C3_.CB_PARAMS["learning_rate"] == 0.06, "fit 복귀·기본 설정"
        assert feats[-1] == SR.COL and np.abs(p1 - b).max() <= 1e-6 and N.arr_sha(p1) == N.arr_sha(p2), "CatBoostt 경로 ≠ 직접 학습, 또는 같은 시드 2회가 다름"
        bad = C3_.resolved_problems(C3_.model_params(m), {**C3_.CB_RESOLVED, "iterations": 20, "random_seed": 7})
        assert not bad and m.tree_count_ == 20 and 0.0 <= imp["share"] <= 1.0, f"CatBoost 설정 {bad}"
        return passed("CatBoostt 경로(P3 설정, 반복 수만) = 직접 학습, 같은 시드 2회 값 해시 같음, 실제 설정 = P3, 끝 열 site_ratio, CB_PARAMS 그대로, fit 복귀")
    record("P15: CatBoostt 학습 경로·설정 확인·결정성", "통과", cb_path)

    def gate():
        rows = []
        for s_, f_, dd in (("S1", "fold2", -0.5), ("S1", "fold3", -0.3), ("S2", "fold2", -0.4), ("S2", "fold3", -0.2)):
            rows += [{"experiment": f"cv3p13:P13:{s_}:{f_}", "change": "", "val_W": 100e6}, {"experiment": f"cv3p15:P15:{s_}:{f_}", "change": "", "val_W": 100e6 + dd * 1e6}]
        memo = "… 판정 v2 fold2·3 → 차이 없음(유지), 최종 차이 없음(유지). A -0.350M, 가드 위반 없음. ΔW …"
        lg = pd.DataFrame(rows + [{"experiment": N.MEMO, "change": memo, "val_W": "NA"}])
        ok1, t1 = N.gate_from_log(lg, remaining=10)
        ok2, _ = N.gate_from_log(lg, remaining=5)
        ok3, _ = N.gate_from_log(lg.assign(change=lg.change.str.replace("가드 위반 없음", "가드 위반 fold2")), remaining=10)
        ok4, _ = N.gate_from_log(lg[lg.experiment != N.MEMO], remaining=10)
        assert ok1 and "A -0.350M" in t1 and "P15 − P13" in t1 and not ok2 and not ok3 and not ok4, f"{ok1} {ok2} {ok3} {ok4} {t1}"
        return passed("A = 로그 4칸 (P15 − P13) 평균 −0.350M: 10회 남음(−0.3M) 충족, 5회 남음(−0.6M) 불충족, 가드 위반·memo 없음이면 불충족")
    record("P15: 생성 조건 계산", "통과", gate)

    def tools():
        import make_dg_submission as MD
        import diag_fx_gap as DF
        import check_fx_sub as CF
        assert MD.DG_SRC_BLEND[("cs", "F1", "G2", "P15")]["s_row"] == "cv3p15:P15:{}:fold3", "DG 표"
        p = DF.PRESETS["P15"]
        assert p["p15"] and p["cand_sub"] == "e4csfxgrdcmt5_mirror_dg" and p["base_sub"] == "e4csfxgrdcm5_mirror_dg" and p["base_log"] == "cv3p13:P13:{}:fold3", "차이 크기 preset"
        assert CF.PRESETS["P15"] == ("[P15-SUB]", "e4csfxgrdcm5_mirror_dg", 60042.9, True) and CF.REPRO_KEY["P15"][0] == "make_p15_submission", "점검 preset"
        assert CF.P15_DOC_KEYS["164열 해시"] == N.FEATS_SHA_T and CF.P15_MADE == "e4csfxgrdcmt5_mirror", "점검 문서 항목"
        return passed("make_dg_submission DG 표·diag_fx_gap preset(P15+DG vs P13+DG)·check_fx_sub preset(60,042.9 MWh, 164열 해시)에 P15 한 줄씩")
    record("P15: 공통 도구 항목", "통과", tools)

    def fixed():
        for fname in ("cv3_p15.py", "make_p15_submission.py", "site_ratio.py"):
            with open(os.path.join(P.ROOT, "src", fname), encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
            bad = [a_ for a_ in args if any(x in a_ for x in ("round", "iter", "ratio", "blend", "seed", "thresh", "fold", "-tag", "base", "name", "cell",
                                                              "lr", "rate", "block", "min", "clip", "fill", "month", "hour"))]
            assert not bad, f"{fname}: 설정·비율·기준을 바꾸는 인자 {bad}"
            mods = []
            for n in ast.walk(tree):
                mods += [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and "smp.csv" in n.value and "train" not in n.value:
                    mods.append(n.value)
            assert not [m for m in mods if m.split(".")[0] in ("xgboost", "torch", "http", "urllib", "socket", "requests", "ssl") or "smp.csv" in m], f"{fname}: 금지 import·경로"
            if fname == "site_ratio.py":
                io_ = [n.func.attr if hasattr(n.func, "attr") else getattr(n.func, "id", "") for n in ast.walk(tree) if isinstance(n, ast.Call)]
                assert not [x for x in io_ if x in ("open", "read_parquet", "read_csv", "to_parquet", "to_csv")], "site_ratio.py가 파일을 읽거나 씀"
                assert sorted(m.split(".")[0] for m in mods) == sorted(["__future__", "hashlib", "numpy", "pandas", "leakcheck"]), f"site_ratio.py import {mods}"
        g2 = P.feats_for(C3_.g2_cfg_plan())
        assert (N.LGB_ROUNDS, N.CB_ITERS, N.LR, N.N_T, N.RULE_COMMIT, N.P13_MEAN_M, N.STT_TAG, N.CBT_TAG, N.STM_TAG, N.CBM_TAG, N.DET_CELL, N.DET_SEED) == \
               (1800, 2400, 0.06, 164, "ac2aa6e", 128.834, "E4csF1G2dst", "E4csF1G2cbt", "E4csF1G2dsm", "E4csF1G2cbm", ("S1", "fold2"), 2024), "고정값"
        assert N.FEATS_SHA_T == C3_.feats_sha(g2 + [SR.COL]) == "b657efa22d56c0cea1478bda4c589c818b4987390803078da1cce6d424e4a54f", "164열 해시"
        assert (SR.COL, SR.MIN_ROWS, SR.LO, SR.HI, SR.FILL, SR.N_HM, SR.SRC, SR.KIND) == ("site_ratio", 10, 0.0, 3.0, 1.0, 288, LC.PAST, ("train_stat",)), "site_ratio 고정값"
        assert N.CELLS == [("S1", "fold2"), ("S2", "fold2"), ("S1", "fold3"), ("S2", "fold3")] and P.N_ROUNDS == 600 and P.LGB_PARAMS["learning_rate"] == 0.06, "칸·기본값"
        with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            text = fh.read()
        assert all(x in text for x in N.RULE_TEXTS), "CLAUDE.md [P15] 문구"
        for name in ("pipeline.py", "train_final.py", "cv3.py", "run_all.py", "cv3_seedsets.py", "check_availability.py", "validators.py", "cv3_p3.py", "cv3_p8.py",
                     "make_p8_submission.py", "make_p3_submission.py", "cv3_p12.py", "cv3_p13.py", "make_p13_submission.py", "cv3_p14.py", "make_p14_submission.py", "leakcheck.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                t2 = ast.parse(fh.read())
            for n in ast.walk(t2):
                mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                assert not {"cv3_p15", "make_p15_submission", "site_ratio"} & {m.split(".")[0] for m in mods}, f"{name}가 P15 모듈을 불러옴"
        return passed("1800·2400·학습률 0.06·164열 해시·site_ratio 규칙값(10행·0~3·1.0·PAST·train_stat)·태그·칸 고정, 규칙을 바꾸는 인자 없음, CLAUDE.md 문구(제출 사전 승인 포함)와 같음, "
                      "site_ratio.py는 파일 입출력 없음, 공통 경로가 P15 모듈을 불러오지 않음, xgboost·torch·네트워크·평가 SMP 없음")
    record("P15: 고정값·인자 없음·경로 불변", "통과", fixed)


def p16_tests(train_src: dict) -> None:
    import ast, tempfile
    import cv3_p16 as N
    import cv3_p3 as C3_

    def mix_fn():
        rng = np.random.default_rng(16)
        n = 400
        d = pd.DataFrame({"site_id": "PV1", "ts": pd.date_range("2024-01-01 01:00", periods=n, freq="h", tz="Asia/Seoul").as_unit("us"),
                          "y": rng.uniform(0.0, 1.2, n).astype("float32"), "exclude": rng.uniform(size=n) < 0.1})
        d.loc[d.exclude.to_numpy() & (np.arange(n) % 2 == 0), "y"] = np.float32("nan")      # exclude 행의 결측 실적은 섞지 않으므로 멈추면 안 된다
        F = {17: d}
        m = np.arange(n) < 300                                                            # 교사 행 = 앞 300행 (ts < fold 시작)
        yT = rng.uniform(0.0, 1.2, int(m.sum())).astype("float32")
        orig = d.y.to_numpy(dtype="float32").copy()
        y0, y1 = N.set_mix_y(F, m, yT)
        idx = np.flatnonzero(m)
        tr = ~d.exclude.to_numpy()[idx]
        put = idx[tr]
        want = (0.5 * yT[tr].astype("float64") + 0.5 * orig[put].astype("float64")).astype("float32")
        assert np.array_equal(y0, orig, equal_nan=True) and np.array_equal(F[17].y.to_numpy(dtype="float32"), y1, equal_nan=True), "반환값·프레임"
        assert np.array_equal(y1[put], want), "섞은 정답 ≠ float32(0.5·ŷ_T + 0.5·y)"
        keep = np.ones(n, dtype=bool)
        keep[put] = False
        assert np.array_equal(y1[keep], orig[keep], equal_nan=True) and keep[idx[~tr]].all() and keep[~m].all(), "exclude 행·교사 행 밖이 바뀜"
        assert N.mix_y(np.array([0.2, 1.2, 0.0], dtype="float32"), np.array([0.6, 0.0, 1.0], dtype="float32")).tolist() == \
            np.array([0.4, 0.6, 0.5], dtype="float32").tolist(), "손 계산 값"
        F[17]["y"] = y0
        assert np.array_equal(F[17].y.to_numpy(dtype="float32"), orig, equal_nan=True), "되돌리기"
        for a_, b_ in ((np.array([0.1], "float32"), np.array([np.nan], "float32")), (np.array([1.3], "float32"), np.array([0.1], "float32")),
                       (np.array([0.1], "float64"), np.array([0.1], "float32")), (np.array([0.1, 0.2], "float32"), np.array([0.1], "float32"))):
            try:
                N.mix_y(a_, b_)
            except ValueError:
                continue
            return "다름", "결측·범위 밖·dtype·길이가 다른 정답을 통과시킴"
        st = N.mix_stats(np.array([0.2, 0.4], "float32"), np.array([0.6, 0.0], "float32"), np.array([0.4, 0.2], "float32"))
        assert abs(st["abs_teacher_minus_y"] - 0.4) < 1e-6 and abs(st["yh_minus_y"] - 0.0) < 1e-6 and abs(st["yh_minus_teacher"] - 0.0) < 1e-6, f"정답 통계 {st}"
        with tempfile.TemporaryDirectory() as td:                                         # 교사 OOF 저장본 y 열 = 학습 프레임 실적 확인
            sub = d.loc[m, ["site_id", "ts", "y"]].reset_index(drop=True)
            pth = os.path.join(td, "t.parquet")
            sub.assign(y_teacher=yT).to_parquet(pth, index=False)
            assert N.teacher_actual_check(pth, d.loc[m, ["site_id", "ts", "y"]]) == int(m.sum()), "같은 실적"
            bad = sub.copy()
            bad.loc[int(np.flatnonzero(~sub.y.isna())[0]), "y"] = np.float32(0.123)
            bad.to_parquet(pth, index=False)
            try:
                N.teacher_actual_check(pth, d.loc[m, ["site_id", "ts", "y"]])
            except ValueError:
                pass
            else:
                return "다름", "실적이 다른 교사 OOF 저장본을 통과시킴"
        return passed("교사 행 중 exclude 아닌 행의 y = float32(0.5·ŷ_T + 0.5·y)(float64 계산), exclude 행(결측 포함)·교사 행 밖은 그대로, 반환값 = 원래 y, 되돌리면 같음, "
                      "손 계산 0.2·0.6 → 0.4, 결측·범위 밖·dtype·길이 다름은 실패, 교사 OOF y 열 대조(다르면 실패)")
    record("P16: 섞은 정답 = 0.5·ŷ_T + 0.5·y (가짜 프레임)", "통과", mix_fn)

    smp = P.load_smp_train()
    cfg = {**E4, "target": "cs"}
    F, gen, start, end = p3_frames(train_src, cfg)
    ts = F[17].ts
    tr_mask = (ts < start).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    real = P.fit

    def lgb_path():
        yT = np.random.default_rng(17).uniform(0.0, 1.2, int(tr_mask.sum())).astype("float32")
        a0 = P.train_predict({**cfg, "n_rounds": 30, "params": {"seed": 7}}, F, PR, tr_mask, smp)
        y0, y1 = N.set_mix_y(F, tr_mask, yT)
        try:
            p1, m, feats, _ = N.train_one({**cfg, "n_rounds": 30}, F, PR, tr_mask, smp, 7, y1, total=30)
            p2 = N.train_one({**cfg, "n_rounds": 30}, F, PR, tr_mask, smp, 7, y1, total=30)[0]
            a = P.train_predict({**cfg, "n_rounds": 30, "params": {"seed": 7}}, F, PR, tr_mask, smp)
            assert P.fit is real, "fit 복귀"
            assert np.array_equal(p1, a) and N.arr_sha(p1) == N.arr_sha(p2) and not np.array_equal(p1, a0), "학생h 경로 ≠ 직접 학습, 같은 시드 2회 다름, 또는 정답이 반영되지 않음"
            assert not N14_problems(m), "Booster 설정"
            for bad_cfg, tot, ye in (({**cfg, "n_rounds": 30}, 40, y1), ({**cfg, "n_rounds": 30}, 30, y0), ({**cfg, "n_rounds": 30, "target": None}, 30, y1)):
                try:
                    N.train_one(bad_cfg, F, PR, tr_mask, smp, 7, ye, total=tot)
                except ValueError:
                    pass
                else:
                    return "다름", "라운드가 다르거나, 넣은 정답이 확인값과 다르거나, 목표가 cs가 아닌 학습을 통과시킴"
                assert P.fit is real, "예외 뒤 fit 복귀"
        finally:
            F[17]["y"] = y0
        return passed("학생h 경로(시드만 덮어씀, 정답만 섞음) = 직접 학습(바이트 같음), 같은 시드 2회 값 해시 같음, 섞은 정답이 실제로 반영됨(실적 학습과 다름), "
                      "LightGBM에 들어간 정답 = clip(y_h ÷ cs 분모, 0, 3) 확인(다른 정답을 확인값으로 주면 실패), 라운드 불일치·cs 아님은 실패, fit 복귀")

    def N14_problems(m):
        import cv3_p14 as N14_
        return N14_.lgb_problems(m, 7, 0.06, 30)
    record("P16: 학생h 학습 경로·정답 도달·설정 확인·결정성 (LightGBM)", "통과", lgb_path)

    def gate():
        rows = []
        for s_, f_, dd in (("S1", "fold2", -0.5), ("S1", "fold3", -0.3), ("S2", "fold2", -0.4), ("S2", "fold3", -0.2)):
            rows += [{"experiment": f"cv3p13:P13:{s_}:{f_}", "change": "", "val_W": 100e6}, {"experiment": f"cv3p16:P16:{s_}:{f_}", "change": "", "val_W": 100e6 + dd * 1e6}]
        memo = "… 판정 v2 fold2·3 → 차이 없음(유지), 최종 차이 없음(유지). A -0.350M, 가드 위반 없음. ΔW …"
        lg = pd.DataFrame(rows + [{"experiment": N.MEMO, "change": memo, "val_W": "NA"}])
        ok1, t1 = N.gate_from_log(lg, remaining=9)
        ok2, _ = N.gate_from_log(lg, remaining=5)
        ok3, _ = N.gate_from_log(lg.assign(change=lg.change.str.replace("가드 위반 없음", "가드 위반 fold2")), remaining=9)
        ok4, _ = N.gate_from_log(lg[lg.experiment != N.MEMO], remaining=9)
        assert ok1 and "A -0.350M" in t1 and "P16 − P13" in t1 and not ok2 and not ok3 and not ok4, f"{ok1} {ok2} {ok3} {ok4} {t1}"
        return passed("A = 로그 4칸 (P16 − P13) 평균 −0.350M: 9회 남음(−0.3M) 충족, 5회 남음(−0.6M) 불충족, 가드 위반·memo 없음이면 불충족")
    record("P16: 생성 조건 계산", "통과", gate)

    def tools():
        import make_dg_submission as MD
        import diag_fx_gap as DF
        import check_fx_sub as CF
        assert MD.DG_SRC_BLEND[("cs", "F1", "G2", "P16")]["s_row"] == "cv3p16:P16:{}:fold3", "DG 표"
        p = DF.PRESETS["P16"]
        assert p["p16"] and p["cand_tag"] == N.STH_TAG and p["cand_sub"] == "e4csfxgrdcmh5_mirror_dg" and p["base_sub"] == "e4csfxgrdcm5_mirror_dg" \
            and p["base_log"] == "cv3p13:P13:{}:fold3", "차이 크기 preset"
        assert CF.PRESETS["P16"] == ("[P16-SUB]", "e4csfxgrdcm5_mirror_dg", 60042.9, True) and CF.REPRO_KEY["P16"][0] == "make_p16_submission", "점검 preset"
        assert CF.P16_MADE == "e4csfxgrdcmh5_mirror" and CF.P16_DOC_KEYS["10회차 발전소별 예측 해시"] == N.SITES10_SHA256, "점검 문서 항목"
        return passed("make_dg_submission DG 표·diag_fx_gap preset(P16+DG vs P13+DG)·check_fx_sub preset(60,042.9 MWh, CatBoostm 재사용 해시)에 P16 한 줄씩")
    record("P16: 공통 도구 항목", "통과", tools)

    def fixed():
        for fname in ("cv3_p16.py", "make_p16_submission.py"):
            with open(os.path.join(P.ROOT, "src", fname), encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
            bad = [a_ for a_ in args if any(x in a_ for x in ("round", "iter", "ratio", "blend", "seed", "thresh", "fold", "-tag", "base", "name", "cell",
                                                              "lr", "rate", "alpha", "mix", "weight", "teacher"))]
            assert not bad, f"{fname}: 설정·비율·기준을 바꾸는 인자 {bad}"
            mods, calls = [], []
            for n in ast.walk(tree):
                mods += [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and "smp.csv" in n.value and "train" not in n.value:
                    mods.append(n.value)
                if isinstance(n, ast.Call):
                    calls.append(n.func.attr if hasattr(n.func, "attr") else getattr(n.func, "id", ""))
            assert not [m for m in mods if m.split(".")[0] in ("xgboost", "torch", "http", "urllib", "socket", "requests", "ssl", "site_ratio", "cv3_p15") or "smp.csv" in m], \
                f"{fname}: 금지 import·경로"
            assert not {"cb_fit_m", "cb_fit_mm", "train_predict_cb", "CatBoostRegressor", "train_two", "run_teacher_oof", "teacher_oof"} & set(calls), \
                f"{fname}: CatBoost·교사를 다시 학습하는 호출이 있음"
        assert (N.LGB_ROUNDS, N.LR, N.ALPHA, N.Y_MAX, N.RULE_COMMIT, N.P13_MEAN_M, N.STH_TAG, N.STM_TAG, N.CBM_TAG, N.DET_CELL, N.DET_SEED, N.CBM10_NAME) == \
               (1800, 0.06, 0.5, 1.2, "ed95188", 128.834, "E4csF1G2dsh", "E4csF1G2dsm", "E4csF1G2cbm", ("S1", "fold2"), 2024, "e4csfxgrdcm5_mirror"), "고정값"
        assert sorted(N.CBM10_SHA256) == [7, 42, 123, 2024, 31337] and all(len(v) == 64 for v in N.CBM10_SHA256.values()) and len(N.SITES10_SHA256) == 64, "재사용 해시 표"
        assert N.CELLS == [("S1", "fold2"), ("S2", "fold2"), ("S1", "fold3"), ("S2", "fold3")] and P.N_ROUNDS == 600 and P.LGB_PARAMS["learning_rate"] == 0.06, "칸·기본값"
        assert C3_.g2_cfg_plan().get("target") == "cs" and P.CS_RATIO_MAX == 3.0, "G2 목표 cs·자르기 3"
        with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            text = fh.read()
        assert all(x in text for x in N.RULE_TEXTS), "CLAUDE.md [P16] 문구"
        with open(os.path.join(P.ROOT, "docs", "PLAN_p16_20261108.md"), encoding="utf-8") as fh:
            plan = fh.read()
        assert all(v in plan for v in N.CBM10_SHA256.values()) and N.SITES10_SHA256 in plan, "PLAN 재사용 해시 표"
        for name in ("pipeline.py", "train_final.py", "cv3.py", "run_all.py", "cv3_seedsets.py", "check_availability.py", "validators.py", "cv3_p3.py", "cv3_p8.py",
                     "make_p8_submission.py", "make_p3_submission.py", "cv3_p13.py", "make_p13_submission.py", "cv3_p14.py", "make_p14_submission.py", "leakcheck.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                t2 = ast.parse(fh.read())
            for n in ast.walk(t2):
                mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                assert not {"cv3_p16", "make_p16_submission"} & {m.split(".")[0] for m in mods}, f"{name}가 P16 모듈을 불러옴"
        return passed("1800라운드·학습률 0.06·α 0.5·태그·칸 고정, CatBoostm 재사용 해시 5개·10회차 sites 해시가 CLAUDE.md·PLAN과 같음, 규칙을 바꾸는 인자 없음, "
                      "CatBoost·교사를 다시 학습하는 호출 없음, CLAUDE.md 문구(제출 사전 승인 포함)와 같음, 공통 경로가 P16 모듈을 불러오지 않음, xgboost·torch·네트워크·평가 SMP·site_ratio 없음")
    record("P16: 고정값·인자 없음·경로 불변", "통과", fixed)


def p17_tests(train_src: dict) -> None:
    import ast
    import cv3_p17 as N
    import cv3_p13 as N13_
    import cv3_p3 as C3_

    def coef_fn():
        days = pd.date_range("2021-05-25", "2023-06-03", freq="D")
        d = pd.DataFrame({"site_id": "PV1", "ts": (days + pd.Timedelta(hours=12)).tz_localize("Asia/Seoul").as_unit("us")})
        d["exclude"] = False
        d.loc[d.index % 17 == 5, "exclude"] = True
        d.loc[d.ts.dt.strftime("%Y-%m-%d").isin(["2023-05-31", "2022-05-31", "2022-05-30", "2021-05-31", "2021-05-30", "2021-05-25"]), "exclude"] = False   # 경계일 행은 학습 행
        before = pd.Timestamp("2023-06-01 01:00", tz="Asia/Seoul")
        coef, n, d_end = N.coef_for(d, before, "selftest")
        assert d_end == "2023-05-31" == N.day_before_start(before), f"D_end {d_end}"
        td = pd.DatetimeIndex(d.ts.dt.tz_localize(None).dt.normalize())
        want = {"2023-05-31": 0, "2022-05-31": 0, "2022-05-30": 1, "2021-05-31": 1, "2021-05-30": 2, "2021-05-25": 2}   # 0·365·366·730·731·736일 전
        for day, k in want.items():
            i = int(np.flatnonzero(td == pd.Timestamp(day))[0])
            assert n[i] == k and coef[i] == 0.8 ** k, f"{day}: n {n[i]} ≠ {k} 또는 계수 {coef[i]}"
        late = (d.ts >= before).to_numpy()
        assert late.any() and (n[late] == -1).all() and np.isnan(coef[late]).all(), "fold 시작 뒤 행은 계수 없음"
        assert np.array_equal(coef[~late], 0.8 ** n[~late].astype(float)), "계수 = 0.8^n"
        e_ = np.datetime64("2025-05-31")
        assert N.year_n(e_ - np.array([0, 365, 366, 730, 731, 1095, 1096], dtype="timedelta64[D]"), e_).tolist() == [0, 0, 1, 1, 2, 2, 3], "365.25일 경계"
        bad = d.copy()
        bad.loc[bad.ts.dt.strftime("%Y-%m-%d") == "2023-05-31", "exclude"] = True        # 마지막 날 학습 행이 없으면 D_end가 하루 앞 → 멈춰야 한다
        try:
            N.coef_for(bad, before, "selftest 시험")
        except SystemExit:
            pass
        else:
            return "다름", "D_end가 fold 시작 대상일 전날이 아닌데 통과시킴"
        w = np.random.default_rng(3).uniform(1.0, 5.0, int((~late).sum()))
        tab = N.n_table(n[~late], w, coef[~late])
        assert [r["n"] for r in tab] == [0, 1, 2] and all(abs(r["ratio"] / 0.8 ** r["n"] - 1) <= 1e-12 for r in tab), f"n별 표 {tab}"
        assert abs(sum(r["w_share"] for r in tab) - 1) < 1e-12 and tab[0]["wr_share"] > tab[0]["w_share"], "몫"
        c2 = coef[~late].copy()
        c2[0] *= 0.9
        try:
            N.n_table(n[~late], w, c2)
        except ValueError:
            pass
        else:
            return "다름", "계수가 0.8^n과 다른 행을 통과시킴"
        return passed("D_end = fold 시작 대상일 전날(2023-05-31), 0·365일 전 n 0, 366·730일 전 n 1, 731일 전 n 2, 계수 = 0.8^n, fold 시작 뒤 행 계수 없음, "
                      "1095일 전 n 2·1096일 전 n 3, 마지막 날 학습 행이 없으면 멈춤, n별 Σ w_r ÷ Σ w = 0.8^n 표, 계수 어긋나면 실패")
    record("P17: 연도 계수 n·0.8^n·D_end (가짜 프레임)", "통과", coef_fn)

    smp = P.load_smp_train()
    cfg = {**E4, "target": "cs"}
    F, gen, _, _ = p3_frames(train_src, cfg)
    ts_d = pd.date_range("2021-06-01 12:00", periods=len(F[17]), freq="D", tz="Asia/Seoul").as_unit("us")     # 여러 해에 걸친 행 (n = 0·1·2)
    for r in P.ROUNDS:
        F[r]["ts"] = ts_d
    start, end = ts_d[1000], ts_d[1400]
    tr_mask = (F[17].ts < start).to_numpy()
    sel = ((F[17].ts >= start) & (F[17].ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    coef, n_all, d_end = N.coef_for(F[17], start, "selftest 학습")
    real = P.fit

    def recorder(store):
        def f(X, y, w=None, objective="l1", params=None, n_rounds=None):
            store.append(np.asarray(w, dtype="float64").copy())
            return real(X, y, w, objective=objective, params=params, n_rounds=n_rounds)
        return f

    def lgb_path():
        assert sorted(set(n_all[tr_mask].tolist())) == [0, 1, 2], f"시험 자료 n {set(n_all[tr_mask].tolist())}"
        c = {**cfg, "n_rounds": 30}
        p1, m, feats, _, tab = N.train_one("lgb", c, F, PR, tr_mask, smp, 7, coef, n_all, total=30)
        p2 = N.train_one("lgb", c, F, PR, tr_mask, smp, 7, coef, n_all, total=30)[0]
        ones = np.where(np.isnan(coef), np.nan, 1.0)
        p0 = N.train_one("lgb", c, F, PR, tr_mask, smp, 7, ones, np.where(np.isnan(coef), -1, 0), total=30)[0]
        a = P.train_predict({**c, "params": {"seed": 7}}, F, PR, tr_mask, smp)
        assert P.fit is real, "fit 복귀"
        assert np.array_equal(p0, a) and N.arr_sha(p1) == N.arr_sha(p2) and not np.array_equal(p1, a), "계수 1 = 직접 학습, 같은 시드 2회 같음, 계수가 반영됨"
        w_plain, w_r = [], []
        P.fit = recorder(w_plain)
        try:
            P.train_predict({**c, "params": {"seed": 7}}, F, PR, tr_mask, smp)
        finally:
            P.fit = real
        P.fit = recorder(w_r)
        try:
            N.train_one("lgb", c, F, PR, tr_mask, smp, 7, coef, n_all, total=30)
        finally:
            P.fit = real
        assert np.array_equal(w_r[0], w_plain[0] * coef[tr_mask]), "LightGBM에 들어간 가중치 ≠ 원래 가중치 × 0.8^n"
        assert [r["n"] for r in tab] == [0, 1, 2] and not N14_bad(m), "n별 표·Booster 설정"
        for bad_coef, bad_n, tot in ((coef, n_all, 40), (np.where(tr_mask & (np.arange(len(coef)) == 3), np.nan, coef), n_all, 30), (coef, np.where(n_all == 1, 2, n_all), 30)):
            try:
                N.train_one("lgb", c, F, PR, tr_mask, smp, 7, bad_coef, bad_n, total=tot)
            except ValueError:
                pass
            else:
                return "다름", "라운드 불일치·계수 결측·n과 맞지 않는 계수를 통과시킴"
            assert P.fit is real, "예외 뒤 fit 복귀"
        for bad_cfg in ({**c, "recency_hl": 365}, {**c, "weight": "relsmpkcap"}):
            try:
                N.train_one("lgb", bad_cfg, F, PR, tr_mask, smp, 7, coef, n_all, total=30)
            except ValueError:
                pass
            else:
                return "다름", "다른 가중치 종류(recency_hl·relsmpkcap)를 통과시킴"
        return passed("학생r 경로: 계수 1이면 직접 학습과 바이트 같음, LightGBM에 들어간 가중치 = 원래 가중치 × 0.8^n(바이트 같음), 같은 시드 2회 같음, n별 표, "
                      "라운드 불일치·계수 결측·n과 맞지 않는 계수·recency_hl·다른 가중치 종류는 실패, fit 복귀")

    def N14_bad(m):
        import cv3_p14 as N14_
        return N14_.lgb_problems(m, 7, 0.06, 30)
    record("P17: 학생r 학습 경로·가중치 곱하기·확인·결정성 (LightGBM)", "통과", lgb_path)

    def cb_path():
        p1, m, feats, _, tab = N.train_one("cb", cfg, F, PR, tr_mask, smp, 7, coef, n_all, total=20)
        p2 = N.train_one("cb", cfg, F, PR, tr_mask, smp, 7, coef, n_all, total=20)[0]
        ones = np.where(np.isnan(coef), np.nan, 1.0)
        p0 = N.train_one("cb", cfg, F, PR, tr_mask, smp, 7, ones, np.where(np.isnan(coef), -1, 0), total=20)[0]
        b = C3_.train_predict_cb(cfg, F, PR, tr_mask, smp, 7, fit_fn=lambda X, y, w, sd: N13_.cb_fit_m(X, y, w, sd, iterations=20))[0]
        assert P.fit is real and C3_.CB_PARAMS["iterations"] == 1200 and C3_.CB_PARAMS["learning_rate"] == 0.06, "fit 복귀·기본 설정"
        assert np.abs(p0 - b).max() <= 1e-6 and N.arr_sha(p1) == N.arr_sha(p2) and np.abs(p1 - b).max() > 1e-6, "계수 1 = 직접 학습, 같은 시드 2회 같음, 계수가 반영됨"
        bad = C3_.resolved_problems(C3_.model_params(m), {**C3_.CB_RESOLVED, "iterations": 20, "random_seed": 7})
        assert not bad and m.tree_count_ == 20 and [r["n"] for r in tab] == [0, 1, 2], f"CatBoost 설정 {bad}"
        return passed("CatBoostr 경로(P3 설정, 반복 수만): 계수 1이면 직접 학습과 같음, 계수가 예측에 반영됨, 같은 시드 2회 같음, 실제 설정 = P3, n별 표, CB_PARAMS 그대로, fit 복귀")
    record("P17: CatBoostr 학습 경로·가중치·설정 확인·결정성", "통과", cb_path)

    def gate():
        rows = []
        for s_, f_, dd in (("S1", "fold2", -0.5), ("S1", "fold3", -0.3), ("S2", "fold2", -0.4), ("S2", "fold3", -0.2)):
            rows += [{"experiment": f"cv3p13:P13:{s_}:{f_}", "change": "", "val_W": 100e6}, {"experiment": f"cv3p17:P17:{s_}:{f_}", "change": "", "val_W": 100e6 + dd * 1e6}]
        memo = "… 판정 v2 fold2·3 → 차이 없음(유지), 최종 차이 없음(유지). A -0.350M, 가드 위반 없음. ΔW …"
        lg = pd.DataFrame(rows + [{"experiment": N.MEMO, "change": memo, "val_W": "NA"}])
        ok1, t1 = N.gate_from_log(lg, remaining=9)
        ok2, _ = N.gate_from_log(lg, remaining=5)
        ok3, _ = N.gate_from_log(lg.assign(change=lg.change.str.replace("가드 위반 없음", "가드 위반 fold2")), remaining=9)
        ok4, _ = N.gate_from_log(lg[lg.experiment != N.MEMO], remaining=9)
        assert ok1 and "A -0.350M" in t1 and "P17 − P13" in t1 and not ok2 and not ok3 and not ok4, f"{ok1} {ok2} {ok3} {ok4} {t1}"
        return passed("A = 로그 4칸 (P17 − P13) 평균 −0.350M: 9회 남음(−0.3M) 충족, 5회 남음(−0.6M) 불충족, 가드 위반·memo 없음이면 불충족")
    record("P17: 생성 조건 계산", "통과", gate)

    def tools():
        import make_dg_submission as MD
        import diag_fx_gap as DF
        import check_fx_sub as CF
        assert MD.DG_SRC_BLEND[("cs", "F1", "G2", "P17")]["s_row"] == "cv3p17:P17:{}:fold3", "DG 표"
        p = DF.PRESETS["P17"]
        assert p["p17"] and p["cand_tag"] == N.STR_TAG and p["cand_sub"] == "e4csfxgrdcmr5_mirror_dg" and p["base_sub"] == "e4csfxgrdcm5_mirror_dg" \
            and p["base_log"] == "cv3p13:P13:{}:fold3", "차이 크기 preset"
        assert CF.PRESETS["P17"] == ("[P17-SUB]", "e4csfxgrdcm5_mirror_dg", 60042.9, True) and CF.REPRO_KEY["P17"][0] == "make_p17_submission", "점검 preset"
        assert CF.P17_MADE == "e4csfxgrdcmr5_mirror" and CF.P17_DOC_KEYS["D_end"] == N.D_END_WANT["final"], "점검 문서 항목"
        return passed("make_dg_submission DG 표·diag_fx_gap preset(P17+DG vs P13+DG)·check_fx_sub preset(60,042.9 MWh, D_end 2025-05-31)에 P17 한 줄씩")
    record("P17: 공통 도구 항목", "통과", tools)

    def fixed():
        for fname in ("cv3_p17.py", "make_p17_submission.py"):
            with open(os.path.join(P.ROOT, "src", fname), encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
            bad = [a_ for a_ in args if any(x in a_ for x in ("round", "iter", "ratio", "blend", "seed", "thresh", "fold", "-tag", "base", "name", "cell",
                                                              "lr", "rate", "weight", "decay", "year", "coef", "half", "end"))]
            assert not bad, f"{fname}: 설정·비율·기준을 바꾸는 인자 {bad}"
            mods = []
            for n in ast.walk(tree):
                mods += [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and "smp.csv" in n.value and "train" not in n.value:
                    mods.append(n.value)
            assert not [m for m in mods if m.split(".")[0] in ("xgboost", "torch", "http", "urllib", "socket", "requests", "ssl", "site_ratio", "cv3_p15", "cv3_p16")
                        or "smp.csv" in m], f"{fname}: 금지 import·경로"
        assert (N.LGB_ROUNDS, N.CB_ITERS, N.LR, N.RATE, N.YEAR_DAYS, N.RATIO_TOL, N.RULE_COMMIT, N.P13_MEAN_M, N.STR_TAG, N.CBR_TAG, N.STM_TAG, N.CBM_TAG,
                N.DET_CELL, N.DET_SEED) == (1800, 2400, 0.06, 0.8, 365.25, 1e-12, "8bed226", 128.834, "E4csF1G2dsr", "E4csF1G2cbr", "E4csF1G2dsm", "E4csF1G2cbm",
                                            ("S1", "fold2"), 2024), "고정값"
        assert N.D_END_WANT == {"fold2": "2023-05-31", "fold3": "2024-05-31", "final": "2025-05-31"}, "D_end 표"
        for f_, want in (("fold2", "2023-05-31"), ("fold3", "2024-05-31")):
            assert N.day_before_start(N.fold_of(f_)[1]) == want, f"{f_} 기대 D_end"
        assert N.day_before_start(N.BEFORE) == "2025-05-31", "제출 경로 기대 D_end"
        assert N.CELLS == [("S1", "fold2"), ("S2", "fold2"), ("S1", "fold3"), ("S2", "fold3")] and P.N_ROUNDS == 600 and P.LGB_PARAMS["learning_rate"] == 0.06, "칸·기본값"
        g2 = C3_.g2_cfg_plan()
        assert g2.get("target") == "cs" and not g2.get("recency_hl") and g2.get("weight", "smpkcap") == "smpkcap", "G2 목표·가중치 종류"
        with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            text = fh.read()
        assert all(x in text for x in N.RULE_TEXTS), "CLAUDE.md [P17] 문구"
        for name in ("pipeline.py", "train_final.py", "cv3.py", "run_all.py", "cv3_seedsets.py", "check_availability.py", "validators.py", "cv3_p3.py", "cv3_p8.py",
                     "make_p8_submission.py", "make_p3_submission.py", "cv3_p13.py", "make_p13_submission.py", "cv3_p14.py", "make_p14_submission.py", "leakcheck.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                t2 = ast.parse(fh.read())
            for n in ast.walk(t2):
                mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                assert not {"cv3_p17", "make_p17_submission"} & {m.split(".")[0] for m in mods}, f"{name}가 P17 모듈을 불러옴"
        return passed("1800·2400·학습률 0.06·계수 0.8·365.25일·D_end 표(fold2 2023-05-31, fold3 2024-05-31, 제출 2025-05-31)·태그·칸 고정, 규칙을 바꾸는 인자 없음, "
                      "G2 cfg 목표 cs·smpkcap·recency_hl 없음, CLAUDE.md 문구(제출 사전 승인 포함)와 같음, 공통 경로가 P17 모듈을 불러오지 않음, xgboost·torch·네트워크·평가 SMP 없음")
    record("P17: 고정값·인자 없음·경로 불변", "통과", fixed)


# ---------------------------------------------------------------- [P19] 신경망 학생 (합성 값, 대회 데이터 학습 없음)
def p19_tests(train_src: dict) -> None:
    import ast, importlib.util
    import cv3_p19 as N
    import cv3_p11 as N11
    import cv3_p16 as N16
    from cv3_p2 import dg_apply
    smp = P.load_smp_train()
    has_torch = importlib.util.find_spec("torch") is not None
    skip = lambda: passed("torch 없음, 건너뜀 (제출 경로 환경, requirements.txt 밖). 실험 사전 확인은 torch 검사에서 멈춘다")

    def gate_blend():
        sp = N.screen_pass
        assert sp(-500_001.0, 300_000.0) and not sp(-500_000.0, 0.0) and not sp(-499_999.0, -1e6), "평균 문턱 (< −0.5M, 경계 불통과)"
        assert sp(-2e6, 300_000.0) and not sp(-2e6, 300_001.0), "fold2 문턱 (≤ +0.3M, 경계 통과)"
        rng = np.random.default_rng(19)
        S, C, Nn = (rng.uniform(0, 100, 40) for _ in range(3))
        t = rng.uniform(2.0, 5.0, 40)
        a1 = dg_apply(N11.blend3(S, C, Nn), -0.005, t, 4.0)
        a2 = N11.blend3(*(dg_apply(v, -0.005, t, 4.0) for v in (S, C, Nn)))
        assert np.allclose(N11.blend3(S, C, Nn), (S + C + Nn) / 3.0, rtol=0, atol=1e-12) and np.abs(a1 - a2).max() < 1e-9, "1/3 결합·DG 순서"
        return passed("평균 −500,001원·fold2 +300,000원 통과, 평균 −500,000원 이상·fold2 +300,001원 불통과, (학생m + CatBoostm + N′) ÷ 3 = cv3_p11.blend3, 평균 뒤 DG = DG 뒤 평균")
    record("P19: 문턱·1/3 결합", "통과", gate_blend)

    def swap():
        ts = pd.Series(pd.date_range("2024-01-01 01:00", periods=48, freq="h", tz="Asia/Seoul").as_unit("us"))
        start = ts.iloc[30]
        ex = np.zeros(48, bool)
        ex[[3, 7, 40]] = True
        y = np.linspace(0.0, 1.0, 48).astype("float32")
        F = {17: pd.DataFrame({"ts": ts, "y": y, "exclude": ex})}
        m = (ts < start).to_numpy()
        yT = np.full(int(m.sum()), 0.25, dtype="float32")
        y0, y1, tr = N.swap_label(F, m, yT, start)
        assert np.array_equal(y0, y) and np.array_equal(F[17].y.to_numpy(), y1) and tr.sum() == 28, "교체 행 수"
        assert np.all(y1[tr] == 0.25) and np.array_equal(y1[~tr], y[~tr]) and y1[3] == y[3] and y1[40] == y[40], "exclude 행·학습 구간 밖은 그대로"
        F[17]["y"] = y0
        for bad_m, bad_y, why in ((m, np.r_[yT[:-1], np.nan].astype("float32"), "NaN"), (m, np.full(len(yT), 1.3, dtype="float32"), "범위 밖"),
                                  (m, yT[:-1], "길이"), (np.r_[m[:-1], True], np.full(int(m.sum()) + 1, 0.25, dtype="float32"), "교사 행 ≠ 학습 행")):
            try:
                N.swap_label(F, bad_m, bad_y, start)
            except ValueError:
                assert np.array_equal(F[17].y.to_numpy(), y), f"{why}: 실패 뒤 y가 원래 값이 아님"
                continue
            return "다름", f"{why}인 정답을 통과시킴"
        return passed("교사 행 중 exclude 아닌 행만 ŷ_T(cv3_p8.set_student_y), exclude·학습 구간 밖 행은 그대로, NaN·범위 밖·길이 다름·교사 행 ≠ 학습 행이면 멈추고 y를 되돌림")
    record("P19: 정답 교체·되돌리기 (가짜 프레임)", "통과", swap)

    def path_eq():
        cfg = {**E4, "target": "cs", "n_rounds": 5}
        F, _, _, _ = p3_frames(train_src, cfg, n=24 * 130)
        ts = F[17].ts
        start, end = ts.iloc[24 * 110], ts.iloc[24 * 130 - 1]
        tr_mask = (ts < start).to_numpy()
        sel = ((ts >= start) & (ts <= end)).to_numpy()
        PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
        real = P.fit
        el = N11.expect_last_of(start)
        p11, _, _, i11 = N11.train_predict_nn(cfg, F, PR, tr_mask, smp, 7, el, max_epochs=2)
        p0, m0, feats, i0 = N.train_predict_nt(cfg, F, PR, tr_mask, smp, 7, el, F[17].y.to_numpy(dtype="float32"), max_epochs=2)
        assert P.fit is real and p0.tobytes() == np.asarray(p11, dtype="float64").tobytes() and i0["E_star"] == i11["E_star"], "정답이 같으면 P11 경로와 예측 바이트가 같아야 함"
        assert i0["label_rows"] == int(tr_mask.sum()) and isinstance(m0, N11.NNModel), "정답 도달 행 수"
        m = tr_mask.copy()
        yT = np.clip(F[17].y.to_numpy(dtype="float32")[m] * 0.8 + 0.05, 0.0, 1.2).astype("float32")
        y0, y1, _ = N.swap_label(F, m, yT, start)
        try:
            pT, _, _, _ = N.train_predict_nt(cfg, F, PR, tr_mask, smp, 7, el, y1, max_epochs=2)
            assert P.fit is real and pT.tobytes() != p0.tobytes(), "정답을 바꿨는데 예측이 같음"
            try:
                N.train_predict_nt(cfg, F, PR, tr_mask, smp, 7, el, y0, max_epochs=2)
            except ValueError as e:
                assert "학습 정답" in str(e), str(e)
            else:
                return "다름", "기대 정답과 다른 정답이 들어갔는데 통과시킴"
            assert P.fit is real, "예외 뒤 fit이 복귀하지 않음"
        finally:
            F[17]["y"] = y0
        return passed(f"정답이 같으면 cv3_p11.train_predict_nn과 예측 바이트·E* 같음(같은 신경망 경로), 교사 정답이면 예측이 바뀜, "
                      "들어간 정답 ≠ clip(ŷ_T ÷ cs 분모, 0, 3)이면 멈춤, 학습·예외 뒤 pipeline.fit 복귀")
    record("P19: 신경망 경로 = P11, 정답 도달 확인", "통과", path_eq if has_torch else skip)

    def meta_keys():
        now = N.now_meta({"teacher_y_sha": "a", "teacher_seed": 2024, "label_sha": "b"})
        assert now["nn"] == {k: list(v) if isinstance(v, tuple) else v for k, v in N11.NN.items()} and now["torch"] == N11.TORCH_VER and now["label"] == "teacher_oof", "설정 메타"
        info = {"seed": 7, **{k: 1 for k in N11.SEED_INFO_KEYS}, "label_ok": True, "rep": False}
        assert not set(info) & set(now), "학습 정보 키와 설정 키가 겹침"
        assert {k: N.make_seed_meta(now, info)[k] for k in now} == now, "저장 메타의 설정 값"
        try:
            N.make_seed_meta(now, {**info, "torch": "덮어쓰는 값"})
        except AssertionError:
            return passed("설정 메타 = P11 신경망 설정(nn·torch 2.15.0) + 정답 교사 OOF·교사 해시·정답 해시, 학습 정보 키가 설정 키를 덮어쓰면 멈춤")
        return "다름", "설정 키를 덮어쓰는 메타를 통과시킴"
    record("P19: 시드 메타 키", "통과", meta_keys)

    def fixed():
        with open(os.path.join(P.ROOT, "src", "cv3_p19.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
        bad = [a_ for a_ in args if any(x in a_ for x in ("epoch", "lr", "batch", "hidden", "drop", "weight", "ratio", "blend", "seed", "thresh", "fold", "-tag",
                                                          "sub", "base", "hold", "thread", "label", "teacher", "alpha"))]
        assert not bad, f"설정·정답·비율·기준을 바꾸는 인자 {bad}"
        assert (N.NN_FIXED == N11.NN, N.TAG, N.STM_TAG, N.CBM_TAG, N.NN_TAG, N.RULE_COMMIT, N.P13_MEAN_M, N.SCREEN_MEAN_THR, N.SCREEN_F2_MAX,
                N.SCREEN_CELLS, N.STAGE2_CELLS, N.DET_CELL, N.DET_SEED) == \
               (True, "E4csF1G2nt", "E4csF1G2dsm", "E4csF1G2cbm", "E4csF1G2nn", "758fc8a", 128.834, -500_000.0, 300_000.0,
                [("S1", "fold2"), ("S1", "fold3")], [("S2", "fold2"), ("S2", "fold3")], ("S1", "fold3"), 2024), "고정값"
        assert N.NN_FIXED == {"hidden": (256, 256, 128), "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-4, "batch": 2048, "max_epochs": 60, "patience": 6,
                              "clip_z": 10.0, "std_floor": 1e-12, "holdout_days": 61, "threads": 8, "interop": 1}, "신경망 설정 = [P11-SCREEN]"
        assert sorted(N.DSM10_SHA256) == [7, 42, 123, 2024, 31337] and all(len(v) == 64 for v in N.DSM10_SHA256.values()), "학생m 10회차 해시"
        with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            text = fh.read()
        assert all(x in text for x in N.RULE_TEXTS + tuple(N16.CBM10_SHA256.values())), "CLAUDE.md [P19] 문구"
        top = [x.name for n in tree.body if isinstance(n, ast.Import) for x in n.names] + [n.module or "" for n in tree.body if isinstance(n, ast.ImportFrom)]
        assert "torch" not in [m.split(".")[0] for m in top], "torch를 모듈 맨 위에서 불러옴 (함수 안에서만)"
        bad = []
        for n in ast.walk(tree):
            mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            bad += [m for m in mods if m.split(".")[0] in ("catboost", "xgboost", "torch", "http", "urllib", "socket", "requests", "ssl")]
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and "smp.csv" in n.value:
                bad.append(n.value)
        assert not bad, f"금지 import·경로 {bad}"
        for name in ("pipeline.py", "train_final.py", "cv3.py", "run_all.py", "cv3_seedsets.py", "check_availability.py", "validators.py", "cv3_p8.py",
                     "cv3_p11.py", "cv3_p13.py", "cv3_p14.py", "cv3_p16.py", "make_p13_submission.py", "make_p16_submission.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                t2 = ast.parse(fh.read())
            for n in ast.walk(t2):
                mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                assert "cv3_p19" not in [m.split(".")[0] for m in mods], f"{name}가 cv3_p19를 불러옴"
        return passed("신경망 설정 = cv3_p11.NN([P11-SCREEN]), 태그 E4csF1G2nt, 기준 P13(128.834M), 문턱 −0.5M·+0.3M, 1단계·2단계 칸, 결정성 칸, 학생m 해시 5개, "
                      "바꾸는 인자 없음, CLAUDE.md 문구(사전 승인 포함)와 같음, torch는 cv3_p11 함수 안에서만, 공통 경로가 cv3_p19를 불러오지 않음, catboost·네트워크·평가 SMP 없음")
    record("P19: 고정값·인자 없음·경로 불변", "통과", fixed)


def p20_tests(train_src: dict) -> None:
    import ast
    import cv3_p20 as N
    import cv3_p13 as N13_
    import cv3_p3 as C3_
    import gefs_features as GF_
    from gfs_grib import GEFS_LATE_RUNS
    from cv3_p2 import dg_apply

    def gate_blend():
        sp = N.screen_pass
        assert sp(-300_001.0, 300_000.0) and not sp(-300_000.0, 0.0) and not sp(-299_999.0, -1e6), "평균 문턱 (< −0.3M, 경계 불통과)"
        assert sp(-2e6, 300_000.0) and not sp(-2e6, 300_001.0), "fold2 문턱 (≤ +0.3M, 경계 통과)"
        rng = np.random.default_rng(20)
        S, C = rng.uniform(0, 100, 40), rng.uniform(0, 100, 40)
        t = rng.uniform(2.0, 5.0, 40)
        a1 = dg_apply(C3_.blend(S, C), -0.005, t, 4.0)
        a2 = C3_.blend(dg_apply(S, -0.005, t, 4.0), dg_apply(C, -0.005, t, 4.0))
        assert np.allclose(C3_.blend(S, C), 0.5 * S + 0.5 * C, rtol=0, atol=1e-12) and np.abs(a1 - a2).max() < 1e-9 and C3_.BLEND_WEIGHT == 0.5, "50:50 결합·DG 순서"
        return passed("평균 −300,001원·fold2 +300,000원 통과, 평균 −300,000원 이상·fold2 +300,001원 불통과, 0.5 × 학생g + 0.5 × CatBoostg = cv3_p3.blend, 결합 뒤 DG = DG 뒤 결합")
    record("P20: 문턱·50:50 결합", "통과", gate_blend)

    def leak():
        g2 = C3_.g2_cfg_plan()
        cfg_t = N.g_cfg(g2)
        ft = N.check_feats_t(cfg_t, g2)
        assert ft[-1] == N.COL == "gefs_kt" and len(ft) == 164 and C3_.feats_sha(ft) == N.FEATS_SHA_T, "164열"
        kinds = P.kind_map_for(cfg_t)
        assert not LC.kind_problems([N.COL], kinds) and LC.kinds_of(kinds[N.COL]) == ("external_gefs", "solar_calc"), "종류 등록"
        assert cfg_t["extra_src"][N.COL] == -478, "원천 시각"
        TR = {"src": train_src}
        P.check_no_leak(ft, cfg_t, TR, None, where="selftest P20")
        N.leak_negative(ft, cfg_t, TR, None)                       # 원천 시각 −419분이면 실패해야 통과
        try:
            P.check_no_leak(ft, {**cfg_t, "extra_kind": {**cfg_t["extra_kind"], N.COL: ("actual_energy",)}}, TR, None, where="selftest P20 금지 종류")
        except AssertionError:
            pass
        else:
            return "다름", "gefs_kt를 actual_energy로 등록한 cfg를 통과시킴"
        for bad in ({**cfg_t, "extra": list(cfg_t["extra"])[:-1] + ["x", N.COL]}, g2):
            try:
                N.check_feats_t(bad, g2)
            except ValueError:
                pass
            else:
                return "다름", "열 구성이 다른 cfg를 통과시킴"
        try:
            N.g_cfg(cfg_t)
        except ValueError:
            pass
        else:
            return "다름", "gefs_kt를 두 번 붙임"
        return passed("gefs_kt 원천 시각 −478·종류 external_gefs·solar_calc 누출 검사 통과, 원천 −419·actual_energy는 실패, 164열 해시 = 규칙 값([G5] 164열과 같은 구성), 다른 열 구성·중복은 실패")
    record("P20: 누출·종류 등록·164열 해시", "통과", leak)

    def nan_design():
        late_days = [pd.Timestamp(d) + pd.Timedelta(days=1) for d in sorted(GEFS_LATE_RUNS)]
        normal = pd.Timestamp("2024-05-10")
        ts = pd.DatetimeIndex([d.tz_localize("Asia/Seoul") + pd.Timedelta(hours=h) for d in late_days + [normal] for h in range(1, 25)]).as_unit("us")
        nan = GF_.expected_nan(ts)
        day, h, _ = GF_.time_index(ts)
        in_h = (h >= 6) & (h <= 20)
        is_late = np.asarray(day.isin(pd.DatetimeIndex(late_days)))
        assert nan[~in_h].all(), "ts 6~20 밖이 NaN이 아님"
        assert nan[is_late & in_h].all(), "늦은 실행 대상일 ts 6~20이 NaN이 아님"
        assert not nan[~is_late & in_h].any(), "보통 날 ts 6~20이 NaN"
        ev = [f"{d:%Y-%m-%d}" for d in late_days if pd.Timestamp("2025-06-01") <= d <= pd.Timestamp("2026-05-31")]
        assert ev == ["2025-06-29", "2025-12-19", "2025-12-20", "2026-01-26"], f"평가 구간 늦은 실행 대상일 {ev}"
        assert tuple(f"{d:%Y-%m-%d}" for d in sorted(GEFS_LATE_RUNS)) == N.LATE_RUNS, "늦은 실행 10일 = 규칙"
        assert (GF_.G5_MANIFEST_SHA256, GF_.G5_SRC_MIN, GF_.N_RUNS_G5) == (N.GEFS_MANIFEST, -478, 1882), "[G5] 고정값"
        return passed(f"expected_nan: ts 6~20 밖·늦은 실행 10일 대상일은 NaN, 보통 날 ts 6~20은 값, 평가 구간 늦은 실행 대상일 {ev}, manifest·원천 시각·실행 수 = [G5]")
    record("P20: gefs_kt 결측 위치 설계·[G5] 고정값", "통과", nan_design)

    smp = P.load_smp_train()
    cfg = {**E4, "target": "cs", "extra": [N.COL], "extra_src": {N.COL: GF_.G5_SRC_MIN}, "extra_kind": dict(GF_.G5_KINDS)}
    F, gen, start, end = p3_frames(train_src, cfg)
    ts = F[17].ts
    tr_mask = (ts < start).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    real = P.fit

    def lgb_path():
        p1, m, feats, _, imp = N.train_one("lgb", {**cfg, "n_rounds": 30}, F, PR, tr_mask, smp, 7, total=30)
        p2 = N.train_one("lgb", {**cfg, "n_rounds": 30}, F, PR, tr_mask, smp, 7, total=30)[0]
        a = P.train_predict({**cfg, "n_rounds": 30, "params": {"seed": 7}}, F, PR, tr_mask, smp)
        assert P.fit is real, "fit 복귀"
        assert feats[-1] == N.COL and np.array_equal(p1, a) and N.arr_sha(p1) == N.arr_sha(p2), "학생g 경로 ≠ 직접 학습, 또는 같은 시드 2회가 다름"
        assert 0.0 <= imp["share"] <= 1.0 and 1 <= imp["rank"] <= imp["n"] == len(feats), f"중요도 {imp}"
        for bad_cfg, tot in (({**cfg, "n_rounds": 30}, 40), ({**cfg, "n_rounds": 30, "extra": []}, 30)):
            try:
                N.train_one("lgb", bad_cfg, F, PR, tr_mask, smp, 7, total=tot)
            except ValueError:
                pass
            else:
                return "다름", "라운드가 다르거나 끝 열이 gefs_kt가 아닌 학습을 통과시킴"
            assert P.fit is real, "예외 뒤 fit 복귀"
        return passed("학생g 경로(시드만 덮어씀) = 직접 학습(바이트 같음), 같은 시드 2회 값 해시 같음, 끝 열 gefs_kt, 중요도 비중·순위, 라운드 불일치·끝 열 없음은 실패, fit 복귀")
    record("P20: 학생g 학습 경로·설정 확인·결정성 (LightGBM)", "통과", lgb_path)

    def cb_path():
        p1, m, feats, _, imp = N.train_one("cb", cfg, F, PR, tr_mask, smp, 7, total=20)
        p2 = N.train_one("cb", cfg, F, PR, tr_mask, smp, 7, total=20)[0]
        b = C3_.train_predict_cb(cfg, F, PR, tr_mask, smp, 7, fit_fn=lambda X, y, w, sd: N13_.cb_fit_m(X, y, w, sd, iterations=20))[0]
        assert P.fit is real and C3_.CB_PARAMS["iterations"] == 1200 and C3_.CB_PARAMS["learning_rate"] == 0.06, "fit 복귀·기본 설정"
        assert feats[-1] == N.COL and np.abs(p1 - b).max() <= 1e-6 and N.arr_sha(p1) == N.arr_sha(p2), "CatBoostg 경로 ≠ 직접 학습, 또는 같은 시드 2회가 다름"
        bad = C3_.resolved_problems(C3_.model_params(m), {**C3_.CB_RESOLVED, "iterations": 20, "random_seed": 7})
        assert not bad and m.tree_count_ == 20 and 0.0 <= imp["share"] <= 1.0, f"CatBoost 설정 {bad}"
        return passed("CatBoostg 경로(P3 설정, 반복 수만) = 직접 학습, 같은 시드 2회 값 해시 같음, 실제 설정 = P3, 끝 열 gefs_kt, CB_PARAMS 그대로, fit 복귀")
    record("P20: CatBoostg 학습 경로·설정 확인·결정성", "통과", cb_path)

    def gate():
        rows = []
        for s_, f_, dd in (("S1", "fold2", -0.5), ("S1", "fold3", -0.3), ("S2", "fold2", -0.4), ("S2", "fold3", -0.2)):
            rows += [{"experiment": f"cv3p13:P13:{s_}:{f_}", "change": "", "val_W": 100e6}, {"experiment": f"cv3p20:P20:{s_}:{f_}", "change": "", "val_W": 100e6 + dd * 1e6}]
        memo = "… 판정 v2 fold2·3 → 차이 없음(유지), 최종 차이 없음(유지). A -0.350M, 가드 위반 없음. ΔW …"
        lg = pd.DataFrame(rows + [{"experiment": N.MEMO, "change": memo, "val_W": "NA"}])
        ok1, t1 = N.gate_from_log(lg, remaining=9)
        ok2, _ = N.gate_from_log(lg, remaining=5)
        ok3, _ = N.gate_from_log(lg.assign(change=lg.change.str.replace("가드 위반 없음", "가드 위반 fold2")), remaining=9)
        ok4, _ = N.gate_from_log(lg[lg.experiment != N.MEMO], remaining=9)
        assert ok1 and "A -0.350M" in t1 and "P20 − P13" in t1 and not ok2 and not ok3 and not ok4, f"{ok1} {ok2} {ok3} {ok4} {t1}"
        return passed("A = 로그 4칸 (P20 − P13) 평균 −0.350M: 9회 남음(−0.3M) 충족, 5회 남음(−0.6M) 불충족, 가드 위반·memo 없음이면 불충족")
    record("P20: 생성 조건 계산", "통과", gate)

    def fixed():
        with open(os.path.join(P.ROOT, "src", "cv3_p20.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
        bad = [a_ for a_ in args if any(x in a_ for x in ("round", "iter", "ratio", "blend", "seed", "thresh", "fold", "-tag", "base", "name", "cell",
                                                          "lr", "rate", "col", "src", "min", "clip", "late", "hour"))]
        assert not bad, f"cv3_p20.py: 설정·비율·기준을 바꾸는 인자 {bad}"
        mods = []
        for n in ast.walk(tree):
            mods += [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and "smp.csv" in n.value and "train" not in n.value:
                mods.append(n.value)
        assert not [m for m in mods if m.split(".")[0] in ("xgboost", "torch", "http", "urllib", "socket", "requests", "ssl") or "smp.csv" in m], "cv3_p20.py: 금지 import·경로"
        g2 = P.feats_for(C3_.g2_cfg_plan())
        assert (N.LGB_ROUNDS, N.CB_ITERS, N.LR, N.N_T, N.RULE_COMMIT, N.P13_MEAN_M, N.STG_TAG, N.CBG_TAG, N.STM_TAG, N.CBM_TAG, N.DET_CELL, N.DET_SEED,
                N.SCREEN_MEAN_THR, N.SCREEN_F2_MAX, N.SCREEN_CELLS, N.STAGE2_CELLS) == \
               (1800, 2400, 0.06, 164, "25898a1", 128.834, "E4csF1G2dsg", "E4csF1G2cbg", "E4csF1G2dsm", "E4csF1G2cbm", ("S1", "fold2"), 2024,
                -300_000.0, 300_000.0, [("S1", "fold2"), ("S1", "fold3")], [("S2", "fold2"), ("S2", "fold3")]), "고정값"
        assert N.FEATS_SHA_T == C3_.feats_sha(g2 + ["gefs_kt"]) == "a5874ceddcc2cc64d99210d6d1a22b5a7a812637be07771f26b877933343fcd2", "164열 해시"
        assert N.G5_RULE_M == {("S1", "fold2"): 0.175, ("S1", "fold3"): -1.454, ("S2", "fold2"): -0.978, ("S2", "fold3"): -1.665}, "G5 칸별 참고값"
        assert P.N_ROUNDS == 600 and P.LGB_PARAMS["learning_rate"] == 0.06, "기본값"
        with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            text = fh.read()
        assert all(x in text for x in N.RULE_TEXTS), "CLAUDE.md [P20] 문구"
        assert N.STAGE2_TEXT in N.rule_block(text, N.RULE_KEY2, "[P20-SUB]") and N.SUB_APPROVAL in N.rule_block(text, "[P20-SUB]", "[P20-LB]"), "사전 승인 문구 위치"
        for name in ("pipeline.py", "train_final.py", "cv3.py", "run_all.py", "cv3_seedsets.py", "check_availability.py", "validators.py", "cv3_p3.py", "cv3_p8.py",
                     "cv3_p13.py", "make_p13_submission.py", "cv3_p14.py", "cv3_g5.py", "gefs_features.py", "fetch_gefs_avg.py", "leakcheck.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                t2 = ast.parse(fh.read())
            for n in ast.walk(t2):
                mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                assert not {"cv3_p20", "make_p20_submission"} & {m.split(".")[0] for m in mods}, f"{name}가 P20 모듈을 불러옴"
        return passed("1800·2400·학습률 0.06·164열 해시·태그·기준 P13(128.834M)·문턱 −0.3M·+0.3M·1단계·2단계 칸·결정성 칸 고정, 바꾸는 인자 없음, "
                      "CLAUDE.md 문구(2단계·제출 사전 승인 포함)와 같음, 공통 경로·[G5] 모듈이 P20 모듈을 불러오지 않음, xgboost·torch·네트워크·평가 SMP 없음")
    record("P20: 고정값·인자 없음·경로 불변", "통과", fixed)


def p21_tests() -> None:
    import ast
    import cv3_p21 as N
    import make_p21_submission as MK
    import features as FT_

    def geom():
        e0 = np.array([-0.1, 0.0, 0.1, -0.1, -4.9, -5.0, 0.0, -1.0, -2.5])
        e1 = np.array([3.0, 0.1, 5.0, -0.2, -6.0, -6.0, -1.0, 0.0, 4.9])
        eve, morn = N.cond("eve", e0, e1), N.cond("morn", e0, e1)
        assert eve.tolist() == [True, True, False, False, False, False, False, False, True], f"저녁 조건 {eve.tolist()}"
        assert morn.tolist() == [False, False, False, True, True, False, True, False, False], f"아침 조건 {morn.tolist()}"
        assert not (eve & morn).any(), "저녁·아침 겹침"
        assert N.cell_bin("eve", e0, np.array([0.1, 4.99, 5.0, 12.3, 0, 0, 0, 0, 9.9])).tolist()[:4] == [0, 0, 1, 2], "저녁 5° 구간"
        assert N.cell_bin("morn", np.array([-4.9, -0.5, 0.0, -1.0]), np.zeros(4)).tolist() == [-5, -1, 0, -1], "아침 1° 구간"
        ll = pd.DataFrame({"lat": [36.0], "lon": [127.5]}, index=["X"])
        ts = pd.Series(pd.date_range("2024-06-15 14:00", periods=10, freq="h", tz="Asia/Seoul"))
        a = N.elev(ts, ["X"] * 10, ll, 1)
        b = FT_.solar(pd.DatetimeIndex(ts) - pd.Timedelta(hours=1), np.full(10, 36.0), np.full(10, 127.5))[0].astype("float64")
        assert np.array_equal(a, b), "elev = features.solar(ts − 1시간)"
        return passed("저녁 = 고도(ts) ≤ 0 ∧ 고도(ts−1h) > 0, 아침 = −5° < 고도(ts) ≤ 0 ∧ 상승(−5° 정확히 제외), 겹침 없음, 저녁 floor(e1 ÷ 5)·아침 floor(e0 ÷ 1), elev = features.solar")
    record("P21: 고도 조건·칸", "통과", geom)

    def stats_():
        assert N.wmedian(np.array([3.0, 1.0, 2.0]), np.ones(3)) == 2.0 and N.wmedian(np.array([1.0, 2.0]), np.ones(2)) == 1.0, "가중 중앙값(절반 이상이 처음 되는 값)"
        assert N.wmedian(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 5.0])) == 3.0, "가중치"
        ll = pd.DataFrame({"lat": [36.0, 36.0], "lon": [127.5, 127.5]}, index=["A", "B"])
        ts = pd.date_range("2024-06-10 00:00", "2024-06-20 23:00", freq="h", tz="Asia/Seoul").as_unit("us").append(
            pd.date_range("2024-12-10 00:00", "2024-12-20 23:00", freq="h", tz="Asia/Seoul").as_unit("us"))
        gen = pd.DataFrame({"site_id": np.repeat(["A", "B"], len(ts)), "ts": np.tile(ts, 2), "energy": 5.0})
        gen["ts"] = pd.to_datetime(gen.ts).dt.as_unit("us")
        end = pd.Timestamp("2024-12-20 00:00", tz="Asia/Seoul")
        rows = N.stat_rows(gen, end, "eve", ll)
        assert len(rows) > 0 and rows.ts.dt.hour.isin(range(15, 23)).all() and (rows.ts < end).all(), "저녁 통계 행"
        assert set(rows.m.unique()) == {6, 12} and (rows.b >= 0).all(), "칸"
        cap = pd.Series({"A": 100.0, "B": 50.0})
        smp = pd.Series(100.0, index=pd.DatetimeIndex(rows.ts.unique()))
        smp.iloc[0] = np.nan
        st, tab = N.stat_table(rows, smp, cap)
        assert set(st) == {(int(m), int(b)) for m, b in zip(rows.m, rows.b)} and all(abs(v - 0.05) < 1e-12 or abs(v - 0.1) < 1e-12 for v in st.values()), f"값 {st}"
        assert int(tab.n_rows.sum()) == len(rows) - int((rows.ts == smp.index[0]).sum()), "가중치 NaN 행 제외"
        st2, _ = N.stat_table(N.stat_rows(gen.assign(energy=500.0), end, "eve", ll), smp, cap)
        assert all(v == 1.2 for v in st2.values()), "이용률 1.2로 자름"
        rm = N.stat_rows(gen, end, "morn", ll)
        assert len(rm) > 0 and rm.ts.dt.hour.isin(range(3, 11)).all() and (rm.b <= 0).all() and (rm.b >= -5).all(), "아침 통계 행"
        return passed("가중 중앙값 = 진단 Q wmedian, 통계 행은 ts < 끝·고도 조건·저녁 ts 시 15~22·아침 3~10, 칸 (월, 구간), 가중치 NaN 행 제외, 이용률 0~1.2")
    record("P21: 가중 중앙값·통계 표", "통과", stats_)

    def add_():
        rng = np.random.default_rng(21)
        n, nb = 400, 30
        site = np.where(rng.random(n) < 0.3, 0.0, rng.uniform(0, 50, n))
        pos = rng.integers(0, nb, n)
        B = np.bincount(pos, weights=site, minlength=nb)
        ok = (site == 0) & (rng.random(n) < 0.7)
        val = np.where(ok, rng.uniform(0, 3, n), 0.0)
        new = site.copy()
        new[ok] = val[ok]
        add = N.fill_add(nb, pos, val, ok)
        assert np.abs((B + add) - np.bincount(pos, weights=new, minlength=nb)).max() < 1e-9, "B′ = 바꾼 뒤 묶음 합"
        assert np.array_equal((B + add)[add == 0], B[add == 0]), "바꾼 행 없는 묶음은 그대로"
        assert N.lookup({(6, 0): 0.1}, np.array([6]), np.array([0])).tolist() == [0.1] and np.isnan(N.lookup({(6, 0): 0.1}, np.array([6]), np.array([1]))).all(), "칸 없음 NaN"
        return passed("B + 바꾼 행 값 묶음 합 = 발전소 값을 바꾼 뒤 묶음 합(바꾼 행은 0이던 행), 바꾼 행 없는 묶음은 B 그대로, 통계 없는 칸은 NaN(0 유지)")
    record("P21: 묶음 더하기", "통과", add_)

    def gates():
        c = [(s, f) for f in N.JUDGE for s in N.RUN_SETS]
        base = {x: 100.0 for x in c}
        assert N.morning_included(base, {x: 99.0 for x in c}) and not N.morning_included(base, {x: 100.0 for x in c}), "같으면 저녁만"
        assert not N.morning_included(base, {("S1", "fold2"): 99.0, ("S2", "fold2"): 99.0, ("S1", "fold3"): 101.0, ("S2", "fold3"): 100.0}), "한 fold라도 아니면 저녁만"
        assert N.morning_included(base, {("S1", "fold2"): 99.0, ("S2", "fold2"): 100.5, ("S1", "fold3"): 99.0, ("S2", "fold3"): 99.0}), "두 세트 평균"
        g = N.gate
        assert g("리더보드 후보", [], {"fold2": -1.0, "fold3": -1.0}, 9) and not g("차이 없음(유지)", [], {"fold2": -1.0, "fold3": -1.0}, 9), "리더보드 후보만"
        assert not g("리더보드 후보", ["fold3"], {"fold2": -1.0, "fold3": -1.0}, 9) and not g("리더보드 후보", [], {"fold2": 0.0, "fold3": -1.0}, 9), "가드·두 fold < 0"
        assert not g("리더보드 후보", [], {"fold2": -1.0, "fold3": -1.0}, 2) and g("리더보드 후보", [], {"fold2": -1.0, "fold3": -1.0}, 3), "남은 2회 이하"
        lg = pd.DataFrame({"experiment": [N.MEMO], "change": ["… 아침 포함 예 (…). Q1c 대조 통과. [P21-SUB] 생성 조건 충족(…)"]})
        assert MK.decision(lg)[:2] == (True, True), "memo 읽기 (충족·아침 포함)"
        assert MK.decision(lg.assign(change="아침 포함 아니오 [P21-SUB] 생성 조건 불충족"))[:2] == (False, False), "memo 읽기 (불충족)"
        assert MK.decision(lg.iloc[:0])[0] is False, "memo 없음"
        return passed("아침 포함 = 두 fold 모두 두 세트 평균 W 감소(같으면 저녁만), 생성 조건 = 리더보드 후보 + 가드 위반 없음 + 두 fold ΔW < 0 + 남은 제출 3회 이상, A 기준 없음, memo 읽기")
    record("P21: 아침 포함 결정·생성 조건", "통과", gates)

    def fixed():
        assert N.Q1C == {("S1", "fold2"): -128_393.0, ("S2", "fold2"): -128_289.0, ("S1", "fold3"): -271_194.0, ("S2", "fold3"): -272_061.0} and N.Q1C_TOL == 1000.0, "Q1c"
        assert N.UCLIP == 1.2 and N.RULE_COMMIT == "402795d" and N.GEN_SHA.startswith("A2C334A5") and MK.SITES10_SHA.startswith("E4302986") and MK.F10_SHA.endswith("801B"), "고정값"
        assert MK.NAME == "e4csfxgrdcmw5_mirror" and MK.DG_NAME == "e4csfxgrdcmw5_mirror_dg" and MK.REF_MWH == 60042.9 and MK.NIGHT0 == (22, 23, 0, 1, 2, 3, 4, 5), "제출 이름·기준"
        with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            text = fh.read()
        assert all(x in text for x in N.RULE_TEXTS), "CLAUDE.md [P21] 문구"
        i, j = text.find("[P21-SUB] (2026-11-11 02:43"), text.find("[P21-LB] (2026-11-11 02:43")
        assert 0 <= i < j and N.SUB_APPROVAL in text[i:j] and N.SUB_TEXT in text[i:j], "생성 조건·사전 승인 위치"
        for name in ("pipeline.py", "train_final.py", "cv3.py", "run_all.py", "cv3_seedsets.py", "cv3_p13.py", "make_p13_submission.py", "make_dg_submission.py", "cv3_p8.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                t2 = ast.parse(fh.read())
            for n in ast.walk(t2):
                mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                assert not {"cv3_p21", "make_p21_submission"} & {m.split(".")[0] for m in mods}, f"{name}가 P21 모듈을 불러옴"
        for name in ("cv3_p21.py", "make_p21_submission.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                src = fh.read()
            assert "raw/smp.csv" not in src and "import lightgbm" not in src and "import catboost" not in src and "import torch" not in src, f"{name}: 평가 SMP·학습 패키지"
        return passed("Q1c 대조 값·1,000원·이용률 상한·해시·이름 고정, CLAUDE.md [P21] 문구(생성 조건·사전 승인 위치) 같음, 공통 경로가 P21 모듈을 불러오지 않음, 평가 SMP·학습 패키지 없음")
    record("P21: 고정값·문구·경로 불변", "통과", fixed)


# ---------------------------------------------------------------- 학습 가중치
def weight_tests() -> None:
    smp = P.load_smp_train()
    ts = pd.Series(pd.date_range("2023-01-01 12:00", "2024-01-01 12:00", freq="D", tz="Asia/Seoul").as_unit("us"))
    x = pd.DataFrame({"ts": ts, "cap": 100.0})
    base = P.weights(x, "smpkcap", smp)

    def same():
        assert np.array_equal(P.train_weights(x, E4, smp), base), "recency_hl 없을 때 가중치가 기존과 다름"
        return passed()
    record("가중치: recency_hl 없으면 기존과 같음", "통과", same)

    def half():
        r = P.train_weights(x, {**E4, "recency_hl": 365}, smp) / base
        assert abs(r[0] - 0.5) < 1e-12 and abs(r[-1] - 1.0) < 1e-12, f"1년 전 {r[0]}, 최신 {r[-1]}"
        return passed(f"1년 전 {r[0]:.4f}배, 최신 {r[-1]:.4f}배")
    record("가중치: 반감기 365일이면 1년 전 행 0.5배, 최신 행 1배", "통과", half)


def import_test():
    import importlib
    for m in MODULES:
        try:
            importlib.import_module(m)
        except Exception as e:                       # 불러오기 오류(이름 오류 등)는 모두 실패로
            return "실패", f"{m}: {type(e).__name__}: {e}"
    return passed(f"{len(MODULES)}개")


def _grib1(vals: np.ndarray, X: np.ndarray, *, la1=38.8, lo1=125.2, di=0.4, dj=0.4, table=128, param=169, run=None, step=33, tri=0, D=0, E=0,
           nbits=16, R_bytes=b"\x00\x00\x00\x00", edition=1, flag=0x80, scan=0, bflag=0, unit=1) -> bytes:
    """[P22 selftest] 합성 GRIB1 메시지 (단순 압축, 위경도 격자). X = 압축 정수, vals는 모양만 쓴다."""
    import datetime as dt_
    run = run or dt_.datetime(2023, 1, 15, 12)
    nj, ni = vals.shape

    def sm(v, n):
        return ((abs(v) | (1 << (8 * n - 1))) if v < 0 else v).to_bytes(n, "big")
    pds = bytearray(28)
    pds[0:3] = (28).to_bytes(3, "big")
    pds[3], pds[7], pds[8] = table, flag, param
    pds[12], pds[13], pds[14], pds[15], pds[16] = run.year % 100 or 100, run.month, run.day, run.hour, run.minute
    pds[17], pds[18], pds[19], pds[20] = unit, step, 0, tri
    pds[24] = (run.year - 1) // 100 + 1
    pds[26:28] = sm(D, 2)
    gds = bytearray(32)
    gds[0:3] = (32).to_bytes(3, "big")
    gds[5] = 0
    gds[6:8], gds[8:10] = ni.to_bytes(2, "big"), nj.to_bytes(2, "big")
    gds[10:13], gds[13:16] = sm(round(la1 * 1000), 3), sm(round(lo1 * 1000), 3)
    gds[16] = 0x80
    gds[17:20], gds[20:23] = sm(round((la1 - dj * (nj - 1)) * 1000), 3), sm(round((lo1 + di * (ni - 1)) * 1000), 3)
    gds[23:25], gds[25:27], gds[27] = round(di * 1000).to_bytes(2, "big"), round(dj * 1000).to_bytes(2, "big"), scan
    bits = "".join(format(int(x), f"0{nbits}b") for x in X.ravel())
    bits += "0" * (-len(bits) % 8)
    data = int(bits, 2).to_bytes(len(bits) // 8, "big") if bits else b""
    bds = bytearray(11) + data
    bds[0:3] = len(bds).to_bytes(3, "big")
    bds[3], bds[4:6], bds[6:10], bds[10] = bflag, sm(E, 2), R_bytes, nbits
    body = bytes(pds) + bytes(gds) + bytes(bds) + b"7777"
    return b"GRIB" + (8 + len(body)).to_bytes(3, "big") + bytes([edition]) + body


def p22_tests(train_src: dict) -> None:
    import ast, datetime as dt_
    import cv3_p22 as N
    import cv3_p13 as N13_
    import cv3_p3 as C3_
    import cams_grib as CG_
    import cams_features as CF_
    from cv3_p2 import dg_apply

    def gate_blend():
        sp = N.screen_pass
        assert sp(-300_001.0, 300_000.0) and not sp(-300_000.0, 0.0) and not sp(-299_999.0, -1e6), "평균 문턱 (< −0.3M, 경계 불통과)"
        assert sp(-2e6, 300_000.0) and not sp(-2e6, 300_001.0), "fold2 문턱 (≤ +0.3M, 경계 통과)"
        rng = np.random.default_rng(22)
        S, C = rng.uniform(0, 100, 40), rng.uniform(0, 100, 40)
        t = rng.uniform(2.0, 5.0, 40)
        a1 = dg_apply(C3_.blend(S, C), -0.005, t, 4.0)
        a2 = C3_.blend(dg_apply(S, -0.005, t, 4.0), dg_apply(C, -0.005, t, 4.0))
        assert np.allclose(C3_.blend(S, C), 0.5 * S + 0.5 * C, rtol=0, atol=1e-12) and np.abs(a1 - a2).max() < 1e-9 and C3_.BLEND_WEIGHT == 0.5, "50:50 결합·DG 순서"
        return passed("평균 −300,001원·fold2 +300,000원 통과, 평균 −300,000원 이상·fold2 +300,001원 불통과, 0.5 × 학생e + 0.5 × CatBooste = cv3_p3.blend, 결합 뒤 DG = DG 뒤 결합")
    record("P22: 문턱·50:50 결합", "통과", gate_blend)

    def leak():
        g2 = C3_.g2_cfg_plan()
        cfg_t = N.e_cfg(g2)
        ft = N.check_feats_t(cfg_t, g2)
        assert ft[-2:] == N.COLS == ["cams_kt", "cams_tcc"] and len(ft) == 165 and C3_.feats_sha(ft) == N.FEATS_SHA_T, "165열"
        kinds = P.kind_map_for(cfg_t)
        assert not LC.kind_problems(N.COLS, kinds) and all(LC.kinds_of(kinds[c]) == ("external_cams",) for c in N.COLS), "종류 등록"
        assert all(cfg_t["extra_src"][c] == -1020 for c in N.COLS) and "external_cams" in LC.EXTERNAL_KINDS and "external_cams" in LC.ALLOWED_KINDS, "원천 시각·F4 대상"
        TR = {"src": train_src}
        P.check_no_leak(ft, cfg_t, TR, None, where="selftest P22")
        N.leak_negative(ft, cfg_t, TR, None)                       # 열마다 원천 시각 −419분이면 실패해야 통과
        for c in N.COLS:
            try:
                P.check_no_leak(ft, {**cfg_t, "extra_kind": {**cfg_t["extra_kind"], c: ("actual_energy",)}}, TR, None, where="selftest P22 금지 종류")
            except AssertionError:
                pass
            else:
                return "다름", f"{c}를 actual_energy로 등록한 cfg를 통과시킴"
        for bad in ({**cfg_t, "extra": list(cfg_t["extra"])[:-2] + ["cams_tcc", "cams_kt"]}, g2):
            try:
                N.check_feats_t(bad, g2)
            except ValueError:
                pass
            else:
                return "다름", "열 구성·순서가 다른 cfg를 통과시킴"
        try:
            N.e_cfg(cfg_t)
        except ValueError:
            pass
        else:
            return "다름", "CAMS 열을 두 번 붙임"
        return passed("cams_kt·cams_tcc 원천 −1020·종류 external_cams(F4 대상) 누출 검사 통과, 열마다 원천 −419·actual_energy는 실패, 165열 해시 = 규칙 값, 순서 바뀜·중복은 실패")
    record("P22: 누출·종류 등록·165열 해시", "통과", leak)

    def grib():
        rng = np.random.default_rng(5)
        X = rng.integers(0, 2 ** 16, size=(15, 13))
        vals = np.zeros((15, 13))
        m1 = _grib1(vals, X, table=228, param=129, step=40, D=1, E=-3, R_bytes=bytes.fromhex("41100000"))   # R = 1.0
        o = CG_.decode(m1)
        want = (1.0 + X * 2.0 ** -3) / 10.0
        assert o["pid"] == 228129 and o["step"] == 40 and o["run"] == dt_.datetime(2023, 1, 15, 12) and o["values"].shape == (15, 13), "머리 정보"
        assert np.array_equal(o["values"], want.astype("float64")), "값 = (R + X·2^E) ÷ 10^D"
        lat, lon = CG_.grid_axes(o)
        assert np.isclose(lat[0], 38.8) and np.isclose(lat[-1], 33.2) and np.isclose(lon[0], 125.2) and np.isclose(lon[-1], 130.0), "축 (북→남, 서→동)"
        assert int(CG_.box_mask(lat, lon).sum()) == 195, "사각형 195점"
        m2 = _grib1(vals, X, param=164, step=41, tri=0)
        assert [x["pid"] for x in map(CG_.decode, CG_.messages(m1 + m2))] == [228129, 164], "메시지 나누기"
        for bad, why in ((_grib1(vals, X, edition=2), "GRIB2"), (_grib1(vals, X, flag=0xC0), "비트맵"), (_grib1(vals, X, scan=64), "주사 방식"),
                         (_grib1(vals, X, bflag=0x40), "복잡 압축"), (_grib1(vals, X, tri=113), "시간 범위"), (_grib1(vals, X, unit=0), "시간 단위")):
            try:
                CG_.decode(bad)
            except ValueError:
                continue
            return "다름", f"{why} 메시지를 받음"
        try:
            CG_.messages(m1 + b"xx" + m2)
        except ValueError:
            pass
        else:
            return "다름", "메시지 사이 잡음을 받음"
        return passed("합성 GRIB1: pid 228129·예보 시간·실행 시각, 값 = (R + X·2^E) ÷ 10^D (E·D 음수 포함, R IBM 실수), 축 북→남·서→동·195점, "
                      "GRIB2·비트맵·주사 방식 64·복잡 압축·알 수 없는 시간 범위·시간 단위·사이 잡음은 거부")
    record("P22: GRIB1 해독기", "통과", grib)

    def features():
        run = dt_.date(2024, 3, 1)
        box = np.ones((2, 2), dtype=bool)
        V = {}
        for s in CG_.STEPS:                                  # ssrd 시간 평균 F(L) = L W/m², ssrdc 100 W/m², tcc(s) = s/100
            V[(run, 169, s)] = np.full((2, 2), 3600.0 * sum(range(1, s + 1)))
            V[(run, 228129, s)] = np.full((2, 2), 3600.0 * 100 * s)
            V[(run, 164, s)] = np.full((2, 2), s / 100.0)
        r = CF_.run_hours(V, run, box)
        L = np.arange(33, 48)
        assert r.shape == (15, 3) and np.allclose(r[:, 0], L) and np.allclose(r[:, 1], 100.0) and np.allclose(r[:, 2], (2 * L - 1) / 200), "run_hours (L 33~47)"
        V2 = dict(V)
        V2[(run, 169, 40)] = V2[(run, 169, 39)] - 7200.0         # 줄어드는 누적 → 그 시간 0, 다음 시간 큼
        r2 = CF_.run_hours(V2, run, box)
        assert r2[40 - 33, 0] == 0.0 and r2[39 - 33, 0] >= 0, "음수 일사는 격자점에서 0"
        day = run + dt_.timedelta(days=2)
        t = CF_.make_table([day], [r])
        ts = pd.DatetimeIndex([pd.Timestamp(day).tz_localize("Asia/Seoul") + pd.Timedelta(hours=h) for h in range(1, 25)]).as_unit("us")
        c = CF_.cams_columns(ts, t)
        h = np.arange(1, 25)
        ok = (h >= 6) & (h <= 20)
        kt_want = np.minimum((27 + h[ok]) / np.maximum(100.0, 50.0), 3.0)
        assert np.allclose(c["cams_kt"][ok], kt_want, atol=1e-6) and np.allclose(c["cams_tcc"][ok], (2 * (27 + h[ok]) - 1) / 200, atol=1e-6), "L = 27 + h"
        assert np.isnan(c["cams_kt"][~ok]).all() and np.isnan(c["cams_tcc"][~ok]).all(), "h 6~20 밖 NaN"
        assert np.array_equal(np.isnan(c["cams_kt"]), CF_.expected_nan(ts)), "expected_nan = 실제 결측"
        far = pd.DatetimeIndex([pd.Timestamp("2021-01-18 12:00", tz="Asia/Seoul"), pd.Timestamp("2026-06-01 12:00", tz="Asia/Seoul"),
                                pd.Timestamp("2021-01-19 12:00", tz="Asia/Seoul")]).as_unit("us")
        assert CF_.expected_nan(far).tolist() == [True, True, False], "받은 실행 범위 밖 대상일 NaN"
        rr = r.copy()
        rr[:, 1] = 10.0                                       # 분모 10 → 하한 50
        k2 = CF_.cams_columns(ts, CF_.make_table([day], [rr]))["cams_kt"][ok]
        assert np.allclose(k2, (27 + h[ok]) / 50.0, atol=1e-6), "분모 하한 50"
        rr[:, 0] = 1000.0                                     # 1000 ÷ 50 = 20 → 상한 3.0
        k3 = CF_.cams_columns(ts, CF_.make_table([day], [rr]))["cams_kt"][ok]
        assert np.allclose(k3, 3.0), "상한 3.0"
        fr = pd.DataFrame({"ts": ts, "site_id": "PV1", "gfs_kt": 0.0, **{g: 0.0 for g in CF_.G2_FEATS}})
        FR = {17: fr.copy()}
        src = CF_.attach_p22(FR, t, "selftest")
        assert list(FR[17].columns[-2:]) == CF_.P22_FEATS and src == {"cams_kt": -1020, "cams_tcc": -1020}, "붙이기·원천 시각"
        try:
            CF_.attach_p22(FR, t, "selftest 중복")
        except AssertionError:
            pass
        else:
            return "다름", "CAMS 열을 두 번 붙임"
        assert CF_.CAMS_MANIFEST_SHA256 is None or len(CF_.CAMS_MANIFEST_SHA256) == 64, "manifest 해시 자리"
        return passed("run_hours: 누적 차분 ÷ 3600(격자점 음수는 0)·tcc 앞뒤 평균, 행 = L 33~47, ts 시 h ↔ L = 27 + h, h 6~20 밖 NaN = expected_nan, "
                      "받은 실행 범위 밖 대상일 NaN, kt 하한 50·상한 3.0, attach_p22 열 순서·원천 −1020·중복 거부")
    record("P22: CAMS 열 계산·결측 설계", "통과", features)

    def fetch_plan():
        ms = CG_.months()
        n = sum((l - f).days + 1 for f, l in ms)
        req = CG_.request_for(*ms[0])
        assert len(ms) == 65 and ms[0] == (dt_.date(2021, 1, 17), dt_.date(2021, 1, 31)) and ms[-1] == (dt_.date(2026, 5, 1), dt_.date(2026, 5, 29)), "달 65개"
        assert n == len(CG_.run_days()) == CF_.N_RUNS == 1959, "실행 1,959회"
        assert req == {"variable": list(CG_.VARS), "date": ["2021-01-17/2021-01-31"], "time": ["12:00"], "leadtime_hour": [str(s) for s in range(32, 48)],
                       "type": ["forecast"], "data_format": "grib", "area": [39, 125, 33, 130]}, "요청 내용"
        assert max((l - f).days + 1 for f, l in ms) * len(CG_.VARS) * len(CG_.STEPS) <= 1488 < 10000, "요청 비용 ≤ 1,488 (한도 10,000)"
        assert CG_.SRC_MIN == -1020 == 22 * 60 - 2 * 1440 + 9 * 60, "원천 시각 = D-2 22:00 UTC"
        return passed("달 65건(2021-01-17~2026-05-29 실행 1,959회), 요청 = 변수 3·12 UTC·예보 시간 32~47·grib·사각형, 비용 ≤ 1,488, 원천 −1020 = D-2 22:00 UTC")
    record("P22: 받기 계획", "통과", fetch_plan)

    def fetch_chunks():
        import fetch_cams as FC_
        ms = CG_.months()
        rng = {FC_.month_key(f): (f, l) for f, l in ms}
        for todo in (ms, ms[35:], ms[36:]):
            g = FC_.group_chunks(todo)
            flat = [x for _, c in g for x in c]
            assert flat == list(todo), "남은 달을 순서대로 한 번씩"
            for k, c in g:
                assert 1 <= len(c) <= FC_.CHUNK_MONTHS and FC_.req_cost(c[0][0], c[-1][1]) <= FC_.COST_LIMIT, "6달·비용 한도"
                assert all(c[i][1] + dt_.timedelta(days=1) == c[i + 1][0] for i in range(len(c) - 1)), "이어진 달"
                assert FC_.key_months(k, rng) == c, "키 ↔ 달 목록"
        g36 = FC_.group_chunks(ms[36:])
        assert [k for k, _ in g36] == ["202401-202406", "202407-202412", "202501-202506", "202507-202512", "202601-202605"], "2024-01 뒤 묶음 5건"
        assert max(FC_.req_cost(c[0][0], c[-1][1]) for _, c in FC_.group_chunks(ms)) == 8832, "최대 비용 8,832"
        assert FC_.group_chunks([ms[0], ms[2]]) == [("202101", [ms[0]]), ("202103", [ms[2]])] and FC_.key_months("202312", rng) == [ms[35]], "끊긴 달·달 키"
        vals = np.zeros((2, 2))
        runs = [dt_.datetime(2024, 1, 31, 12), dt_.datetime(2024, 2, 1, 12)]
        msgs = [(r, _grib1(vals, np.full((2, 2), i % 65536), table=128 if pid != 228129 else 228, param=pid % 1000, run=r, step=s))
                for i, (pid, s, r) in enumerate((pid, s, r) for pid in CG_.VARS.values() for s in CG_.STEPS for r in runs)]
        msgs = msgs[1::2] + msgs[0::2]                     # 실행이 섞인 순서
        sub = [(dt_.date(2024, 1, 31), dt_.date(2024, 1, 31)), (dt_.date(2024, 2, 1), dt_.date(2024, 2, 1))]
        blob = b"".join(m for _, m in msgs)
        parts, n = FC_.split_by_month(blob, sub)
        assert n == 96 and sorted(parts) == ["202401", "202402"], "메시지 96개·달 2개"
        for k, r in (("202401", runs[0]), ("202402", runs[1])):
            assert parts[k] == b"".join(m for rr, m in msgs if rr == r), f"{k} = 그 달 메시지를 원래 순서대로 이음"
        assert sum(map(len, parts.values())) == len(blob), "바이트 합"
        for bad, why in ((b"".join(m for _, m in msgs[:-1]), "빠진 메시지"), (blob + msgs[0][1], "겹친 메시지")):
            try:
                FC_.split_by_month(bad, sub)
            except ValueError:
                continue
            return "다름", f"{why}를 받음"
        try:
            FC_.split_by_month(blob, sub[:1])
        except ValueError:
            pass
        else:
            return "다름", "요청 밖 달을 받음"
        return passed("묶음: 남은 달을 순서대로 6달·비용 ≤ 10,000(최대 8,832)·이어진 달끼리, 2024-01 뒤 5건, 키 ↔ 달 목록. 나누기: 실행이 섞인 합성 메시지 96개를 "
                      "달별로 원래 순서대로 이음, 바이트 합 같음, 빠진·겹친 메시지·요청 밖 달은 거부")
    record("P22: 묶음 받기·달 나누기", "통과", fetch_chunks)

    smp = P.load_smp_train()
    cfg = {**E4, "target": "cs", "extra": list(N.COLS), "extra_src": {c: CF_.P22_SRC_MIN for c in N.COLS}, "extra_kind": dict(CF_.P22_KINDS)}
    F, gen, start, end = p3_frames(train_src, cfg)
    ts = F[17].ts
    tr_mask = (ts < start).to_numpy()
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    real = P.fit

    def lgb_path():
        p1, m, feats, _, imp = N.train_one("lgb", {**cfg, "n_rounds": 30}, F, PR, tr_mask, smp, 7, total=30)
        p2 = N.train_one("lgb", {**cfg, "n_rounds": 30}, F, PR, tr_mask, smp, 7, total=30)[0]
        a = P.train_predict({**cfg, "n_rounds": 30, "params": {"seed": 7}}, F, PR, tr_mask, smp)
        assert P.fit is real, "fit 복귀"
        assert feats[-2:] == N.COLS and np.array_equal(p1, a) and N.arr_sha(p1) == N.arr_sha(p2), "학생e 경로 ≠ 직접 학습, 또는 같은 시드 2회가 다름"
        assert set(imp) == set(N.COLS) and all(0.0 <= v["share"] <= 1.0 and 1 <= v["rank"] <= v["n"] == len(feats) for v in imp.values()), f"중요도 {imp}"
        for bad_cfg, tot in (({**cfg, "n_rounds": 30}, 40), ({**cfg, "n_rounds": 30, "extra": ["cams_tcc", "cams_kt"]}, 30)):
            try:
                N.train_one("lgb", bad_cfg, F, PR, tr_mask, smp, 7, total=tot)
            except ValueError:
                pass
            else:
                return "다름", "라운드가 다르거나 끝 두 열이 규칙 순서가 아닌 학습을 통과시킴"
            assert P.fit is real, "예외 뒤 fit 복귀"
        return passed("학생e 경로(시드만 덮어씀) = 직접 학습(바이트 같음), 같은 시드 2회 값 해시 같음, 끝 두 열 cams_kt·cams_tcc, 두 열 중요도, 라운드 불일치·열 순서 바뀜은 실패, fit 복귀")
    record("P22: 학생e 학습 경로·설정 확인·결정성 (LightGBM)", "통과", lgb_path)

    def cb_path():
        p1, m, feats, _, imp = N.train_one("cb", cfg, F, PR, tr_mask, smp, 7, total=20)
        p2 = N.train_one("cb", cfg, F, PR, tr_mask, smp, 7, total=20)[0]
        b = C3_.train_predict_cb(cfg, F, PR, tr_mask, smp, 7, fit_fn=lambda X, y, w, sd: N13_.cb_fit_m(X, y, w, sd, iterations=20))[0]
        assert P.fit is real and C3_.CB_PARAMS["iterations"] == 1200 and C3_.CB_PARAMS["learning_rate"] == 0.06, "fit 복귀·기본 설정"
        assert feats[-2:] == N.COLS and np.abs(p1 - b).max() <= 1e-6 and N.arr_sha(p1) == N.arr_sha(p2), "CatBooste 경로 ≠ 직접 학습, 또는 같은 시드 2회가 다름"
        bad = C3_.resolved_problems(C3_.model_params(m), {**C3_.CB_RESOLVED, "iterations": 20, "random_seed": 7})
        assert not bad and m.tree_count_ == 20 and set(imp) == set(N.COLS), f"CatBoost 설정 {bad}"
        return passed("CatBooste 경로(P3 설정, 반복 수만) = 직접 학습, 같은 시드 2회 값 해시 같음, 실제 설정 = P3, 끝 두 열 CAMS, CB_PARAMS 그대로, fit 복귀")
    record("P22: CatBooste 학습 경로·설정 확인·결정성", "통과", cb_path)

    def gate():
        rows = []
        for s_, f_, dd in (("S1", "fold2", -0.5), ("S1", "fold3", -0.3), ("S2", "fold2", -0.4), ("S2", "fold3", -0.2)):
            rows += [{"experiment": f"cv3p13:P13:{s_}:{f_}", "change": "", "val_W": 100e6}, {"experiment": f"cv3p22:P22:{s_}:{f_}", "change": "", "val_W": 100e6 + dd * 1e6}]
        memo = "… 판정 v2 fold2·3 → 차이 없음(유지), 최종 차이 없음(유지). A -0.350M, 가드 위반 없음. ΔW …"
        lg = pd.DataFrame(rows + [{"experiment": N.MEMO, "change": memo, "val_W": "NA"}])
        ok1, t1 = N.gate_from_log(lg, remaining=8)
        ok2, _ = N.gate_from_log(lg, remaining=5)
        ok3, _ = N.gate_from_log(lg.assign(change=lg.change.str.replace("가드 위반 없음", "가드 위반 fold2")), remaining=8)
        ok4, _ = N.gate_from_log(lg[lg.experiment != N.MEMO], remaining=8)
        assert ok1 and "A -0.350M" in t1 and "P22 − P13" in t1 and not ok2 and not ok3 and not ok4, f"{ok1} {ok2} {ok3} {ok4} {t1}"
        return passed("A = 로그 4칸 (P22 − P13) 평균 −0.350M: 8회 남음(−0.3M) 충족, 5회 남음(−0.6M) 불충족, 가드 위반·memo 없음이면 불충족")
    record("P22: 생성 조건 계산", "통과", gate)

    def fixed():
        bad_mods = ("xgboost", "torch", "http", "urllib", "socket", "requests", "ssl", "cdsapi", "ecmwf", "multiurl")
        for fname in ("cv3_p22.py", "cams_features.py", "cams_grib.py"):
            with open(os.path.join(P.ROOT, "src", fname), encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            mods = []
            for n in ast.walk(tree):
                mods += [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and "smp.csv" in n.value and "train" not in n.value:
                    mods.append(n.value)
            assert not [m for m in mods if m.split(".")[0] in bad_mods or "smp.csv" in m], f"{fname}: 금지 import·경로 {mods}"
            if fname == "cv3_p22.py":
                args = [n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"]
                bad = [a_ for a_ in args if any(x in a_ for x in ("round", "iter", "ratio", "blend", "seed", "thresh", "fold", "-tag", "base", "name", "cell",
                                                                  "lr", "rate", "col", "src", "min", "clip", "step", "hour", "area"))]
                assert not bad, f"cv3_p22.py: 설정·비율·기준을 바꾸는 인자 {bad}"
        with open(os.path.join(P.ROOT, "src", "fetch_cams.py"), encoding="utf-8") as fh:
            ftree = ast.parse(fh.read())
        top = [x.name for n in ftree.body if isinstance(n, ast.Import) for x in n.names] + [n.module or "" for n in ftree.body if isinstance(n, ast.ImportFrom)]
        assert not [m for m in top if m.split(".")[0] in bad_mods], "fetch_cams: 접속 패키지는 함수 안에서만 불러옴"
        g2 = P.feats_for(C3_.g2_cfg_plan())
        assert (N.LGB_ROUNDS, N.CB_ITERS, N.LR, N.N_T, N.RULE_COMMIT, N.P13_MEAN_M, N.STE_TAG, N.CBE_TAG, N.STM_TAG, N.CBM_TAG, N.DET_CELL, N.DET_SEED,
                N.SCREEN_MEAN_THR, N.SCREEN_F2_MAX, N.SCREEN_CELLS, N.STAGE2_CELLS) == \
               (1800, 2400, 0.06, 165, "9422267", 128.834, "E4csF1G2dse", "E4csF1G2cbe", "E4csF1G2dsm", "E4csF1G2cbm", ("S1", "fold2"), 2024,
                -300_000.0, 300_000.0, [("S1", "fold2"), ("S1", "fold3")], [("S2", "fold2"), ("S2", "fold3")]), "고정값"
        assert N.FEATS_SHA_T == C3_.feats_sha(g2 + ["cams_kt", "cams_tcc"]) == "7b4c46ce73ebea4d0479516af7e17755d514466eceddbcb56ea675f726975cde", "165열 해시"
        assert N.CYCLE_SPLIT == {"fold2": (dt_.date(2023, 6, 29), "47r3", "48r1"), "fold3": (dt_.date(2024, 11, 14), "48r1", "49r1")}, "판 경계 (PLAN 5장)"
        assert (CG_.STEPS, CG_.L_OFF, CG_.AREA, CG_.RUN_HOUR, CG_.SRC_MIN) == (list(range(32, 48)), 27, [39, 125, 33, 130], 12, -1020), "CAMS 고정값"
        with open(os.path.join(P.ROOT, "CLAUDE.md"), encoding="utf-8") as fh:
            text = fh.read()
        assert all(x in text for x in N.RULE_TEXTS), "CLAUDE.md [P22] 문구"
        assert N.STAGE2_TEXT in N.rule_block(text, N.RULE_KEY, N.SUB_HEAD) and N.SUB_APPROVAL in N.rule_block(text, N.SUB_HEAD, N.LB_HEAD), "사전 승인 문구 위치"
        assert N.CF.CAMS_MANIFEST_SHA256 in N.rule_block(text, N.RULE_KEY, N.SUB_HEAD), "CAMS manifest 해시가 [P22] 단락 안"
        for name in ("pipeline.py", "train_final.py", "cv3.py", "run_all.py", "cv3_seedsets.py", "check_availability.py", "validators.py", "cv3_p3.py", "cv3_p8.py",
                     "cv3_p13.py", "make_p13_submission.py", "cv3_p14.py", "cv3_p20.py", "cv3_p21.py", "make_p21_submission.py", "gfs_features.py", "leakcheck.py"):
            with open(os.path.join(P.ROOT, "src", name), encoding="utf-8") as fh:
                t2 = ast.parse(fh.read())
            for n in ast.walk(t2):
                mods = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                assert not {"cv3_p22", "cams_features", "cams_grib", "fetch_cams"} & {m.split(".")[0] for m in mods}, f"{name}가 P22 모듈을 불러옴"
        return passed("1800·2400·학습률 0.06·165열 해시·태그·기준 P13(128.834M)·문턱 −0.3M·+0.3M·칸 고정, 판 경계·CAMS 예보 시간·영역·원천 −1020 고정, 바꾸는 인자 없음, "
                      "CLAUDE.md 문구와 같음, cv3_p22·cams_features·cams_grib에 접속 패키지·평가 SMP 없음(fetch_cams는 함수 안에서만), 공통 경로가 P22 모듈을 불러오지 않음")
    record("P22: 고정값·인자 없음·경로 불변", "통과", fixed)


def main() -> int:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    print("== 모듈 불러오기 ==", flush=True)
    record("불러오기: src 모듈 전체", "통과", import_test)
    print("== 학습 가중치 ==", flush=True)
    weight_tests()
    print("== 누출 검사 ==", flush=True)
    train_src = P.src_maps(P.load_forecasts("train", nbr=True)["src"])   # 지역 문맥 원천 시각까지 (E4 경로 기본값은 nbr=False)
    PR = leak_tests(train_src, sites)
    print("== A·B 전용 모델 ==", flush=True)
    ab_tests(train_src, PR, sites)
    print("== A 중심 모델 ==", flush=True)
    acenter_tests(train_src, PR)
    print("== E4-noBr10 ==", flush=True)
    nobr10_tests(train_src, PR)
    print("== 지역 문맥 ==", flush=True)
    nbr_tests(train_src, PR)
    print("== 평가 구간 가용성 (R5) ==", flush=True)
    avail_tests(train_src, PR, sites)
    print("== GFS 피처 ==", flush=True)
    gfs_tests()
    print("== P3 CatBoost ==", flush=True)
    p3_tests(train_src)
    print("== P4 XGBoost ==", flush=True)
    p4_tests(train_src)
    print("== P5 CatBoost 설정 ==", flush=True)
    p5_tests(train_src)
    print("== P6 G2t 목표 정규화 ==", flush=True)
    p6_tests(train_src)
    print("== P8 증류 ==", flush=True)
    p8_tests(train_src)
    print("== P9 혼합 손실 ==", flush=True)
    p9_tests(train_src)
    print("== P11 신경망 ==", flush=True)
    p11_tests(train_src)
    print("== P12 B 운량 지연 열 ==", flush=True)
    p12_tests(train_src)
    print("== P13 학습량 ==", flush=True)
    p13_tests(train_src)
    print("== P14 학습률 ==", flush=True)
    p14_tests(train_src)
    print("== P15 발전소 통계 열 ==", flush=True)
    p15_tests(train_src)
    print("== P16 학생 정답 섞기 ==", flush=True)
    p16_tests(train_src)
    print("== P17 최근 연도 가중 ==", flush=True)
    p17_tests(train_src)
    print("== P19 신경망 학생 ==", flush=True)
    p19_tests(train_src)
    print("== P20 P13 + gefs_kt ==", flush=True)
    p20_tests(train_src)
    print("== P21 황혼 행 채우기 ==", flush=True)
    p21_tests()
    print("== P22 P13 + CAMS ==", flush=True)
    p22_tests(train_src)
    print("== 묶음 구성 검사 ==", flush=True)
    group_tests(sites, pd.read_csv(f"{P.PROC}/composition_mirror.csv"))
    print("== 제출 검사 ==", flush=True)
    submission_tests(sites)

    t = pd.DataFrame(RESULTS)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    print("\n=== 자체 테스트 결과 ===\n" + t[["테스트", "기대", "실제", "일치"]].to_string(index=False))
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["date", "test", "expected", "actual", "match", "detail"])
        for r in RESULTS:
            w.writerow([datetime.date.today().isoformat(), r["테스트"], r["기대"], r["실제"], r["일치"], r["내용"]])
    n_bad = int((t["일치"] == "X").sum())
    print(f"\n일치 {len(t) - n_bad}/{len(t)}" + (" — 불일치 있음" if n_bad else ""))
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
