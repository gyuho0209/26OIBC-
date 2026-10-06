"""자체 테스트 (학습 없음): 누출 검사·묶음 구성 검사·제출 검사가 '일부러 넣은 오류'를 잡는지 확인.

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
from validators import validate_groups, validate_submission, save_submission, FAILED_NAME, MIN_CAP_KW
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


def leak_tests(train_src: dict, sites: pd.DataFrame) -> None:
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
           "cv3_unc", "cv3_tune", "cv3_recency", "exp_features", "exp_stack", "exp_press",
           "diag_mirror_premise", "diag_distance_daytype", "diag_sameday_split", "diag_aging"]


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


def main() -> int:
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    print("== 모듈 불러오기 ==", flush=True)
    record("불러오기: src 모듈 전체", "통과", import_test)
    print("== 학습 가중치 ==", flush=True)
    weight_tests()
    print("== 누출 검사 ==", flush=True)
    train_src = P.src_maps(P.load_forecasts("train")["src"])
    leak_tests(train_src, sites)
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
