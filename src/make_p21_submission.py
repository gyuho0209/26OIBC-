"""[P21-SUB] P21 제출 파일(DG 전 e4csfxgrdcmw5_mirror) 생성과 [P21-SUB] 점검. 모델 학습 없음.
규칙: CLAUDE.md [P21]·[P21-SUB] (2026-11-11 02:43 고정, 커밋 402795d). 생성은 experiment_log memo:황혼 행 P21 판정이 "[P21-SUB] 생성 조건 충족"일 때만.

    python src/make_p21_submission.py                                   # e4csfxgrdcmw5_mirror (DG 전) 생성
    python src/make_dg_submission.py --src e4csfxgrdcmw5_mirror --name e4csfxgrdcmw5_mirror_dg
    python src/make_p21_submission.py --check e4csfxgrdcmw5_mirror_dg   # [P21-SUB] 1)~9) (읽기 전용)

입력: 10회차 발전소별 예측 data/processed/test_pred_sites_e4csfxgrdcm5_mirror.parquet(학생m kwh_st, CatBoostm kwh_cb, 시드 5개 중앙값).
계산: 발전소 결합 = 0.5 × kwh_st + 0.5 × kwh_cb. 통계 = 원본 생성량 ts ≤ TRAIN_END 전체의 같은 고도 조건 행(cv3_p21.stat_rows·stat_table, 아침 포함 여부는 판정 memo).
  대상 = 고도 조건 + 발전소 결합 = 0, 새 값 = 칸 통계 × 설비용량(없으면 0 유지).
  DG 전 묶음 = 10회차 DG 전 묶음(group_forecast·blend_forecast로 다시 만들어 e4csfxgrdcm5_mirror/forecast.csv와 바이트까지 같아야 함) + 바꾼 행 값의 묶음 합.
출력: outputs/submissions/e4csfxgrdcmw5_mirror/{forecast,composition}.csv, data/processed/test_pred_sites_e4csfxgrdcmw5_mirror.parquet(kwh_st·kwh_cb·kwh_p21·changed),
  outputs/p21_stats_final.csv, outputs/p21_final_meta.json, outputs/submission_log.csv 한 줄("생성만(미제출)", cfg의 blend "P21").
"""
from __future__ import annotations
import argparse, csv, datetime, hashlib, io, json, os, re, subprocess, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from validators import save_submission
from check_submission import check
from make_p3_submission import group_forecast, blend_forecast
from make_p2_submission import ts_text
from train_final import TRAIN_END
import cv3_p3 as C3
import cv3_p8 as Q8
import cv3_p21 as N21

NAME = "e4csfxgrdcmw5_mirror"
DG_NAME = "e4csfxgrdcmw5_mirror_dg"
SRC10 = "e4csfxgrdcm5_mirror"
SRC10_DG = "e4csfxgrdcm5_mirror_dg"
SITES10 = f"{P.PROC}/test_pred_sites_e4csfxgrdcm5_mirror.parquet"
SITES10_SHA = "E430298622BFB5FA1E7DFEB29B517DE9A4DB9113D73EF807E3F51289D6CBE709"
F10_SHA = "277A03E716A3CC663C9E5736FE9FA23F991D3689256B73B6A97003AFC843801B"      # e4csfxgrdcm5_mirror/forecast.csv (DG 전)
F10DG_SHA = "24B90D986432B3538CFCB04598458E48ACA73C15E9D849FFBC710CB0D2AB1FA2"    # e4csfxgrdcm5_mirror_dg/forecast.csv
COMP_SHA = "CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE"
REF_MWH = 60042.9                                   # e4csfxgrdcm5_mirror_dg 연간 합계
TOL = 0.03
PEAK_HOURS = (11, 12, 13, 14)
NIGHT0 = (22, 23, 0, 1, 2, 3, 4, 5)                 # 합계 0이어야 하는 ts 시 (ts 21은 따로 보고)
SUB = os.path.join(P.ROOT, "outputs", "submissions")
LOG = os.path.join(P.ROOT, "outputs", "submission_log.csv")
SITES_OUT = f"{P.PROC}/test_pred_sites_{NAME}.parquet"
STATS_OUT = os.path.join(P.ROOT, "outputs", "p21_stats_final.csv")
META_OUT = os.path.join(P.ROOT, "outputs", "p21_final_meta.json")


def decision(log: pd.DataFrame) -> tuple[bool, bool, str]:
    """experiment_log memo:황혼 행 P21 판정 → (생성 조건 충족, 아침 포함, memo 문구)."""
    memo = log.loc[log.experiment == N21.MEMO, "change"]
    if memo.empty:
        return False, False, f"{N21.MEMO} 행 없음"
    txt = str(memo.iloc[-1])
    g = re.search(r"\[P21-SUB\] 생성 조건 (충족|불충족)", txt)
    m = re.search(r"아침 포함 (예|아니오)", txt)
    if not (g and m):
        return False, False, "판정 문구를 읽지 못함"
    return g.group(1) == "충족", m.group(1) == "예", txt


def comp_10() -> pd.DataFrame:
    p = os.path.join(SUB, SRC10, "composition.csv")
    if N21.file_sha(p) != COMP_SHA:
        sys.exit(f"[중단] {SRC10} composition SHA256 ≠ 규칙 값")
    return pd.read_csv(p)


def rebuild_10(base: pd.DataFrame, kst: np.ndarray, kcb: np.ndarray, comp: pd.Series) -> pd.DataFrame:
    """10회차 DG 전 묶음 예측을 make_p13_submission과 같은 함수로 다시 만들고 forecast.csv와 바이트까지 같은지 본다."""
    out = blend_forecast(group_forecast(base, kst, comp), group_forecast(base, kcb, comp))
    buf = io.StringIO()
    out.to_csv(buf, index=False)
    b = buf.getvalue().encode("utf-8")
    with open(os.path.join(SUB, SRC10, "forecast.csv"), "rb") as fh:
        ref = fh.read()
    sha = hashlib.sha256(b).hexdigest().upper()
    if b.replace(b"\r\n", b"\n") != ref.replace(b"\r\n", b"\n") or N21.file_sha(os.path.join(SUB, SRC10, "forecast.csv")) != F10_SHA:
        sys.exit(f"[중단] 10회차 DG 전 묶음 예측 재현이 forecast.csv와 다름 (재현 SHA256 {sha})")
    return out


def build() -> int:
    log = pd.read_csv(os.path.join(P.ROOT, "outputs", "experiment_log.csv"), encoding="utf-8-sig")
    ok, inc, txt = decision(log)
    if not ok:
        print(f"[중단] [P21-SUB] 생성 조건 충족 기록이 없음 → 만들지 않음 ({txt[:120]})")
        return 1
    dst = os.path.join(SUB, NAME)
    for p in (dst, SITES_OUT):
        if os.path.exists(p):
            print(f"[중단] 이미 있음 (덮어쓰지 않음): {p}")
            return 1
    N21.check_rule()
    N21.check_gen()
    if N21.file_sha(SITES10) != SITES10_SHA:
        sys.exit("[중단] 10회차 발전소별 예측 SHA256 ≠ 규칙 값")
    N21.done(f"입력 해시: 10회차 발전소별 예측 {SITES10_SHA[:16]}…, DG 전 forecast {F10_SHA[:16]}…, composition {COMP_SHA[:16]}…")
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    latlon = sites.set_index("site_id")[["lat", "lon"]]
    smp = P.load_smp_train()
    comp_df = comp_10()
    comp = comp_df.set_index("site_id").group
    x = pd.read_parquet(SITES10)
    base = x[["site_id", "ts"]]
    kst, kcb = x.kwh_st.to_numpy(dtype="float64"), x.kwh_cb.to_numpy(dtype="float64")
    out10 = rebuild_10(base, kst, kcb, comp)
    N21.done("10회차 DG 전 묶음 예측 재현 = e4csfxgrdcm5_mirror/forecast.csv (바이트 같음)")
    kinds = ("eve", "morn") if inc else ("eve",)
    gen = Q8.gen_raw_cache()
    site = C3.blend(kst, kcb)
    if (site < 0).any():
        sys.exit("[중단] 발전소 결합값에 음수")
    e0, e1 = N21.elev(base.ts, base.site_id, latlon, 0), N21.elev(base.ts, base.site_id, latlon, 1)
    mon = pd.DatetimeIndex(base.ts).month.to_numpy()
    capr = base.site_id.map(cap).to_numpy(dtype="float64")
    new = site.copy()
    changed = np.zeros(len(site), dtype=bool)
    tabs, meta = [], {"rule_commit": N21.RULE_COMMIT, "kinds": list(kinds), "train_end": str(TRAIN_END), "kind": {}}
    for k in kinds:
        rows = N21.stat_rows(gen, TRAIN_END, k, latlon, inclusive=True)
        stats, tab = N21.stat_table(rows, smp, cap)
        tabs.append(tab.assign(kind=k, stat_rows_total=len(rows)))
        c = N21.cond(k, e0, e1)
        tg = c & (site == 0)
        if not ((kst[tg] == 0).all() and (kcb[tg] == 0).all()):
            sys.exit(f"[중단] {N21.KIND_KO[k]} 대상 행에서 학생m·CatBoostm이 둘 다 0이 아님")
        if (tg & changed).any():
            sys.exit("[중단] 저녁·아침 대상 행이 겹침")
        u = np.full(len(site), np.nan)
        idx = np.flatnonzero(tg)
        u[idx] = N21.lookup(stats, mon[idx], N21.cell_bin(k, e0, e1)[idx])
        okk = tg & np.isfinite(u)
        val = u * capr
        if (val[okk] < 0).any() or not np.isfinite(val[okk]).all():
            sys.exit("[중단] 새 값이 음수이거나 유한하지 않음")
        new[okk] = val[okk]
        changed |= okk
        meta["kind"][k] = {"stat_rows": int(len(rows)), "cells": int(len(stats)), "cond_rows": int(c.sum()), "cond_nonzero_pred": int((c & (site != 0)).sum()),
                           "target_rows": int(tg.sum()), "changed_rows": int(okk.sum()), "no_stat_rows": int((tg & ~okk).sum()),
                           "no_stat_share": float((tg & ~okk).sum() / max(tg.sum(), 1)), "kwh_added": float(val[okk].sum())}
        N21.done(f"{N21.KIND_KO[k]}: 통계 행 {len(rows):,}·칸 {len(stats)}, 평가 대상 {int(tg.sum()):,}행(조건 중 예측이 0이 아닌 행 {int((c & (site != 0)).sum()):,}), "
                 f"바꾼 행 {int(okk.sum()):,}, 통계 없음 {meta['kind'][k]['no_stat_share']:.2%}, 새 값 합 {val[okk].sum():,.1f} kWh")
    if not np.array_equal(new[~changed], site[~changed]):
        sys.exit("[중단] 바뀐 행 밖의 발전소 값이 달라짐")
    pd.concat(tabs, ignore_index=True)[["kind", "m", "b", "n_rows", "w_sum", "value", "stat_rows_total"]].to_csv(STATS_OUT, index=False, encoding="utf-8-sig")
    # 묶음별 더할 값 (group, ts 문자열)
    ad = pd.DataFrame({"group": base.site_id.map(comp).to_numpy()[changed], "ts": base.ts.to_numpy()[changed], "add": new[changed]})
    ad = ad.groupby(["group", "ts"], as_index=False)["add"].sum()
    ad["ts"] = ts_text(ad.ts)
    m = out10[["group", "ts"]].merge(ad, on=["group", "ts"], how="left", validate="one_to_one")
    if not m[["group", "ts"]].equals(out10[["group", "ts"]].reset_index(drop=True)):
        sys.exit("[중단] 묶음 행 순서가 바뀜")
    if m["add"].notna().sum() != len(ad):
        sys.exit("[중단] 더할 값의 묶음·시각을 10회차 파일에서 찾지 못함")
    out = out10.copy().reset_index(drop=True)
    has = m["add"].notna().to_numpy()
    fk = out.forecast_kwh.to_numpy(dtype="float64").copy()
    fk[has] = fk[has] + m["add"].to_numpy(dtype="float64")[has]
    out["forecast_kwh"] = fk
    if not np.array_equal(out.forecast_kwh.to_numpy()[~has], out10.forecast_kwh.to_numpy()[~has]):
        sys.exit("[중단] 바꾼 행이 없는 묶음·시각의 값이 10회차와 다름")
    # 발전소 단위 합으로 다시 낸 묶음과 비교 (1e-6 kWh)
    chk = group_forecast(base, new, comp)
    if not chk[["group", "ts"]].reset_index(drop=True).equals(out[["group", "ts"]]):
        sys.exit("[중단] 발전소 합 묶음의 행이 다름")
    d = np.abs(chk.forecast_kwh.to_numpy(dtype="float64") - out.forecast_kwh.to_numpy(dtype="float64"))
    if d.max() > 1e-6:
        sys.exit(f"[중단] B′ ≠ 바꾼 뒤 발전소 값의 묶음 합 (최대 {d.max():.2e} kWh)")
    meta.update({"changed_rows": int(changed.sum()), "kwh_added": float(new[changed].sum()), "bundle_rows_changed": int(has.sum()),
                 "max_abs_diff_site_sum_kwh": float(d.max()), "sites10_sha": SITES10_SHA, "f10_sha": F10_SHA, "comp_sha": COMP_SHA, "gen_sha": N21.GEN_SHA,
                 "stats_csv_sha": N21.file_sha(STATS_OUT)})
    x.assign(kwh_p21=new, changed=changed).to_parquet(SITES_OUT, index=False)
    meta["sites_out_sha"] = N21.file_sha(SITES_OUT)
    r_ = save_submission(dst, out, comp_df, sites)
    rc = 0 if r_.ok and not check(dst) else 1
    meta["forecast_sha"] = N21.file_sha(os.path.join(dst, "forecast.csv")) if r_.ok else None
    with open(META_OUT, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    made = pd.read_csv(LOG, dtype=str, encoding="utf-8-sig")
    m10 = made[(made.file == f"outputs/submissions/{SRC10}/") & made.method.str.contains("생성만(미제출)", regex=False)].method.iloc[-1]
    cfg, _ = json.JSONDecoder().raw_decode(m10, m10.index(" | cfg=") + 7)
    cfg = {**cfg, "blend": "P21"}
    with open(LOG, "a", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerow([datetime.date.today().isoformat(), f"outputs/submissions/{NAME}/",
                                 f"[P21] 10회차 {SRC10} 발전소별 예측(0.5 × 학생m + 0.5 × CatBoostm) + 지금 0으로 예측하는 황혼 행({'저녁+아침' if inc else '저녁만'})을 "
                                 f"학습 구간(ts ≤ {TRAIN_END:%Y-%m-%d %H:%M}) 고정 통계로 채움, 바꾼 행 {int(changed.sum()):,}·{new[changed].sum():,.1f} kWh | cfg={json.dumps(cfg, ensure_ascii=False)} | "
                                 f"구성={SRC10} composition 그대로 | 학습 없음 | 생성만(미제출)", "NA", "통과" if rc == 0 else "실패"])
    print(f"{NAME}: 종료 코드 {rc}, forecast SHA256 {meta['forecast_sha']}, 발전소별 {meta['sites_out_sha'][:16]}…, 통계 표 {meta['stats_csv_sha'][:16]}…", flush=True)
    return rc


def hour_table(path: str) -> pd.DataFrame:
    f = pd.read_csv(path, dtype={"ts": str})
    if list(f.columns) != ["group", "ts", "forecast_kwh"] or not f.ts.str.endswith("+09:00").all():
        sys.exit(f"[입력 오류] forecast 형식: {path}")
    return f.assign(hour=f.ts.str.slice(11, 13).astype(int))


def check_sub(target: str) -> int:
    """[P21-SUB] 1)~9). 읽기 전용."""
    d = target if os.path.isdir(target) else os.path.join(SUB, target)
    pre = os.path.join(SUB, NAME)
    files = {k: os.path.join(d, f"{k}.csv") for k in ("forecast", "composition")}
    if not all(os.path.exists(p) for p in files.values()) or not os.path.exists(META_OUT) or not os.path.exists(SITES_OUT):
        print(f"[입력 오류] 제출 파일·메타·발전소별 예측 없음: {d}")
        return 2
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    res = []
    r1 = subprocess.run([sys.executable, os.path.join(P.ROOT, "src", "check_submission.py"), d], cwd=P.ROOT, env=env, capture_output=True)
    res.append(("1) check_submission 종료 코드 0", r1.returncode == 0, f"종료 코드 {r1.returncode}"))
    r2 = subprocess.run([sys.executable, os.path.join(P.ROOT, "tools", "official_validator.py"), "--composition", files["composition"],
                         "--forecast", files["forecast"], "--data", os.path.join(P.ROOT, "data", "raw")], cwd=P.ROOT, env=env, capture_output=True)
    res.append(("2) official_validator 종료 코드 0", r2.returncode == 0, f"종료 코드 {r2.returncode}"))
    meta = json.load(open(META_OUT, encoding="utf-8"))
    x = pd.read_parquet(SITES_OUT)
    site10 = C3.blend(x.kwh_st.to_numpy(dtype="float64"), x.kwh_cb.to_numpy(dtype="float64"))
    ch = x.changed.to_numpy()
    s_ok = N21.file_sha(SITES10) == SITES10_SHA and np.array_equal(x.kwh_p21.to_numpy()[~ch], site10[~ch]) and int(ch.sum()) == meta["changed_rows"]
    f21, f10 = pd.read_csv(os.path.join(pre, "forecast.csv"), dtype={"ts": str}), pd.read_csv(os.path.join(SUB, SRC10, "forecast.csv"), dtype={"ts": str})
    g21, g10 = pd.read_csv(files["forecast"], dtype={"ts": str}), pd.read_csv(os.path.join(SUB, SRC10_DG, "forecast.csv"), dtype={"ts": str})
    same_keys = f21[["group", "ts"]].equals(f10[["group", "ts"]]) and g21[["group", "ts"]].equals(g10[["group", "ts"]]) and f21[["group", "ts"]].equals(g21[["group", "ts"]])
    comp = pd.read_csv(files["composition"]).set_index("site_id").group
    chg = pd.DataFrame({"group": x.site_id.map(comp).to_numpy()[ch], "ts": ts_text(pd.Series(x.ts.to_numpy()[ch]))})[["group", "ts"]].drop_duplicates()
    touched = f21[["group", "ts"]].merge(chg.assign(t=1), on=["group", "ts"], how="left", validate="one_to_one").t.notna().to_numpy()
    un_pre = same_keys and np.array_equal(f21.forecast_kwh.to_numpy()[~touched], f10.forecast_kwh.to_numpy()[~touched])
    un_dg = same_keys and np.array_equal(g21.forecast_kwh.to_numpy()[~touched], g10.forecast_kwh.to_numpy()[~touched])
    hashes_ok = N21.file_sha(os.path.join(SUB, SRC10, "forecast.csv")) == F10_SHA and N21.file_sha(os.path.join(SUB, SRC10_DG, "forecast.csv")) == F10DG_SHA \
        and N21.file_sha(files["composition"]) == COMP_SHA
    res.append(("3) 10회차 입력 해시 + 바뀐 행 밖 발전소 예측 = 10회차 + 바꾼 행 없는 묶음·시각 DG 전·DG 뒤 = 10회차", s_ok and un_pre and un_dg and hashes_ok,
                f"발전소 {s_ok}, DG 전 {un_pre}, DG 뒤 {un_dg}, 해시·구성 {hashes_ok}, 바뀐 묶음·시각 {int(touched.sum()):,}"))
    h = hour_table(files["forecast"])
    tot = h.forecast_kwh.sum() / 1000
    ref = hour_table(os.path.join(SUB, SRC10_DG, "forecast.csv")).forecast_kwh.sum() / 1000
    if round(ref, 1) != REF_MWH:
        print(f"[입력 오류] {SRC10_DG} 합계 {ref:,.1f} MWh ≠ {REF_MWH}")
        return 2
    diff = tot / REF_MWH - 1
    res.append((f"4) 연간 합계 ±{TOL:.0%} 이내", abs(diff) <= TOL, f"{tot:,.1f} MWh, {SRC10_DG} 대비 {diff * 100:+.3f}% ({(tot - ref) * 1000:+,.1f} kWh)"))
    ht = h.groupby(["group", "hour"]).forecast_kwh.sum().unstack("group")
    peak = ht.idxmax().to_dict()
    res.append((f"5) 묶음별 최댓값 시각 ts {PEAK_HOURS[0]}~{PEAK_HOURS[-1]}시", all(v in PEAK_HOURS for v in peak.values()), f"{peak}"))
    night = float(ht.reindex(NIGHT0).fillna(0).sum().sum())
    h21 = float(ht.reindex([21]).fillna(0).sum().sum())
    h21_10 = float(hour_table(os.path.join(SUB, SRC10_DG, "forecast.csv")).query("hour == 21").forecast_kwh.sum())
    res.append(("6) ts 22~5시 예측 합계 0 (ts 21 따로 보고)", night == 0.0, f"ts 22~5 {night:.6f} kWh | ts 21 합계 {h21:,.3f} kWh (10회차 {h21_10:,.3f} kWh)"))
    res.append(("7) 바뀐 행 수·합계 kWh (보고)", True, f"{meta['changed_rows']:,}행, {meta['kwh_added']:,.1f} kWh (DG 전), 바뀐 묶음·시각 {meta['bundle_rows_changed']:,}"
                + "".join(f" | {N21.KIND_KO[k]} {v['changed_rows']:,}행·{v['kwh_added']:,.1f} kWh" for k, v in meta["kind"].items())))
    res.append(("8) 평가 구간 대상 행 중 통계가 없는 비율 (보고)", True, " | ".join(f"{N21.KIND_KO[k]} {v['no_stat_rows']:,} / {v['target_rows']:,}행 ({v['no_stat_share']:.3%})"
                                                                          for k, v in meta["kind"].items())))
    sha = N21.file_sha(files["forecast"])
    r9 = subprocess.run(["git", "-C", P.ROOT, "show", "HEAD:docs/REPRODUCE.md"], capture_output=True)
    doc = r9.stdout.decode("utf-8", errors="replace") if r9.returncode == 0 else ""
    need = {"DG 뒤 forecast 해시": sha, "DG 전 forecast 해시": meta["forecast_sha"], "절차": "make_p21_submission", "10회차 입력 해시": SITES10_SHA,
            "통계 표 해시": meta["stats_csv_sha"], "원본 생성량 해시": N21.GEN_SHA}
    miss = [k for k, v in need.items() if not v or v not in doc]
    res.append(("9) REPRODUCE 커밋 (HEAD의 docs/REPRODUCE.md에 forecast 해시·절차·입력·통계 표 해시)", r9.returncode == 0 and not miss, f"빠진 항목 {miss}" if miss else "모두 있음"))
    print(f"===== [P21-SUB] 점검: {d} =====")
    print(f"forecast SHA256 {sha}")
    for lab, ok, det in res:
        print(f"{'통과' if ok else '실패'}  {lab}: {det}")
    bad = [lab for lab, ok, _ in res if not ok]
    print("→ " + (f"{len(res)}개 항목 모두 통과" if not bad else f"실패 {len(bad)}개 → 제출하지 않음"))
    return 0 if not bad else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="[P21-SUB] P21 제출 파일 생성·점검")
    ap.add_argument("--check", metavar="NAME", help="점검만 (DG 뒤 제출 폴더 이름 또는 경로)")
    a = ap.parse_args()
    return check_sub(a.check) if a.check else build()


if __name__ == "__main__":
    sys.exit(main())
