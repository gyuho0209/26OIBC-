"""진단 (학습 없음, 읽기 전용): 현황 조사 보고서 outputs/report_survey_20261102.md의 표 계산. 판정 없음 (기술 통계).

    python src/cv3_seedsets.py        # 선행: E4 S1·S2 시드별 예측 (cv3_seedpred_E4_<세트>_<fold>.parquet)
    python src/cv3_cstarget.py        # 선행: cs S1·S2 시드별 예측 (cv3_seedpred_E4cstgt_<세트>_<fold>.parquet)
    python src/diag_survey.py                 # 표를 화면에 출력
    python src/diag_survey.py --out <경로>     # 같은 표를 파일로도 저장

기존 파일을 수정하지 않는다. experiment_log 기록 없음. 원본 행은 출력하지 않는다 (집계만).
읽는 것: experiment_log(1번 표), *_fold_times.csv(2번 표), 예보 parquet 스키마(3번 표, 열 이름만),
         저장 예측·sites.csv·train/smp.csv·generation·A 실측 운량(DG 기울기, 학습 구간만).

모델 (fold2·3, 시드 세트 S1·S2, mirror. cv3_csdg와 같은 경로: 세트 안 시드 3개 중앙값 → 묶음 합)
  E4 / cs (청천 기준 목표) / cs+DG = cs 묶음 합 × (1 + s(t − t̄)), 0 미만은 0. s·t̄ = cv3_dg.slope_s·t_bar.
  fold1은 [DG] 기울기 대상 30곳 미만이라 cs+DG가 없다 → 4·5번은 fold2·3만.
정의 (시각은 ts의 시, KST 우측닫힘)
  행별 W        = 0.1 × SMP × k × |묶음 예측 − 묶음 실적|. SMP = train/smp.csv.
  W 비중        = 구간 W ÷ 그 모델 전체 W.
  상대오차      = W ÷ (0.1 × Σ SMP·k·실적).
  편향          = Σ 0.1·SMP·k·(예측 − 실적) ÷ Σ 0.1·SMP·k·실적. + = 과대예측. 상대오차와 분모가 같다.
  편향(용량)    = Σ(예측 − 실적) ÷ Σ 그 시각 묶음 가동 설비용량 ([BC] 가동 설비용량을 쓴 구간 합 비율. 행별 평균·중앙값과는 다름).
  평균          = S1·S2 × fold2·3 4개의 분자·분모를 각각 평균한 뒤 비율 → 금액이 큰 fold3 비중이 크다.
  한 묶음 W     = 같은 시각 G1 + G2 합으로 낸 W (그 fold에 행이 있는 모든 발전소). 규정상 불가능한 참고값.
  구성 개선 상한 = mirror W − 한 묶음 W (삼각부등식으로 0 이상).
  같은 방향 비율 = 두 묶음 오차가 모두 0이 아닌 시각 중 부호가 같은 비율.
                  시각 수 기준 / SMP·k 가중 기준 (Σ SMP·k 비율). 범위: 전체, 낮(두 묶음 예측 > 0), k=3(ts의 시 11~15).
검산 (다르면 중단): 12개 조합 W = 로그 1원 이내, 시각별 W 합 = settle W 1원 이내, 한 묶음 W ≤ mirror W,
  84개 피처가 형태 표에 모두 들어가는지, 안 쓰는 열이 report_newvars c) 16개와 같은지.
"""
from __future__ import annotations
import argparse, os, sys, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scoring import settle, k_of, PENALTY_RATE
from validate import OUTD
from cv3 import FOLDS, E4
from cv3_seedsets import pred_path
from cv3_bc import bundles
from cv3_dg import slope_s, t_bar, years, MIN_SITES
from diag_pr_trend import clear_hours

M = 1e6
TOL = 1.0                                            # 원. 로그 W와 같은지 판단
RUN_SETS = ["S1", "S2"]
JUDGE = ["fold2", "fold3"]
KEYS = [(s, f) for s in RUN_SETS for f in JUDGE]
CS_TAG = "E4cstgt"
MODELS = ["E4", "cs", "csdg"]
LABEL = {"E4": "E4", "cs": "cs", "csdg": "cs+DG"}
LOG_NAME = {"E4": "cv3seed:E4:{s}:{f}", "cs": "cv3cstgt:{s}:{f}", "csdg": "cv3csdg:{s}:{f}"}
BANDS = [("밤(20~6)", [20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6]), ("아침(7~10)", [7, 8, 9, 10]),
         ("한낮(11~15)", [11, 12, 13, 14, 15]), ("오후(16~19)", [16, 17, 18, 19])]
UNUSED_NEWVARS = {"wa_temp_max", "wa_temp_min", "wa_ground_press", "wa_wind_dir", "wa_snow", "wb_feel_temp",
                  "wb_wet_bulb_temp", "wb_wind_dir", "wb_wind_gust_spd", "wb_ceiling", "wb_rain_prob", "wb_snow_prob",
                  "wb_ice_prob", "wb_rain", "wb_snow", "wb_ice"}   # report_newvars_20261022 c)
TIME_LOGS = [("주말 피처 (E4 + 1개)", "weekend", 85), ("청천 기준 목표 cs", "cstarget", 84),
             ("지역 문맥 (E4 + 8개)", "nbr", 92), ("E4-noBr10 (E4 − 23개)", "nobr10", 61)]


def md_table(head: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def ratio(a: float, b: float, sign: bool = False, nd: int = 2) -> str:
    if b <= 0:
        return "—"
    v = a / b * 100
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def mmss(sec: float) -> str:
    return f"{int(sec // 60)}분 {int(sec % 60):02d}초"


# ---------------------------------------------------------------- 1번: 로그 값
def table_log(log: pd.DataFrame) -> str:
    rows = []
    for m in MODELS:
        for s in RUN_SETS:
            cells = []
            for f in ("fold1", "fold2", "fold3"):
                q = log[log.experiment == LOG_NAME[m].format(s=s, f=f)]
                if len(q) > 1:
                    sys.exit(f"[중단] 로그 행 중복: {LOG_NAME[m].format(s=s, f=f)}")
                cells.append(f"{float(q.val_W.iloc[0]):,.0f}" if len(q) else "로그 없음")
            rows.append([LABEL[m], s, *cells, f"`{LOG_NAME[m].format(s=s, f='fold*')}`"])
    return md_table(["모델", "세트", "fold1 W (원)", "fold2 W (원)", "fold3 W (원)", "로그 행"], rows)


# ---------------------------------------------------------------- 2번: 학습 시간
def table_time() -> str:
    rows = []
    for name, tag, nf in TIME_LOGS:
        t = pd.read_csv(f"{OUTD}/{tag}_fold_times.csv", encoding="utf-8-sig")
        by_set = t.groupby("set").seconds.sum()
        by_fold = t.groupby("fold").seconds.mean()
        rows.append([f"{name}, `{tag}_fold_times.csv`", nf, *[mmss(by_fold[f]) for f in ("fold1", "fold2", "fold3")],
                     mmss(by_set["S1"]), mmss(by_set["S2"]), mmss(by_set.sum())])
    return md_table(["실험 (로그)", "피처", "fold1 (세트 평균)", "fold2", "fold3", "S1 3 fold", "S2 3 fold", "S1+S2"], rows)


# ---------------------------------------------------------------- 3번: 예보 열과 피처 형태
def table_forms() -> tuple[str, str]:
    feats = P.feats_for(E4)
    if len(feats) != 84:
        sys.exit(f"[중단] E4 피처 수 {len(feats)} ≠ 84")
    clr = {"wa_cloud": "ghi_cs_clr_a", "wb_cloud": "ghi_cs_clr_b"}
    forms = [("", "ts 값"), ("_m2", "ts·ts−1 평균"), ("_lead1", "ts+1"), ("_day", "대상일 10~15시 평균"),
             ("_fleet", "같은 시각 전 지점 평균")]
    seen, rows = set(), []
    for c in P.FC_BASE:
        row = [f"`{c}`"]
        for suf, _ in forms:
            has17, has10 = c + suf in feats, c + suf + "_r10" in feats
            seen |= {x for x, h in ((c + suf, has17), (c + suf + "_r10", has10)) if h}
            row.append("17·10" if has17 and has10 else ("17" if has17 else ("10" if has10 else "")))
        d = c + "_m2_d" in feats
        row.append("O" if d else "")
        seen |= {c + "_m2_d"} if d else set()
        ck = clr.get(c)
        row.append(f"`{ck}`" if ck else "")
        seen |= {ck} if ck else set()
        rows.append(row)
    rest = [x for x in feats if x not in seen]
    expect_rest = {"elev", "azim", "cosz", "doy_sin", "doy_cos", "hour", "cap", "lat", "lon", "ghi_cs"}
    if set(rest) != expect_rest or len(seen) != 74:
        sys.exit(f"[중단] 형태 표에 안 들어간 피처: {rest}, 예보 피처 {len(seen)}개")
    head = ["원본 열"] + [n for _, n in forms] + ["round 17 − 10 차 (`_m2_d`)", "청천 결합 (17 `_m2`)"]
    t_forms = md_table(head, rows)

    cols = {}
    for part in ("train", "test"):
        for prov in ("wa", "wb"):
            cols[(part, prov)] = pq.read_schema(f"{P.RAW}/{part}/forecast_{prov}.parquet").names     # 열 이름만
    if cols[("train", "wa")] != cols[("test", "wa")] or cols[("train", "wb")] != cols[("test", "wb")]:
        sys.exit("[중단] 학습·평가 예보 열이 다름")
    un_rows, unused = [], set()
    for prov, keys in (("wa", {"wa_station", "round", "ts"}), ("wb", {"wb_station", "round", "ts"})):
        var = [c for c in cols[("train", prov)] if c not in keys]
        used = [c for c in var if c in P.FC_BASE]
        un = [c for c in var if c not in P.FC_BASE]
        unused |= set(un)
        un_rows.append([{"wa": "A", "wb": "B"}[prov], len(var), len(used), len(un), ", ".join(f"`{c}`" for c in un)])
    if unused != UNUSED_NEWVARS:
        sys.exit(f"[중단] 안 쓰는 열이 report_newvars와 다름: {sorted(unused ^ UNUSED_NEWVARS)}")
    return t_forms, md_table(["예보", "변수 열", "쓰는 열", "안 쓰는 열", "안 쓰는 열 이름"], un_rows)


# ---------------------------------------------------------------- 4번: 시각별 집계
def hour_sums(g: pd.DataFrame, fc: np.ndarray, smp: pd.Series) -> pd.DataFrame:
    w0 = PENALTY_RATE * g.ts.map(smp).to_numpy() * k_of(g.ts)
    a = g.actual.to_numpy(dtype="float64")
    e = fc - a
    t = pd.DataFrame({"W": w0 * np.abs(e), "sgn": w0 * e, "den": w0 * a, "e": e, "cap": g.cap.to_numpy(dtype="float64")})
    return t.groupby(g.ts.dt.hour.to_numpy()).sum().reindex(range(24), fill_value=0.0)


def mean_tab(H: dict, m: str, keys: list) -> pd.DataFrame:
    return sum(H[(m, s, f)] for s, f in keys) / len(keys)


def table_hours(H: dict, keys: list, spec: list) -> str:
    A = {m: mean_tab(H, m, keys) for m in MODELS}
    tot = {m: A[m].W.sum() for m in MODELS}
    rows = []
    for name, hrs in spec:
        R = {m: A[m].loc[hrs].sum() for m in MODELS}
        rows.append([name, f"{R['csdg'].W / M:.3f}",
                     *[ratio(R[m].W, tot[m]) for m in MODELS],
                     *[ratio(R[m].W, R[m].den) for m in MODELS],
                     *[ratio(R[m].sgn, R[m].den, sign=True) for m in MODELS],
                     ratio(R["csdg"].e, R["csdg"].cap, sign=True),
                     f"{(R['cs'].W - R['E4'].W) / M:+.3f}", f"{(R['csdg'].W - R['cs'].W) / M:+.3f}"])
    return md_table(["ts 시", "W cs+DG (백만 원)", "비중% E4", "비중% cs", "비중% cs+DG",
                     "상대오차% E4", "상대오차% cs", "상대오차% cs+DG", "편향% E4", "편향% cs", "편향% cs+DG",
                     "편향(용량)% cs+DG", "ΔW cs−E4", "ΔW cs+DG−cs"], rows)


def table_dw_split(H: dict) -> str:
    rows = []
    for name, hrs in BANDS + [("합계", list(range(24)))]:
        d1 = [(H[("cs", s, f)].loc[hrs].W.sum() - H[("E4", s, f)].loc[hrs].W.sum()) / M for f in JUDGE for s in RUN_SETS]
        d2 = [(H[("csdg", s, f)].loc[hrs].W.sum() - H[("cs", s, f)].loc[hrs].W.sum()) / M for f in JUDGE for s in RUN_SETS]
        rows.append([name, *[f"{v:+.3f}" for v in d1], *[f"{v:+.3f}" for v in d2]])
    head = ["구간"] + [f"cs−E4 {f} {s}" for f in JUDGE for s in RUN_SETS] + [f"cs+DG−cs {f} {s}" for f in JUDGE for s in RUN_SETS]
    return md_table(head, rows)


def table_fold_csdg(H: dict) -> str:
    rows = []
    for name, hrs in BANDS:
        row = [name]
        for f in JUDGE:
            A = mean_tab(H, "csdg", [(s, f) for s in RUN_SETS])
            R = A.loc[hrs].sum()
            row += [ratio(R.W, A.W.sum()), ratio(R.W, R.den), ratio(R.sgn, R.den, sign=True)]
        rows.append(row)
    return md_table(["구간", "fold2 비중%", "fold2 상대오차%", "fold2 편향%", "fold3 비중%", "fold3 상대오차%", "fold3 편향%"], rows)


# ---------------------------------------------------------------- 5번: 구성 상한·같은 방향
def one_bundle_w(g: pd.DataFrame, fc: np.ndarray, smp_df: pd.DataFrame) -> float:
    one = (g[["ts", "actual"]].assign(forecast=fc).groupby("ts", as_index=False)
           .agg(actual=("actual", "sum"), forecast=("forecast", "sum")).assign(group="ALL"))
    return settle(one, smp_df)["W"]


def direction(g: pd.DataFrame, fc: np.ndarray, smp: pd.Series) -> dict:
    d = g[["group", "ts"]].assign(e=fc - g.actual.to_numpy(dtype="float64"), f=fc)
    e, f = d.pivot(index="ts", columns="group", values="e"), d.pivot(index="ts", columns="group", values="f")
    if list(e.columns) != ["G1", "G2"]:
        sys.exit(f"[중단] 묶음 이름이 다름: {list(e.columns)}")
    both = e.notna().all(axis=1).to_numpy()
    e1, e2 = e["G1"].to_numpy()[both], e["G2"].to_numpy()[both]
    f1, f2 = f["G1"].to_numpy()[both], f["G2"].to_numpy()[both]
    idx = e.index[both]
    w = pd.Series(idx).map(smp).to_numpy() * k_of(idx)
    h = np.asarray(idx.hour)
    nz = (e1 != 0) & (e2 != 0)
    same = np.sign(e1) == np.sign(e2)
    out = {"n_ts": len(e), "n_one_missing": int((~both).sum()), "n_zero": int((~nz).sum())}
    for name, mask in (("all", nz), ("day", nz & (f1 > 0) & (f2 > 0)), ("k3", nz & (h >= 11) & (h <= 15))):
        out[f"n_{name}"] = int(mask.sum())
        out[f"cnt_{name}"] = float(same[mask].mean() * 100)
        out[f"wgt_{name}"] = float(w[mask][same[mask]].sum() / w[mask].sum() * 100)
    return out


def table_comp(C: dict, model: str) -> str:
    rows = []
    def add(label_s, label_f, keys):
        v = [C[(model, s, f)] for s, f in keys]
        mir, one = np.mean([x["mirror"] for x in v]), np.mean([x["one"] for x in v])
        pc = lambda k: f"{np.mean([x[k] for x in v]):.1f}"
        rows.append([label_s, label_f, f"{mir:,.0f}", f"{one:,.0f}", f"{mir - one:,.0f}", ratio(mir - one, mir),
                     pc("cnt_all"), pc("cnt_day"), pc("cnt_k3"), pc("wgt_all"), pc("wgt_day"), pc("wgt_k3")])
    for s, f in KEYS:
        add(s, f, [(s, f)])
    for f in JUDGE:
        add("S1·S2 평균", f, [(s, f) for s in RUN_SETS])
    for s in RUN_SETS:
        add(s, "fold2·3 평균", [(s, f) for f in JUDGE])
    add("S1·S2 평균", "fold2·3 평균", KEYS)
    return md_table(["세트", "fold", "mirror W (원)", "한 묶음 W (원)", "차이 (원)", "차이 ÷ mirror %",
                     "같은 방향 시각% 전체", "낮", "k=3", "SMP·k 가중% 전체", "낮", "k=3"], rows)


def table_comp_n(C: dict) -> str:
    rows = []
    for s, f in KEYS:
        v = C[("csdg", s, f)]
        rows.append([s, f, v["n_ts"], v["n_one_missing"], v["n_zero"], v["n_all"], v["n_day"], v["n_k3"]])
    return md_table(["세트", "fold", "시각 수", "한 묶음만 행 있음", "오차 0 포함(제외)", "계산 시각 전체", "낮", "k=3"], rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="표를 함께 저장할 경로 (없으면 화면만)")
    a = ap.parse_args()
    t0 = time.time()
    miss = [pred_path(t, s, f) for t in ("E4", CS_TAG) for s, f in KEYS if not os.path.exists(pred_path(t, s, f))]
    if miss:
        sys.exit(f"[중단] 저장된 예측 없음 (학습하지 않음): {miss}")
    log = pd.read_csv(f"{OUTD}/experiment_log.csv")
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude"])
    gen["ts"] = gen.ts.dt.as_unit("us")
    gen = gen.merge(sites[["site_id", "capacity_kw", "lat", "lon"]], on="site_id", how="left")
    x = clear_hours(sites)

    H, C, chk = {}, {}, []
    for name, start, _ in FOLDS:
        if name not in JUDGE:
            continue
        s_, n = slope_s(x, start, cap)
        tb = t_bar(gen, start)
        if n < MIN_SITES:
            sys.exit(f"[중단] {name} 기울기 대상 {n}곳 < {MIN_SITES}")
        print(f"{name}: s = {s_ * 100:+.3f} %/년 (대상 {n}곳), t̄ = {tb:.3f}년", flush=True)
        for st in RUN_SETS:
            ge, gc = bundles(st, name, mirror, cap), bundles(st, name, mirror, cap, tag=CS_TAG)
            if not (gc[["group", "ts"]].equals(ge[["group", "ts"]]) and np.array_equal(gc.actual, ge.actual)):
                sys.exit("[중단] E4·cs 묶음 행이 다름")
            fac = 1.0 + s_ * (years(gc.ts) - tb)
            fcs = {"E4": ge.forecast.to_numpy(dtype="float64"), "cs": gc.forecast.to_numpy(dtype="float64"),
                   "csdg": np.clip(gc.forecast.to_numpy(dtype="float64") * fac, 0, None)}
            for m in MODELS:
                r = settle(gc[["group", "ts", "actual"]].assign(forecast=fcs[m]), smp_df)
                exp = LOG_NAME[m].format(s=st, f=name)
                lw = float(log.loc[log.experiment == exp, "val_W"].iloc[-1])
                if abs(r["W"] - lw) >= TOL:
                    sys.exit(f"[중단] W가 로그와 다름 ({exp}, 차이 {r['W'] - lw:+.3f}원)")
                h = hour_sums(gc, fcs[m], smp)
                if abs(h.W.sum() - r["W"]) >= TOL:
                    sys.exit(f"[중단] 시각별 W 합 ≠ settle W ({exp})")
                H[(m, st, name)] = h
                chk.append(abs(r["W"] - lw))
                if m in ("E4", "csdg"):
                    one = one_bundle_w(gc, fcs[m], smp_df)
                    if one > r["W"] + TOL:
                        sys.exit(f"[중단] 한 묶음 W > mirror W ({exp})")
                    C[(m, st, name)] = {"mirror": lw, "one": one, **direction(gc, fcs[m], smp)}
            print(f"  {st} {name} 완료 | {time.time() - t0:.0f}초", flush=True)
    print(f"검산: 로그 대비 W 차이 최대 {max(chk):.3f}원 ({len(chk)}개 조합)", flush=True)

    t_forms, t_unused = table_forms()
    A = {m: mean_tab(H, m, KEYS).W.sum() / M for m in MODELS}
    e4_one = {f: np.mean([C[("E4", s, f)]["one"] for s in RUN_SETS]) / M for f in JUDGE}
    e4_mir = {f: np.mean([C[("E4", s, f)]["mirror"] for s in RUN_SETS]) / M for f in JUDGE}
    out = "\n\n".join([
        "## T1 로그 W\n" + table_log(log),
        "## T2 학습 시간\n" + table_time(),
        "## T3a 예보 열\n" + t_unused,
        "## T3b 피처 형태\n" + t_forms,
        "## T4 합계 (백만 원, 4개 평균)\n" + " / ".join(f"{LABEL[m]} {A[m]:.3f}" for m in MODELS)
        + f" / cs−E4 {A['cs'] - A['E4']:+.3f} / cs+DG−cs {A['csdg'] - A['cs']:+.3f}",
        "## T4a 네 구간\n" + table_hours(H, KEYS, BANDS),
        "## T4b ts 시별\n" + table_hours(H, KEYS, [(str(h), [h]) for h in range(24)]),
        "## T4c fold·세트별 ΔW (백만 원)\n" + table_dw_split(H),
        "## T4d fold별 cs+DG (S1·S2 평균)\n" + table_fold_csdg(H),
        "## T5a cs+DG 구성 상한·같은 방향\n" + table_comp(C, "csdg"),
        "## T5b 시각 수\n" + table_comp_n(C),
        "## T5c 검산용 E4\n" + table_comp(C, "E4")
        + "\n\nE4 한 묶음 W S1·S2 평균 (백만 원): " + ", ".join(f"{f} {e4_one[f]:.3f}" for f in JUDGE)
        + " | mirror − 한 묶음: " + ", ".join(f"{f} {e4_mir[f] - e4_one[f]:.3f}" for f in JUDGE),
    ])
    print("\n" + out + f"\n\n소요 {time.time() - t0:.0f}초")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(out + "\n")


if __name__ == "__main__":
    main()
