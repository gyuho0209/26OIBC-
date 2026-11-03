"""F1 피처 중요도 분석 (2026-11-03, 판정 없음).

    python src/diag_fx_importance.py

[FX]와 같은 설정(cv3_fx.make_cfg = {**E4, "target": "cs"} + F1 피처 67개, 피처 151개)으로 fold3, 시드 세트 S1의
첫 시드(2024) 모델 1개를 학습해 LightGBM gain 중요도를 구한다. F1 67개를 묶음(F1-a~e)과 변수별로 합산하고,
기존 84개 중 상위 10개를 함께 보고한다. 판정·채택 규칙을 적용하지 않고 W도 계산하지 않는다.

새 피처 없음: 피처는 cv3_fx.attach_fx 그대로다. 변수별 생성 시각은 cv3_fx.py 문서에 있고(모두 원천 시각 ≤ −420분 = 전일 17:00),
train_predict의 check_no_leak이 학습 전에 원천 시각과 원천 종류를 다시 검사한다.
가중치는 train/smp.csv만 쓴다. 학습 행은 fold3 시작 전뿐이라 fold3 검증 구간 실적은 중요도에 들어가지 않는다.

학습 전 확인 (시작 전, 학습 직전 두 번): 전원 연결, 다른 학습 프로세스 없음. 하나라도 어긋나면 학습하지 않는다 (--check-only는 이 확인만).
  학습 프로세스 = 명령줄에 학습 스크립트 이름이 있거나, lib_lightgbm을 불러온 채(확인 불가 포함) 0.5코어 이상 쓰는 파이썬. 그 밖의 파이썬은 목록만 출력한다.
학습 중: cv3_fx 전원 감시 (전원이 끊기면 종료 코드 3).
같은 모델인지 확인: 저장된 [FX] 예측 cv3_seedpred_E4csF1_S1_fold3.parquet의 kwh_2024와 비교한다. 다르면 보고서에 표시하고 종료 코드 1.
저장: outputs/report_fx_importance_20261103.md만. experiment_log, docs, fx_* 파일은 쓰지 않는다. 데이터 원본 행은 출력하지 않는다.
"""
from __future__ import annotations
import argparse, datetime, json, os, re, subprocess, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from validate import OUTD
from cv3 import FOLDS, E4
from cv3_seedsets import SETS, fmt, pred_path
from cv3_blend_seedsets import on_ac_power, power_str
from cv3_fx import FX_FEATS, NON_CLOUD, AB_PAIRS, TAG, attach_fx, make_cfg, start_watchdog

SET, FOLD = "S1", "fold3"
SEED = SETS[SET][0]                                  # 2024
OUT = f"{OUTD}/report_fx_importance_20261103.md"
EXIT_BUSY, EXIT_MISMATCH = 5, 1
TRAIN_RE = re.compile(r"cv3|train_final|run_all|exp_", re.I)   # 프레임 준비 중이거나 lightgbm을 불러오기 전인 순간까지 잡기 위한 이름 검사
CPU_SAMPLE, BUSY_CORES = 3, 0.5                      # 초, 코어. LightGBM을 불러온 프로세스가 이만큼 쓰면 학습으로 본다
PRED_TOL = 1e-6                                      # kWh. 저장 예측과 같은 모델인지 판단
GROUPS = {"F1-a": "ts+1", "F1-b": "대상일 ts 시 10~15 평균·최대·최소", "F1-c": "같은 시각 전 지점 평균",
          "F1-d": "A round 17−10 차이", "F1-e": "A−B 차이"}
GROUP_N = {"F1-a": 12, "F1-b": 36, "F1-c": 12, "F1-d": 3, "F1-e": 4}
SUFFIXES = ("_m2_d", "_lead1", "_dmax", "_dmin", "_day", "_fleet")   # 변수 이름에서 떼는 꼬리
FORMS = {"_lead1": "ts+1", "_day": "일 평균", "_dmax": "일 최대", "_dmin": "일 최소", "_fleet": "전 지점", "_m2_d": "round 차이"}


# ---------------------------------------------------------------- 학습 전 확인
def other_python() -> list[dict]:
    """이 프로세스와 그 부모 파이썬(venv 실행기)을 뺀 파이썬 프로세스 목록.
    Lgb = lib_lightgbm 로드 여부 (확인 불가면 None), Cores = CPU_SAMPLE초 동안 쓴 코어 수 (측정 불가면 None). 조회에 실패하면 예외."""
    ps = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8; $c0 = @{}; "
          "Get-Process -Name python* -ErrorAction SilentlyContinue | ForEach-Object { $c0[$_.Id] = $_.CPU }; "
          f"Start-Sleep -Seconds {CPU_SAMPLE}; "
          "$r = @(Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | ForEach-Object { $id = [int]$_.ProcessId; $lg = $null; $cores = $null; "
          "try { $p = Get-Process -Id $id -ErrorAction Stop; "
          f"if ($c0.ContainsKey($id)) {{ $cores = [math]::Round(($p.CPU - $c0[$id]) / {CPU_SAMPLE}, 2) }}; "
          "$lg = [bool]($p.Modules | Where-Object { $_.ModuleName -like 'lib_lightgbm*' }) } catch {}; "
          "[pscustomobject]@{ProcessId=$id; ParentProcessId=$_.ParentProcessId; CommandLine=$_.CommandLine; Lgb=$lg; Cores=$cores} }); "
          "ConvertTo-Json -InputObject $r -Compress")
    raw = subprocess.check_output(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps], encoding="utf-8", errors="replace").strip()
    rows = json.loads(raw) if raw else []
    parent = {r["ProcessId"]: r["ParentProcessId"] for r in rows}
    mine, pid = set(), os.getpid()
    while pid in parent and pid not in mine:
        mine.add(pid)
        pid = parent[pid]
    mine.add(os.getpid())
    return [r for r in rows if r["ProcessId"] not in mine]


def is_training(r: dict) -> bool:
    """학습 스크립트 이름이거나, LightGBM을 불러온 채(확인 불가 포함) CPU를 쓰고 있으면 학습으로 본다.
    pipeline을 import한 진단 스크립트도 lib_lightgbm이 로드되므로 로드 여부만으로는 판단하지 않는다."""
    if TRAIN_RE.search(r["CommandLine"] or ""):
        return True
    return r["Lgb"] is not False and (r["Cores"] is None or r["Cores"] >= BUSY_CORES)


def gate(stage: str) -> None:
    if on_ac_power() is not True:
        sys.exit(f"[중단] {stage}: 전원 상태 {power_str()} → 학습하지 않음")
    others = other_python()
    busy = [r for r in others if is_training(r)]
    for r in others:
        print(f"  [{'학습' if is_training(r) else '학습 아님'}] PID {r['ProcessId']} LightGBM {r['Lgb']}, 코어 {r['Cores']}: {r['CommandLine']}", flush=True)
    if busy:
        print(f"[중단] {stage}: 학습 프로세스 {len(busy)}개 → 학습하지 않음", flush=True)
        sys.exit(EXIT_BUSY)
    print(f"[확인] {stage}: {power_str()}, 학습 프로세스 없음 (다른 파이썬 {len(others)}개)", flush=True)


# ---------------------------------------------------------------- 분류
def f1_group(f: str) -> str:
    if f.endswith("_lead1"):
        return "F1-a"
    if f.endswith(("_day", "_dmax", "_dmin")):
        return "F1-b"
    if f.endswith("_fleet"):
        return "F1-c"
    if f.endswith("_m2_d"):
        return "F1-d"
    if f in AB_PAIRS:
        return "F1-e"
    raise ValueError(f"묶음을 정할 수 없는 열: {f}")


def f1_var(f: str) -> str:
    """원본 변수. A−B 차이는 두 변수의 차이라 나누지 않고 자기 이름으로 둔다."""
    if f in AB_PAIRS:
        return f
    for s in SUFFIXES:
        if f.endswith(s):
            return f[:-len(s)]
    raise ValueError(f"변수를 정할 수 없는 열: {f}")


def f1_form(f: str) -> str:
    if f in AB_PAIRS:
        return "A−B"
    for s in SUFFIXES:
        if f.endswith(s):
            return FORMS[s]
    raise ValueError(f"표현을 정할 수 없는 열: {f}")


def importance_table(model, feats: list[str]) -> pd.DataFrame:
    """gain(전체 나무)과 비율·순위. 합계와 열 구성을 검사한다."""
    names = model.feature_name()
    if names != feats:
        raise AssertionError("모델 열 순서가 피처 목록과 다름")
    gain = model.feature_importance(importance_type="gain")
    trees = model.num_trees()
    if trees != P.N_ROUNDS or not np.array_equal(gain, model.feature_importance(importance_type="gain", iteration=trees)):
        raise AssertionError(f"gain이 전체 나무 기준이 아님 (나무 {trees}개)")
    t = pd.DataFrame({"feature": feats, "gain": gain.astype("float64")})
    t["share"] = t.gain / t.gain.sum() * 100
    t["rank"] = t.gain.rank(ascending=False, method="min").astype(int)
    t["is_f1"] = t.feature.isin(FX_FEATS)
    fx = t[t.is_f1].copy()
    if len(t) != 151 or len(fx) != 67:
        raise AssertionError(f"열 수가 다름: 전체 {len(t)}, F1 {len(fx)}")
    fx["group"], fx["var"], fx["form"] = fx.feature.map(f1_group), fx.feature.map(f1_var), fx.feature.map(f1_form)
    if fx.group.value_counts().to_dict() != GROUP_N:
        raise AssertionError(f"묶음별 열 수가 다름: {fx.group.value_counts().to_dict()}")
    if set(fx["var"]) != set(NON_CLOUD) | set(AB_PAIRS):
        raise AssertionError(f"변수 목록이 다름: {sorted(set(fx['var']) ^ (set(NON_CLOUD) | set(AB_PAIRS)))}")
    t = t.merge(fx[["feature", "group", "var", "form"]], on="feature", how="left")
    return t


def check_pred(day: pd.DataFrame) -> dict:
    """저장된 [FX] 시드 예측과 비교 (run_fold와 같이 예측 행이 없는 실적 행은 0)."""
    p = pred_path(TAG, SET, FOLD)
    col = f"kwh_{SEED}"
    saved = pd.read_parquet(p, columns=["site_id", "ts", col])
    saved["ts"] = saved.ts.dt.as_unit("us")
    m = saved.merge(day.assign(ts=day.ts.dt.as_unit("us")), on=["site_id", "ts"], how="left")
    diff = np.abs(m[col].to_numpy(dtype="float64") - m.kwh.fillna(0.0).to_numpy(dtype="float64"))
    return {"rows": len(m), "matched": int(m.kwh.notna().sum()), "max_diff": float(diff.max()),
            "ok": bool(len(m) == len(saved) and diff.max() <= PRED_TOL)}


# ---------------------------------------------------------------- 보고서
def md_table(rows: list[dict], align: dict | None = None) -> str:
    cols = list(rows[0])
    align = align or {}
    head = "| " + " | ".join(cols) + " |\n|" + "|".join(align.get(c, "---") for c in cols) + "|\n"
    return head + "\n".join("| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows) + "\n"


R = "---:"


def build_report(t: pd.DataFrame, info: dict) -> str:
    fx, base = t[t.group.notna()], t[t.group.isna()]
    if len(base) != 84 or abs(fx.share.sum() + base.share.sum() - 100) > 1e-6:
        raise AssertionError("기존·F1 합계가 100%가 아님")
    f1_total = fx.share.sum()

    g = fx.groupby("group").agg(n=("share", "size"), share=("share", "sum"), best=("rank", "min")).sort_values("share", ascending=False)
    g_rows = [{"순위": i + 1, "묶음": k, "내용": GROUPS[k], "열 수": int(r.n), "전체 gain 비율 %": f"{r.share:.2f}",
               "F1 안 비율 %": f"{r.share / f1_total * 100:.1f}", "열당 평균 %": f"{r.share / r.n:.3f}", "최고 열 전체 순위": int(r.best)}
              for i, (k, r) in enumerate(g.iterrows())]

    forms = ["ts+1", "일 평균", "일 최대", "일 최소", "전 지점", "round 차이", "A−B"]
    v = fx.groupby("var").agg(n=("share", "size"), share=("share", "sum"), best=("rank", "min")).sort_values("share", ascending=False)
    piv = fx.pivot_table(index="var", columns="form", values="share", aggfunc="sum")
    v_rows = []
    for i, (k, r) in enumerate(v.iterrows()):
        row = {"순위": i + 1, "변수": f"`{k}`", "열 수": int(r.n), "합계 %": f"{r.share:.2f}", "열당 평균 %": f"{r.share / r.n:.3f}"}
        for c in forms[:-1]:                         # A−B는 한 열뿐이라 합계와 같아 칸을 두지 않는다
            row[c] = f"{piv.loc[k, c]:.2f}" if c in piv.columns and not np.isnan(piv.loc[k, c]) else ""
        v_rows.append(row)

    b_top = base.sort_values("gain", ascending=False).head(10)
    b_rows = [{"기존 안 순위": i + 1, "피처": f"`{r.feature}`", "전체 gain 비율 %": f"{r.share:.2f}", "전체 151개 순위": int(r["rank"])}
              for i, (_, r) in enumerate(b_top.iterrows())]

    a_rows = [{"전체 순위": int(r["rank"]), "피처": f"`{r.feature}`", "묶음": r.group, "gain 비율 %": f"{r.share:.3f}"}
              for _, r in fx.sort_values("gain", ascending=False).iterrows()]

    a = fx[fx.group == "F1-a"].sort_values("gain", ascending=False)
    a_top, a_rest = a.head(2), a.iloc[2:]
    a_two = f"`{a_top.feature.iloc[0]}`·`{a_top.feature.iloc[1]}`"
    in_top = {n: int((t[t["rank"] <= n].group.notna()).sum()) for n in (10, 20, 50)}
    zero = int((t.gain == 0).sum())
    top_g, top_v, top_f, top_b = g.index[0], v.index[0], fx.sort_values("gain", ascending=False).iloc[0], b_top.iloc[0]
    al_g = {"순위": R, "열 수": R, "전체 gain 비율 %": R, "F1 안 비율 %": R, "열당 평균 %": R, "최고 열 전체 순위": R}
    al_v = {c: R for c in v_rows[0] if c != "변수"}
    al_b = {"기존 안 순위": R, "전체 gain 비율 %": R, "전체 151개 순위": R}
    al_a = {"전체 순위": R, "gain 비율 %": R}
    chk = info["pred"]
    pred_line = (f"같음. 저장 예측 {chk['rows']:,}행 중 {chk['matched']:,}행이 이 모델의 예측과 짝지어졌고 최대 차이 {chk['max_diff']:.2e} kWh (허용 {PRED_TOL:.0e})입니다."
                 if chk["ok"] else f"**다름. 최대 차이 {chk['max_diff']:.2e} kWh (허용 {PRED_TOL:.0e}). 이 표는 [FX] 모델의 값이라고 볼 수 없습니다.**")
    warn = "" if chk["ok"] else "**경고: 저장된 [FX] 예측과 이 모델의 예측이 다릅니다. 아래 표를 [FX] 모델 값으로 읽지 마세요.**\n\n"

    return f"""# F1 피처 중요도 (2026-11-03, 판정 없음)

{warn}**요약: F1 67개의 gain 합은 전체의 {f1_total:.1f}%이고, 기존 84개는 {base.share.sum():.1f}%입니다. 묶음은 {top_g}({g.share.iloc[0]:.2f}%)가, 변수는 `{top_v}`({v.share.iloc[0]:.2f}%)가 가장 큽니다. F1-a {a.share.sum():.2f}% 중 {a_top.share.sum():.2f}%는 {a_two} 두 열입니다. F1 열 중 최고는 `{top_f.feature}`({top_f.share:.2f}%, 전체 {int(top_f['rank'])}위)이고, 기존 84개 중 최고는 `{top_b.feature}`({top_b.share:.2f}%, 전체 {int(top_b['rank'])}위)입니다.**

판정 없는 진단입니다. W를 계산하지 않았고, F1 피처 목록·운영 모델·제출 파일을 바꾸지 않았습니다.

## 설정

| 항목 | 값 |
|---|---|
| 모델 | [FX] F1: `cv3_fx.make_cfg` (`{{**E4, "target": "cs"}}` + F1 67개), 피처 {len(t)}개, 나무 {info['trees']}개 |
| fold·시드 | {FOLD} (학습 = 대상 시각 {info['start']} 이전, {info['n_train']:,}행), 시드 세트 {SET}의 첫 시드 {SEED} |
| 저장된 [FX] 예측(`kwh_{SEED}`)과 비교 | {pred_line} |
| 실행 | {info['stamp']} 시작, 학습 {info['train_time']}, 전체 {info['total_time']}, {info['p0']} → {info['p1']} |
| 재현 | `python src/diag_fx_importance.py` |

비율은 151개 전체 gain 합에 대한 %입니다.

## 1. F1 묶음별

{md_table(g_rows, al_g)}
F1-a는 {a_two} 두 열이 {a_top.share.sum():.2f}%이고, 나머지 {len(a_rest)}개 합은 {a_rest.share.sum():.2f}%(열당 {a_rest.share.mean():.3f}%)입니다.

## 2. F1 변수별

A−B 차이 4개는 두 변수의 차이라 나누지 않고 따로 두었습니다. `wa_humidity`·`wa_rain`·`wa_wind_speed`는 round 차이 열이 하나 더 있어 6개입니다.

{md_table(v_rows, al_v)}
표현별 칸의 단위도 전체 gain 비율 %입니다.

## 3. 기존 84개 상위 10개

{md_table(b_rows, al_b)}
151개 모델 안에서 잰 값입니다. F1 열과 gain을 나눠 가지므로, F1이 없는 cs 모델의 비율·순위와 같지 않을 수 있습니다.

## 4. 전체 순위 안의 F1 열

전체 상위 10위 안 {in_top[10]}개, 20위 안 {in_top[20]}개, 50위 안 {in_top[50]}개입니다. gain이 0인 열은 151개 중 {zero}개입니다.

## 5. 읽을 때 주의

- **gain은 W 감소액이 아닙니다.** 학습 구간의 분할 이득 합(표본 가중치 포함)입니다. L1 학습이라 실제 L1 손실 감소가 아니라 gradient 기준 분할 점수입니다. 어떤 표현이 [FX]의 ΔW를 만들었는지는 이 표로 알 수 없고, 빼 보는 실험을 해야 합니다.
- **학습 구간의 gain이라 과적합 분할도 점수에 들어갑니다.** 전 지점 평균(`_fleet`)은 같은 시각의 모든 발전소가 같은 값이라, 시각을 구분하는 데 쓰였을 수 있습니다 [추론].
- **시드 1개, fold 1개입니다.** 비슷한 값끼리의 순위는 시드만 바꿔도 뒤바뀔 수 있습니다. 이번에는 그 폭을 재지 않았습니다.
- **비슷한 열끼리 gain이 나뉩니다.** 서로 상관이 높은 열은 분할을 나눠 가지므로, 열 하나의 값이 작아도 그 정보가 쓸모없다는 뜻은 아닙니다.
- **합계는 열 수가 많은 묶음에 유리합니다.** 묶음·변수 사이 비교는 열당 평균도 함께 봅니다.
- **fold3 학습 구간의 값입니다.** 이 구간은 B round 10과 17이 대부분 같은 시기라, 전체 구간으로 학습하는 제출 모델과는 다를 수 있습니다.

## 부록. F1 67개 전체

{md_table(a_rows, al_a)}"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true", help="전원·학습 프로세스 확인만 하고 끝낸다")
    a = ap.parse_args()
    t0 = time.time()
    stamp = f"{datetime.datetime.now():%Y-%m-%d %H:%M}"
    gate("시작 전")
    if a.check_only:
        return
    if not os.path.exists(pred_path(TAG, SET, FOLD)):
        sys.exit(f"[중단] 저장된 [FX] 예측 없음: {pred_path(TAG, SET, FOLD)}")
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    smp = P.load_smp_train()
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
    del gen
    src = attach_fx(F, "train", sites)
    cfg = make_cfg(src)
    feats = P.feats_for(cfg)
    if len(feats) != 151 or feats[:84] != P.feats_for(E4) or feats[84:] != FX_FEATS:
        sys.exit(f"[중단] 피처 구성이 [FX]와 다름 (피처 {len(feats)}개)")
    print(f"프레임 준비 {fmt(time.time() - t0)} | 피처 {len(feats)}개, 새 열 원천 시각 최댓값 {max(src.values())}분", flush=True)

    _, start, end = next(x for x in FOLDS if x[0] == FOLD)
    ts = F[17].ts
    tr_mask = ((ts < start) & ~F[17].exclude).to_numpy()       # cv3_seedsets.run_fold와 같음
    sel = ((ts >= start) & (ts <= end)).to_numpy()
    PR = {r: F[r][sel].reset_index(drop=True) for r in P.ROUNDS}
    gate("학습 직전")
    p0 = power_str()
    stop = start_watchdog(note=False)                # note=False: fx_status.txt에 쓰지 않음. 전원이 끊기면 종료 코드 3
    t1 = time.time()
    kwh, models, mfeats = P.train_predict({**cfg, "params": {"seed": SEED}}, F, PR, tr_mask, smp, return_models=True)
    stop.set()
    train_time, p1 = fmt(time.time() - t1), power_str()
    print(f"학습 {train_time} | {p0} → {p1}", flush=True)
    if mfeats != feats or len(models) != 1:
        sys.exit("[중단] 학습 결과의 피처 목록 또는 모델 수가 다름")

    chk = check_pred(PR[17][["site_id", "ts"]].assign(kwh=kwh))
    print(f"저장 예측 비교: {chk}", flush=True)
    t = importance_table(models[0], feats)
    info = {"pred": chk, "trees": models[0].num_trees(), "start": f"{start:%Y-%m-%d %H:%M}", "n_train": int(tr_mask.sum()), "stamp": stamp,
            "train_time": train_time, "total_time": fmt(time.time() - t0), "p0": p0, "p1": p1}
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(build_report(t, info))
    print(f"저장: {OUT}", flush=True)
    if not chk["ok"]:
        sys.exit(EXIT_MISMATCH)


if __name__ == "__main__":
    main()
