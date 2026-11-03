"""시차별 Spearman 상관 진단 (2026-11-03, 학습 없음, 판정 없음).

    python src/diag_lag_corr.py              # 합성 검사 → 실데이터 대조 → 계산 → 보고서
    python src/diag_lag_corr.py --test       # 합성 검사만

fold3 학습 행의 낮 시간(ts 시 7~18)에서 cs 타깃과 예보 7개 변수의 시차별(ts−2 ~ ts+2, 같은 대상일 안) Spearman 상관을 구하고,
변수마다 |상관|이 가장 큰 시차를 표시한다. 해석 기준 (사용자 지시, 2026-11-03 12:35 고정, 결과 보기 전):
  7개 중 4개 이상이 ts+1에서 가장 크면 "시각 정렬 가설(H2)", 습도만 ts+1이면 "물리 가설(H1)", 그 밖은 "판단 보류".

규칙 문구에 없는 세부 해석 (결과를 보기 전 코드에 고정, 보고서 1장 표):
  행       = pipeline.train_frames의 F[17] (elev>0) 중 ~exclude, ts < fold3 시작(2024-06-01 01:00), ts 시 7~18.
  cs 타깃  = clip(y ÷ max(ghi_cs/1000, 0.05), 0, 3). train_predict의 target=cs와 같다. y = 이용률 0~1.2.
  round 17 = round 17 행만 쓴다. 빈칸을 round 10이나 B 예보로 채우지 않는다. (round 10 채움본은 참고 표로만)
  비교 행  = 변수별로 다섯 시차 값이 모두 있는 행. 시차끼리 같은 행을 비교하기 위해서다.
  습도만 ts+1 = wa_humidity·wb_rel_hum 둘 다 ts+1이고 나머지 5개는 아님. 하나만 ts+1이면 "판단 보류"로 두고 따로 표시한다.
참고 표(해석 기준에 안 씀): round 10 채움본, 같은 시·같은 달 안 상관, 구간별 최고 시차.

생성 시각 (원천 시각 = 대상일 D 0시 기준 분, 예측 시점 기준 D-1 17:00 = −420). 새 피처를 만들지 않으며 학습 입력에 쓰지 않는다.
  시차 값 전부: round 17 = D-1 17:00 발행(−420), 같은 대상일의 같은 발행분. 참고 표의 채운 칸만 round 10 = D-1 10:00 발행(−840).
  y(이용률): fold3 학습 구간의 실적. 진단 전용. 평가 구간 데이터와 SMP는 상관 계산에 쓰지 않는다.
저장: outputs/report_lag_corr_20261103.md만. 기존 파일을 고치지 않고, 데이터 원본 행을 출력하지 않는다.
"""
from __future__ import annotations
import argparse, datetime, os, sys, time
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from validate import OUTD
from cv3 import FOLDS
from cv3_fx import fx_station, positions, pick

OUT = f"{OUTD}/report_lag_corr_20261103.md"
A_VARS, B_VARS = ["wa_humidity", "wa_cloud", "wa_temp", "wa_wind_speed"], ["wb_rel_hum", "wb_cloud", "wb_temp"]
VARS = ["wa_humidity", "wb_rel_hum", "wa_cloud", "wb_cloud", "wa_temp", "wb_temp", "wa_wind_speed"]
LAGS = [-2, -1, 0, 1, 2]
LAG_NAME = {-2: "ts−2", -1: "ts−1", 0: "ts", 1: "ts+1", 2: "ts+2"}
HOURS = range(7, 19)
HUMID = {"wa_humidity", "wb_rel_hum"}
H2, H1, HOLD = "시각 정렬 가설(H2)", "물리 가설(H1)", "판단 보류"
MIN_CELL = 50                                        # 같은 시·같은 달 칸의 최소 행 수


# ---------------------------------------------------------------- 계산 부품
def day_index(grid: pd.DatetimeIndex) -> np.ndarray:
    """대상일 번호 = (ts − 1시간)의 날짜. fx_station과 같다."""
    return (grid.tz_localize(None) - pd.Timedelta(hours=1)).to_numpy().astype("datetime64[D]").astype(np.int64)


def lagged(x: np.ndarray, day2: np.ndarray, lag: int) -> np.ndarray:
    """(관측소 × 시각) 배열의 시차 값. lag=+1이면 ts+1, lag=−1이면 ts−1. 같은 대상일 밖은 NaN."""
    if lag == 0:
        return x
    k = -lag                                         # _shift2: k>0 = ts−k, k<0 = ts+|k|
    return np.where(P._shift2(day2, k) == day2, P._shift2(x, k), np.nan)


def rho(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman (동순위 평균 순위의 Pearson)."""
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def lag_rhos(L: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, int]:
    """L = (행, 시차). 다섯 시차 값이 모두 있는 행만 쓴다."""
    ok = np.isfinite(L).all(axis=1) & np.isfinite(y)
    ry = rankdata(y[ok])
    return np.array([np.corrcoef(rankdata(L[ok, j]), ry)[0, 1] for j in range(len(LAGS))]), int(ok.sum())


def cell_rhos(L: np.ndarray, y: np.ndarray, key: np.ndarray) -> tuple[np.ndarray, int]:
    """칸(시 × 달)별 Spearman의 행 수 가중 평균. 행이 적거나 값이 일정한 칸은 뺀다. 반환 (시차별 값, 쓴 칸 수)."""
    ok = np.isfinite(L).all(axis=1) & np.isfinite(y)
    L_, y_, key_ = L[ok], y[ok], key[ok]
    tot, wsum, cells = np.zeros(len(LAGS)), 0, 0
    for k in np.unique(key_):
        m = key_ == k
        n = int(m.sum())
        if n < MIN_CELL or np.ptp(y_[m]) == 0 or (np.ptp(L_[m], axis=0) == 0).any():
            continue
        ry = rankdata(y_[m])
        tot += n * np.array([np.corrcoef(rankdata(L_[m, j]), ry)[0, 1] for j in range(len(LAGS))])
        wsum += n
        cells += 1
    return tot / wsum, cells


def best_of(rhos: np.ndarray) -> tuple[int, float]:
    """(|상관|이 가장 큰 시차, 1·2위 |상관| 차이). 동률은 앞 시차 (반올림 전 값이라 실제로 나오지 않음)."""
    a = np.abs(rhos)
    top2 = np.sort(a)[-2:]
    return LAGS[int(np.argmax(a))], float(top2[1] - top2[0])


def verdict(best: dict) -> str:
    """사용자 지시 해석 기준. best = {변수: 최고 시차}."""
    at = {v for v, b in best.items() if b == 1}
    if len(at) >= 4:
        return H2
    if at == HUMID:
        return H1
    return HOLD


# ---------------------------------------------------------------- 검사
def selftest() -> None:
    grid = pd.date_range("2024-01-01 01:00", "2024-01-03 00:00", freq="h", tz="Asia/Seoul").as_unit("us")
    x = np.arange(len(grid), dtype="float64")[None, :]
    d = np.broadcast_to(day_index(grid).astype("float64"), x.shape)
    assert lagged(x, d, 1)[0, 0] == 1 and lagged(x, d, -1)[0, 1] == 0 and lagged(x, d, 2)[0, 21] == 23 and lagged(x, d, -2)[0, 26] == 24, "시차 방향"
    assert np.isnan(lagged(x, d, 1)[0, 23]) and np.isnan(lagged(x, d, -1)[0, 24]), "ts+1·ts−1이 대상일을 넘음"
    assert np.isnan(lagged(x, d, 2)[0, 22]) and np.isnan(lagged(x, d, -2)[0, 25]), "ts+2·ts−2가 대상일을 넘음"
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 9, 500).astype(float), rng.normal(size=500)        # 동순위 포함
    assert abs(rho(a, b) - spearmanr(a, b).statistic) < 1e-12, "Spearman 계산"
    L = np.column_stack([rng.normal(size=500) for _ in LAGS])
    want = [spearmanr(L[:, j], b).statistic for j in range(5)]
    assert np.allclose(lag_rhos(L, b)[0], want), "lag_rhos"
    b2, L2 = b.copy(), L.copy()
    b2[0], L2[1, 3] = np.nan, np.nan
    assert lag_rhos(L2, b2)[1] == 498, "공통 행"
    assert best_of(np.array([0.1, -0.5, 0.3, 0.2, 0.0])) == (-1, 0.2) or abs(best_of(np.array([0.1, -0.5, 0.3, 0.2, 0.0]))[1] - 0.2) < 1e-12, "최고 시차"
    assert best_of(np.array([0.1, -0.5, 0.3, 0.2, 0.0]))[0] == -1, "최고 시차 (음수 상관)"
    # 칸 하나면 가중 평균 = 그 칸의 상관
    assert np.allclose(cell_rhos(L, b, np.zeros(500))[0], want), "cell_rhos"
    v = lambda at: verdict({k: (1 if k in at else 0) for k in VARS})
    assert v(VARS) == H2 and v(VARS[:4]) == H2 and v(VARS[2:6]) == H2, "H2"
    assert v(["wa_humidity", "wb_rel_hum"]) == H1, "H1"
    assert v(["wa_humidity"]) == HOLD and v(["wb_rel_hum"]) == HOLD and v([]) == HOLD, "습도 하나·없음"
    assert v(["wa_humidity", "wb_rel_hum", "wa_temp"]) == HOLD and v(["wa_cloud", "wa_temp", "wb_temp"]) == HOLD, "그 밖"
    print("합성 검사 통과: 시차 방향·대상일 경계·Spearman·공통 행·해석 기준", flush=True)


def check_real(d: pd.DataFrame, blocks: dict, posA, posB, fa: pd.DataFrame) -> list[str]:
    """실데이터 대조: 채움본을 기존 파이프라인 열과 비교한다. 다르면 예외."""
    notes = []
    for c, ref, pos in (("wb_temp", "wb_temp", posB), ("wb_rel_hum", "wb_rel_hum", posB), ("wb_cloud", "wb_cloud", posB)):
        a, b = pick(blocks[c]["fill"], pos), d[ref].to_numpy(dtype="float64")
        both = np.isfinite(a) & np.isfinite(b)
        if (np.isfinite(a) != np.isfinite(b)).any() or np.abs(a[both] - b[both]).max() > 1e-3:
            raise AssertionError(f"ts 값이 프레임과 다름: {c}")
    notes.append("ts 값(채움본): B 3개 열이 프레임 값과 같음")
    x = blocks["wb_cloud"]
    a, b = pick(lagged(x["fill"], x["day2"], 1), posB), d["wb_cloud_lead1"].to_numpy(dtype="float64")
    both = np.isfinite(a) & np.isfinite(b)
    if (np.isfinite(a) != np.isfinite(b)).any() or np.abs(a[both] - b[both]).max() > 1e-3:
        raise AssertionError("ts+1이 프레임의 wb_cloud_lead1과 다름 → 시차 방향 확인 필요")
    notes.append("ts+1(채움본): `wb_cloud_lead1`과 같음")
    o = fx_station(fa, "wa_station", ["wa_humidity"], 17)
    x = blocks["wa_humidity"]
    if not (o["stations"] == x["stations"] and o["grid"].equals(x["grid"])
            and np.array_equal(o["vals"]["wa_humidity_lead1"], lagged(x["fill"], x["day2"], 1), equal_nan=True)):
        raise AssertionError("ts+1이 F1의 wa_humidity_lead1 계산과 다름")
    notes.append("ts+1(채움본): F1 `wa_humidity_lead1` 계산(`cv3_fx.fx_station`)과 같음")
    return notes


# ---------------------------------------------------------------- 보고서
def md_table(rows: list[dict], left: tuple = ()) -> str:
    cols = list(rows[0])
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" if c in left else "---:" for c in cols) + "|\n"
    return head + "\n".join("| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows) + "\n"


def rho_rows(res: dict, with_n: bool = True) -> list[dict]:
    rows = []
    for v in VARS:
        rhos, n = res[v]
        b, gap = best_of(rhos)
        row = {"변수": f"`{v}`"}
        if with_n:
            row["비교 행 수"] = f"{n:,}"
        for lag, x in zip(LAGS, rhos):
            row[LAG_NAME[lag]] = f"**{x:+.4f}**" if lag == b else f"{x:+.4f}"
        row["최고 시차"] = LAG_NAME[b]
        row["1·2위 차이"] = f"{gap:.4f}"
        rows.append(row)
    return rows


def count_ts1(res: dict) -> int:
    return sum(best_of(res[v][0])[0] == 1 for v in VARS)


def build_report(R: dict, info: dict) -> str:
    best = {v: best_of(R["main"][v][0])[0] for v in VARS}
    label = verdict(best)
    at = [v for v in VARS if best[v] == 1]
    counts = pd.Series([LAG_NAME[best[v]] for v in VARS]).value_counts()
    dist = ", ".join(f"{LAG_NAME[l]} {int(counts[LAG_NAME[l]])}개" for l in LAGS if LAG_NAME[l] in counts)
    at_txt = ", ".join(f"`{v}`" for v in at) if at else "없음"
    loose = ""
    if len(at) == 1 and at[0] in HUMID:
        loose = (f"\n\n습도 두 변수 중 `{at[0]}`만 ts+1입니다. 고정한 해석에서는 둘 다 ts+1이어야 H1이라 판단 보류로 두었습니다. "
                 "\"습도만\"을 습도 변수 중 일부도 포함하는 뜻으로 읽으면 H1이 됩니다.")
    names = lambda vs: ", ".join(f"`{v}`" for v in vs) if vs else "없음"
    why = ""
    if label == HOLD:
        other, miss = [v for v in at if v not in HUMID], [v for v in VARS if v in HUMID and v not in at]
        why = f" ts+1이 {len(at)}개라 H2 기준(4개 이상)에 못 미칩니다."
        if other:
            why += f" 습도 외 {names(other)}도 ts+1이라 H1도 아닙니다."
        if miss:
            why += f" 습도 중 {names(miss)}가 ts+1이 아니라 H1도 아닙니다."
    cell_res = {v: R["cell"][v] for v in VARS}
    cell_best = {v: best_of(cell_res[v][0])[0] for v in VARS}
    edge_main = [v for v in VARS if abs(best[v]) == 2]
    edge_cell = [v for v in VARS if abs(cell_best[v]) == 2]
    flip = [v for v in VARS if np.sign(R["main"][v][0][LAGS.index(best[v])]) != np.sign(cell_res[v][0][LAGS.index(cell_best[v])])]
    cells_txt = f"{info['cells_min']}개" if info["cells_min"] == info["cells_max"] else f"변수별 {info['cells_min']}~{info['cells_max']}개"
    win_rows = []
    for v in VARS:
        row = {"변수": f"`{v}`"}
        for name, res in R["windows"].items():
            b, _ = best_of(res[v][0])
            row[name] = f"{LAG_NAME[b]} ({res[v][0][LAGS.index(b)]:+.3f})"
        win_rows.append(row)
    win_counts = ", ".join(f"{n} {count_ts1(r)}개" for n, r in R["windows"].items())
    win_n = ", ".join(f"{n} {r[VARS[0]][1]:,}행" for n, r in R["windows"].items())
    return f"""# 시차별 Spearman 상관 (2026-11-03, 판정 없음)

**해석: {label}. |상관|이 가장 큰 시차가 ts+1인 변수는 7개 중 {len(at)}개입니다 ({at_txt}). 시차 분포는 {dist}입니다.{why}**{loose}

학습하지 않은 진단입니다. 모델·피처·제출 파일을 바꾸지 않았고, 데이터 원본 행을 출력하지 않았습니다. 재현: `python src/diag_lag_corr.py` ({info['total_time']}, {info['stamp']} 실행).

**해석 기준 (사용자 지시, 2026-11-03 12:35 고정, 결과 보기 전):** 7개 중 4개 이상이 ts+1에서 가장 크면 "시각 정렬 가설(H2)", 습도만 ts+1이면 "물리 가설(H1)", 그 밖은 "판단 보류".

## 1. 결과를 보기 전 코드에 고정한 세부 해석

| 항목 | 고정한 해석 |
|---|---|
| 행 | fold3 학습 행(`F[17]`, elev>0, `~exclude`, ts < 2024-06-01 01:00) 중 ts 시 7~18, {info['n_rows']:,}행 |
| cs 타깃 | clip(이용률 ÷ max(ghi_cs/1000, 0.05), 0, 3). `train_predict`의 target=cs와 같음 |
| round 17 | round 17 행만. 빈칸을 round 10이나 B 예보로 채우지 않음 |
| 비교 행 | 변수별로 다섯 시차 값이 모두 있는 행. 시차끼리 같은 행을 비교함 |
| "습도만 ts+1" | `wa_humidity`·`wb_rel_hum` 둘 다 ts+1이고 나머지 5개는 아님. 하나만이면 판단 보류로 두고 따로 표시 |

## 2. 시차별 상관 (해석 기준 적용 대상)

굵은 글씨가 변수별 |상관| 최대입니다. "1·2위 차이"는 가장 큰 |상관|과 두 번째 |상관|의 차이입니다.

{md_table(rho_rows(R['main']), left=('변수',))}
## 3. 참고 (해석 기준에 안 씀)

### 3-1. 같은 시·같은 달 안의 상관

시각과 계절이 같은 행끼리 상관을 구해(시 × 달 칸, 칸당 {MIN_CELL}행 이상, 칸 수 {cells_txt}) 행 수로 가중 평균했습니다. 일변화와 계절 변화의 영향을 뺀 값입니다. ts+1이 최고인 변수는 {count_ts1(cell_res)}개입니다. 최고 시차 값의 부호가 2장과 반대인 변수는 {names(flip)}입니다.

{md_table(rho_rows(cell_res, with_n=False), left=('변수',))}
### 3-2. 구간별 최고 시차

괄호는 그 시차의 상관입니다. ts+1이 최고인 변수 수는 {win_counts}입니다. `wa_humidity` 비교 행 수는 {win_n}입니다.

{md_table(win_rows, left=('변수',))}
### 3-3. round 10으로 빈칸을 채운 경우 (F1 `_lead1`과 같은 입력)

ts+1이 최고인 변수는 {count_ts1(R['fill'])}개입니다.

{md_table(rho_rows(R['fill']), left=('변수',))}
## 4. 읽을 때 주의

- **p값을 내지 않았습니다.** 같은 관측소의 값이 여러 발전소 행에 반복되고 시간 자기상관도 커서, 행 수만큼의 독립 표본이 아닙니다. 1·2위 차이가 작으면 최고 시차를 강한 근거로 읽지 않습니다.
- **2장은 시각·계절 패턴이 섞인 상관입니다.** 일변화가 큰 변수는 시차를 바꾸면 위상도 함께 바뀌어, 시각 정렬과 무관하게 값이 달라질 수 있습니다. 그래서 3-1을 함께 냅니다.
- **최고 시차가 창 끝(ts−2, ts+2)이면 진짜 최고는 창 밖일 수 있습니다.** 2장에서는 {names(edge_main)}, 3-1에서는 {names(edge_cell)}입니다. 이런 변수는 "그 시차가 최고"가 아니라 "그쪽으로 갈수록 커진다"로 읽습니다.
- **단조 상관만 봅니다.** 상호작용과 비단조 관계는 잡지 못하므로, 이 표가 gain의 크기를 직접 설명하지는 않습니다.
- **H1·H2는 해석 기준에 따른 분류입니다.** 어느 가설이 맞다고 확정하는 시험은 아닙니다.

## 부록. 계산 검사

{chr(10).join('- ' + n for n in info['notes'])}
"""


# ---------------------------------------------------------------- 실행
def station_block(f: pd.DataFrame, st: str, c: str) -> dict:
    """관측소 × 시각 격자의 round 17 값. raw = round 17만, fill = 빈칸을 round 10으로 채움 (prep_station·fx_station과 같은 격자)."""
    grid = pd.date_range(f.ts.min(), f.ts.max(), freq="h").as_unit("us")
    stations = sorted(f[st].unique())
    idx = pd.MultiIndex.from_product([stations, grid], names=[st, "ts"])
    main = f[f["round"] == 17].set_index([st, "ts"])[c].reindex(idx)
    alt = f[f["round"] == 10].set_index([st, "ts"])[c].reindex(idx)
    shape = (len(stations), len(grid))
    return {"stations": stations, "grid": grid, "raw": main.to_numpy(dtype="float64").reshape(shape),
            "fill": main.combine_first(alt).to_numpy(dtype="float64").reshape(shape),
            "day2": np.broadcast_to(day_index(grid).astype("float64"), shape)}


def lag_matrix(x: dict, kind: str, pos) -> np.ndarray:
    return np.column_stack([pick(lagged(x[kind], x["day2"], lag), pos) for lag in LAGS])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="합성 검사만")
    a = ap.parse_args()
    selftest()
    if a.test:
        return
    t0 = time.time()
    stamp = f"{datetime.datetime.now():%Y-%m-%d %H:%M}"
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    smp = P.load_smp_train()                         # train_frames 인자. 상관 계산에는 쓰지 않음
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet")
    gen["ts"] = gen.ts.dt.as_unit("us")
    F = P.train_frames(gen, sites, P.load_forecasts("train"), smp)
    del gen
    _, start, _ = next(x for x in FOLDS if x[0] == "fold3")
    d = F[17]
    keep = ((d.ts < start) & ~d.exclude & d.ts.dt.hour.isin(list(HOURS))).to_numpy()
    d = d.loc[keep, ["site_id", "ts", "y", "ghi_cs", "wb_temp", "wb_rel_hum", "wb_cloud", "wb_cloud_lead1"]].reset_index(drop=True)
    del F
    if d.ts.max() >= start or not d.ts.dt.hour.isin(list(HOURS)).all():
        sys.exit("[중단] 행 조건이 다름")
    y = np.clip(d.y.to_numpy(dtype="float64") / P.cs_denom(d), 0.0, P.CS_RATIO_MAX)
    print(f"행 {len(d):,}개, ts {d.ts.min():%Y-%m} ~ {d.ts.max():%Y-%m}, cs 타깃 결측 {int(np.isnan(y).sum())} | {time.time() - t0:.0f}초", flush=True)

    fa = pd.read_parquet(f"{P.PROC}/forecast_wa_train.parquet", columns=["wa_station", "round", "ts"] + A_VARS)
    fb = pd.read_parquet(f"{P.PROC}/forecast_wb_train.parquet", columns=["wb_station", "round", "ts"] + B_VARS)
    blocks = {c: station_block(fa, "wa_station", c) for c in A_VARS} | {c: station_block(fb, "wb_station", c) for c in B_VARS}
    posA = positions(d, sites, blocks[A_VARS[0]], "wa_station")
    posB = positions(d, sites, blocks[B_VARS[0]], "wb_station")
    pos_of = {c: posA for c in A_VARS} | {c: posB for c in B_VARS}
    notes = check_real(d, blocks, posA, posB, fa)
    # 실데이터 Spearman을 scipy와 대조 (앞 시차 하나, 값은 출력하지 않음)
    L0 = lag_matrix(blocks[VARS[0]], "raw", pos_of[VARS[0]])
    ok0 = np.isfinite(L0).all(axis=1)
    if abs(lag_rhos(L0, y)[0][2] - spearmanr(L0[ok0, 2], y[ok0]).statistic) > 1e-10:
        raise AssertionError("실데이터 Spearman이 scipy와 다름")
    notes.append("실데이터 Spearman: `wa_humidity` ts에서 scipy `spearmanr`와 같음")
    notes.append("합성 검사: 시차 방향, 대상일 경계, 공통 행, 해석 기준의 분기")
    for n in notes:
        print("  " + n, flush=True)
    del fa, fb

    hour, month = d.ts.dt.hour.to_numpy(), d.ts.dt.month.to_numpy()
    key = hour * 100 + month
    f1, f2 = FOLDS[0][1], FOLDS[1][1]
    ts = d.ts
    win_masks = {"2022-05 이전": (ts < f1).to_numpy(), "2022-06~2023-05": ((ts >= f1) & (ts < f2)).to_numpy(), "2023-06~2024-05": (ts >= f2).to_numpy()}
    R = {"main": {}, "fill": {}, "cell": {}, "windows": {n: {} for n in win_masks}}
    cells = []
    for c in VARS:
        L = lag_matrix(blocks[c], "raw", pos_of[c])
        R["main"][c] = lag_rhos(L, y)
        rc, nc = cell_rhos(L, y, key)
        R["cell"][c] = (rc, R["main"][c][1])
        cells.append(nc)
        for n, m in win_masks.items():
            R["windows"][n][c] = lag_rhos(L[m], y[m])
        R["fill"][c] = lag_rhos(lag_matrix(blocks[c], "fill", pos_of[c]), y)
        print(f"  {c} 계산 끝 ({time.time() - t0:.0f}초)", flush=True)
    info = {"stamp": stamp, "n_rows": len(d), "notes": notes, "cells_min": min(cells), "cells_max": max(cells), "total_time": ""}
    info["total_time"] = f"{(time.time() - t0) / 60:.1f}분"
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(build_report(R, info))
    print(f"저장: {OUT}", flush=True)


if __name__ == "__main__":
    main()
