"""진단 (학습 없음, 읽기 전용): 운영 모델 G2+DG의 fold2·3 W를 영역별로 나눠 비중을 본다. 2026-11-05 사용자 요청. 판정 규칙·experiment_log 기록 없음.

    python src/diag_w_breakdown.py

입력: 저장된 G2 시드별 예측 cv3_seedpred_E4csF1G2_<S1|S2>_<fold2|fold3>.parquet (새 학습·다운로드 없음), train SMP, 예보 A·B (D-1 17시 발행, 결측 시 10시 발행).
계산: 발전소별 시드 3개 중앙값 × (1 + s(t − t̄)) [DG, cv3_fx.dg_params] → mirror 묶음. W = 0.1 × SMP × k × |묶음 예측 − 묶음 실적|.
      묶음 합이 로그 cv3g2:G2:<세트>:<fold> W와 1원 이내여야 한다 (아니면 중단).
분해: W는 묶음 오차의 절댓값이라 발전소별로 직접 나눌 수 없다. 묶음 오차 E = Σ e_i (e_i = 발전소 예측 − 실적)일 때
      발전소 i의 몫 c_i = 0.1 × SMP × k × sign(E) × e_i 로 나눈다. Σ c_i = W (정확히 더해짐). 반대로 틀린 발전소 몫은 음수가 된다.
      시간대·계절·날씨 영역은 행 단위로 합쳐 정확히 W와 같다.
영역 (결과를 보기 전에 정의를 고정):
  시간대 : 밤(20~6) / 아침(7~10) / 한낮(11~15, k=3) / 오후(16~19). 한낮 안의 시각별도 낸다.
  계절   : 대상일(ts − 1h) 기준 3~5 봄 / 6~8 여름 / 9~11 가을 / 12~2 겨울.
  날씨   : 대상일 11~15시 A·B 운량 예보(0~100 %)의 전국 설비용량 가중 평균 (A는 wa_station, B는 wb_station별 설비용량 합 가중).
           운량 지표 = (A + B) ÷ 2를 fold 안 대상일 순위로 3등분: 맑음 / 중간 / 흐림. (A만, B만 3등분한 표도 낸다.)
           A·B 일치도 = |A − B|를 fold 안 순위로 3등분: 일치 / 중간 / 불일치. 예보만 사용, 실측 기상 미사용.
  발전소 이력 : fold 시작 시각 − 그 발전소의 첫 실적 시각. 신규(첫 실적이 fold 도중) / 신규(이력 365일 미만) / 기존(365일 이상). diag_aging의 이력 정의.
  발전소 장애 의심 (행 단위, 아래 순서로 먼저 해당하는 쪽):
           표시 = generation.parquet exclude_run (맑은 날 종일 0 + 연속 종일 0 구간),
           고장일 = 그 대상일 낮 발전량 < 0.02 kWh/kW 이고 같은 날 다른 발전소 중앙값 ≥ 1.0 ([STATUS]와 같은 기준),
           저조일 = 그 대상일 실적 ÷ 예측 < 0.5 이고 같은 날 다른 발전소 비율 중앙값 ≥ 0.9 이고 예측 일합 ≥ 1.0 kWh/kW,
           그 외 정상.
값: 두 시드 세트(S1·S2) 평균. 비중 = fold별 (영역 W ÷ fold 전체 W), "평균 비중" = fold2·3 단순 평균 (diag_w_factors와 같은 방식).
    "W ÷ 가중 실적" = 영역 W ÷ Σ(0.1 × SMP × k × 실적) : 영역이 큰 만큼 W가 큰 것인지 보는 상대 오차 지표.
    "과대 몫" = 영역 W 중 묶음 오차가 +(과대예측)인 행의 몫.
출력: outputs/diag_w_breakdown.csv (집계만). 발전소·날짜 목록은 출력하지 않는다.
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import features as FT
from scoring import k_of, PENALTY_RATE
from validate import OUTD
from cv3 import FOLDS
from cv3_seedsets import SETS, ensemble, load_saved, pred_path
from cv3_dg import years
from cv3_fx import dg_params, bundle_w, BANDS, JUDGE, RUN_SETS

TAG = "E4csF1G2"
LOGKEY = "cv3g2:G2"
M = 1e6
OUT = f"{OUTD}/diag_w_breakdown.csv"
SEASONS = {3: "봄(3~5)", 4: "봄(3~5)", 5: "봄(3~5)", 6: "여름(6~8)", 7: "여름(6~8)", 8: "여름(6~8)",
           9: "가을(9~11)", 10: "가을(9~11)", 11: "가을(9~11)", 12: "겨울(12~2)", 1: "겨울(12~2)", 2: "겨울(12~2)"}
HIST_LABELS = ["신규(첫 실적이 fold 도중)", "신규(이력 365일 미만)", "기존(이력 365일 이상)"]
OUT_LOW, OUT_MED, DAY_FC_MIN, RATIO_LOW, RATIO_OTH = 0.02, 1.0, 1.0, 0.5, 0.9
FSTART = {f[0]: f[1] for f in FOLDS}


def station_cloud(path: str, st: str, col: str, w: pd.Series) -> pd.Series:
    """대상일별 11~15시 운량 예보의 전국 가중 평균. round 17 우선, 결측이면 round 10 (둘 다 D-1 17시 이전 발행)."""
    fc = pd.read_parquet(path, columns=[st, "round", "ts", col])
    fc = fc[fc.ts.dt.hour.isin(range(11, 16)) & fc[st].isin(w.index) & fc["round"].isin(P.ROUNDS)]
    fc = fc.pivot_table(index=[st, "ts"], columns="round", values=col)
    f = fc[17].fillna(fc[10]).dropna().rename("fc").reset_index()
    f["d"] = P.target_date(f.ts)
    sd = f.groupby([st, "d"]).fc.mean().reset_index()
    sd["w"] = sd[st].map(w)
    g = sd.assign(x=sd.fc * sd.w).groupby("d")[["x", "w"]].sum()
    return g.x / g.w


def terciles(x: pd.Series, labels) -> pd.Series:
    r = x.rank(method="first")
    return pd.Series(pd.qcut(r, 3, labels=labels).astype(str), index=x.index)


def day_yield_flags(fr: pd.DataFrame, cap: pd.Series, sites_ll: pd.DataFrame) -> pd.Series:
    """행 단위 장애 의심 구분 (표시 > 고장일 > 저조일 > 정상). fr: site_id, ts, d, energy, fc, flag(exclude_run)."""
    elev, _, _ = FT.solar(pd.DatetimeIndex(fr.ts), fr.site_id.map(sites_ll.lat).to_numpy(), fr.site_id.map(sites_ll.lon).to_numpy())
    day = fr.assign(day_act=np.where(elev > 0, fr.energy, 0.0), day_fc=fr.fc)
    sd = day.groupby(["site_id", "d"])[["day_act", "day_fc"]].sum()
    c = sd.index.get_level_values(0).map(cap).to_numpy()
    sd["y"], sd["yf"] = sd.day_act / c, sd.day_fc / c
    sd["ratio"] = np.where(sd.day_fc > 0, sd.day_act / sd.day_fc.where(sd.day_fc > 0), np.nan)
    def others(col: str) -> pd.Series:
        """같은 날 다른 발전소(자기 제외)의 중앙값. 다른 발전소가 없으면 NaN."""
        res = np.full(len(sd), np.nan)
        vals = sd[col].to_numpy(dtype="float64")
        for idx in pd.Series(np.arange(len(sd))).groupby(sd.index.get_level_values("d").to_numpy()).indices.values():
            v = vals[idx]
            ok = ~np.isnan(v)
            srt = np.sort(v[ok])
            for j, x in zip(idx, v):
                rest = np.delete(srt, np.searchsorted(srt, x)) if not np.isnan(x) else srt
                res[j] = np.median(rest) if len(rest) else np.nan
        return pd.Series(res, index=sd.index)
    sd["oy"], sd["or"] = others("y"), others("ratio")
    fail = (sd.y < OUT_LOW) & (sd.oy >= OUT_MED)
    low = (sd.ratio < RATIO_LOW) & (sd["or"] >= RATIO_OTH) & (sd.yf >= DAY_FC_MIN) & ~fail
    kind = pd.Series("정상", index=sd.index).mask(low, "저조일").mask(fail, "고장일")
    k = kind.reindex(pd.MultiIndex.from_arrays([fr.site_id.to_numpy(), fr.d.to_numpy()])).to_numpy(dtype=object)
    out = pd.Series(k, index=fr.index).fillna("정상")
    return out.mask(fr.flag.to_numpy(), "표시(exclude_run)")


def main() -> None:
    t0 = time.time()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    miss = [pred_path(TAG, s, f) for s in RUN_SETS for f in JUDGE if not os.path.exists(pred_path(TAG, s, f))]
    if miss:
        sys.exit(f"[중단] 저장 예측 없음 (학습하지 않음): {miss}")
    sites = pd.read_csv(f"{P.RAW}/sites.csv")
    cap = sites.set_index("site_id").capacity_kw
    sll = sites.set_index("site_id")[["lat", "lon"]]
    mirror = pd.read_csv(f"{P.PROC}/composition_mirror.csv").set_index("site_id").group
    smp = P.load_smp_train()
    smp_df = smp.rename("smp").reset_index()
    log = pd.read_csv(f"{OUTD}/experiment_log.csv").set_index("experiment").val_W
    par = dg_params(sites, cap)
    gen = pd.read_parquet(f"{P.PROC}/generation.parquet", columns=["site_id", "ts", "exclude_run"])
    gen["ts"] = gen.ts.dt.as_unit("us")
    first = gen.groupby("site_id").ts.min()

    wa = sites.groupby("wa_station").capacity_kw.sum()
    wb = sites.groupby("wb_station").capacity_kw.sum()
    cA = station_cloud(f"{P.RAW}/train/forecast_wa.parquet", "wa_station", "wa_cloud", wa)
    cB = station_cloud(f"{P.RAW}/train/forecast_wb.parquet", "wb_station", "wb_cloud", wb)
    cl = pd.concat([cA.rename("A"), cB.rename("B")], axis=1)
    cl["AB"] = (cl.A + cl.B) / 2
    cl["gap"] = (cl.A - cl.B).abs()
    print(f"예보 운량 날짜 {len(cl)}일, A·B 둘 다 있는 날 {cl.dropna().shape[0]}일, 상관 {cl.A.corr(cl.B):.3f}", flush=True)

    rows, cell_rows = [], []
    for f in JUDGE:
        s_, tb, nsl = par[f]
        for s in RUN_SETS:
            raw = ensemble(load_saved(TAG, s, f), SETS[s])
            m = 1.0 + s_ * (years(raw.ts) - tb)
            fc = np.clip(raw.kwh.to_numpy(dtype="float64") * m, 0, None)
            fr = raw.assign(fc=fc, group=raw.site_id.map(mirror).to_numpy(), d=P.target_date(raw.ts).to_numpy())
            fr["w"] = PENALTY_RATE * fr.ts.map(smp).to_numpy() * k_of(fr.ts)
            fr["e"] = fr.fc - fr.energy
            E = fr.groupby(["group", "ts"]).e.transform("sum")
            fr["E"] = E
            fr["c"] = fr.w * np.sign(E) * fr.e               # 발전소 몫, 합 = W
            fr["wact"] = fr.w * fr.energy
            wtot = float(fr.c.sum())
            lg = float(log[f"{LOGKEY}:{s}:{f}"])
            if abs(wtot - lg) > 1.0:
                sys.exit(f"[중단] {s} {f}: 분해 합 W {wtot:,.1f} ≠ 로그 {lg:,.1f}")
            bw = bundle_w(s, f, TAG, par, mirror, cap, smp, smp_df)[2]["W"]
            if abs(bw - lg) > 1.0:
                sys.exit(f"[중단] {s} {f}: bundle_w W {bw:,.1f} ≠ 로그 {lg:,.1f}")
            h = fr.ts.dt.hour
            fr["band"] = np.select([h.isin(b) for _, b in BANDS], [n for n, _ in BANDS], "?")
            fr["hour"] = h.astype(str).str.zfill(2) + "시"
            fr["season"] = pd.Series(pd.DatetimeIndex(fr.ts).month, index=fr.index).map(SEASONS)
            days = pd.Index(sorted(set(fr.d)))
            cd = cl.reindex(days)
            ok = cd.dropna()
            wx = {"운량(A+B)": terciles(ok.AB, ["맑음", "중간", "흐림"]), "운량 A만": terciles(ok.A, ["맑음", "중간", "흐림"]),
                  "운량 B만": terciles(ok.B, ["맑음", "중간", "흐림"]), "A·B 일치도": terciles(ok.gap, ["일치", "중간", "불일치"])}
            for name, lab in wx.items():
                fr[name] = fr.d.map(lab.to_dict()).fillna("예보 없음")
            hist = (FSTART[f] - fr.site_id.map(first)).dt.total_seconds() / 86400
            fr["이력"] = np.select([hist < 0, hist < 365], HIST_LABELS[:2], HIST_LABELS[2])
            flag = fr[["site_id", "ts"]].merge(gen, on=["site_id", "ts"], how="left").exclude_run.fillna(False).to_numpy(dtype=bool)
            fr["장애"] = day_yield_flags(fr.assign(flag=flag), cap, sll)
            fr["한낮×날씨×계절"] = np.where(fr.band == "한낮(11~15)", fr["season"] + " · " + fr["운량(A+B)"], "")
            for axis in ["band", "hour", "season", "운량(A+B)", "운량 A만", "운량 B만", "A·B 일치도", "이력", "장애"]:
                g = fr.groupby(axis).agg(W=("c", "sum"), wact=("wact", "sum"), n=("c", "size"), nsite=("site_id", "nunique"),
                                         cap=("site_id", lambda x: float(cap[x.unique()].sum())))
                over = fr[fr.E > 0].groupby(axis).c.sum().reindex(g.index).fillna(0.0)
                for lab, r in g.iterrows():
                    rows.append({"축": axis, "영역": lab, "세트": s, "fold": f, "W": r.W, "wact": r.wact, "over": over[lab],
                                 "W합": wtot, "행": r.n, "발전소": r.nsite, "설비MW": r.cap / 1000})
            g = fr[fr["한낮×날씨×계절"] != ""].groupby("한낮×날씨×계절").c.sum()
            for lab, v in g.items():
                cell_rows.append({"fold": f, "세트": s, "영역": lab, "W": v, "W합": wtot})
            print(f"  {s} {f}: W {wtot / M:,.3f}백만 원 (로그와 1원 이내), 발전소 {fr.site_id.nunique()}곳, "
                  f"신규(도중) {fr[fr['이력'] == HIST_LABELS[0]].site_id.nunique()}곳, {time.time() - t0:.0f}초", flush=True)

    R = pd.DataFrame(rows)
    # 세트 평균 → fold별 → 평균 비중
    a = R.groupby(["축", "영역", "fold"]).agg(W=("W", "mean"), wact=("wact", "mean"), over=("over", "mean"), tot=("W합", "mean"),
                                             n=("행", "mean"), nsite=("발전소", "mean"), mw=("설비MW", "mean")).reset_index()
    a["share"] = a.W / a.tot * 100
    out = []
    for (ax, lab), d in a.groupby(["축", "영역"], sort=False):
        d = d.set_index("fold")
        out.append({"축": ax, "영역": lab,
                    "fold2 W(백만)": d.W["fold2"] / M, "fold3 W(백만)": d.W["fold3"] / M,
                    "fold2 비중%": d.share["fold2"], "fold3 비중%": d.share["fold3"], "평균 비중%": d.share.mean(),
                    "W÷가중실적%": float(d.W.sum() / d.wact.sum() * 100), "과대 몫%": float(d.over.sum() / d.W.sum() * 100) if d.W.sum() else np.nan,
                    "행 비중%": float(np.mean([d.n[f] / a[(a.축 == ax) & (a.fold == f)].n.sum() * 100 for f in JUDGE])),
                    "발전소(fold2/3)": f"{d.nsite['fold2']:.0f}/{d.nsite['fold3']:.0f}", "설비MW(fold2/3)": f"{d.mw['fold2']:.0f}/{d.mw['fold3']:.0f}"})
    O = pd.DataFrame(out)
    O.to_csv(OUT, index=False, encoding="utf-8-sig")
    tot = a.groupby("fold").tot.first()
    print(f"\n전체 W (두 세트 평균): " + ", ".join(f"{f} {tot[f] / M:,.3f}" for f in JUDGE) + " 백만 원")
    for ax in O.축.unique():
        t = O[O.축 == ax].drop(columns="축")
        print(f"\n=== {ax} ===\n" + t.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    C = pd.DataFrame(cell_rows)
    c = C.groupby(["영역", "fold"]).agg(W=("W", "mean"), tot=("W합", "mean"))
    c["share"] = c.W / c.tot * 100
    cc = c.share.unstack("fold")
    cc["평균 비중%"] = cc.mean(axis=1)
    cc = cc.sort_values("평균 비중%", ascending=False)
    print("\n=== 한낮(11~15) 안의 계절 × 운량(A+B) 칸 (비중 %, 상위 8) ===\n" + cc.head(8).to_string(float_format=lambda v: f"{v:,.2f}"))
    cc.reset_index().assign(축="한낮×계절×운량").to_csv(OUT.replace(".csv", "_cells.csv"), index=False, encoding="utf-8-sig")
    print(f"\n저장: {OUT} ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
