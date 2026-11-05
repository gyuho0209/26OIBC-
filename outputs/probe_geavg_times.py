"""geavg 게시 시각 전수 (읽기 전용). HEAD만 보낸다. GRIB 본문·.idx 본문은 받지 않는다. 집계만 출력한다.
인자: 결과 폴더(비어 있는 새 폴더), gespr_times.csv 경로."""
import collections
import concurrent.futures as cf
import csv
import datetime as dt
import email.utils
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
OUT, GESPR = Path(sys.argv[1]), Path(sys.argv[2])
AWS = "https://noaa-gefs-pds.s3.amazonaws.com"
UA = {"User-Agent": "obic-research/1.0"}
ONE = dt.timedelta(days=1)
FS = [24, 30, 36]
FIRST, LAST = dt.date(2021, 3, 23), dt.date(2026, 5, 30)
DAYS = [FIRST + i * ONE for i in range((LAST - FIRST).days + 1)]
EVAL = dt.date(2025, 5, 31)
D = dt.date
G4_LATE = {D(2022, 1, 6), D(2022, 9, 21), D(2022, 10, 19), D(2023, 1, 20), D(2024, 4, 16), D(2024, 4, 17), D(2025, 6, 28), D(2025, 12, 18), D(2025, 12, 19), D(2026, 1, 25)}
GFS_LATE = {D(2021, 6, 14), D(2022, 11, 30), D(2023, 1, 20), D(2023, 5, 1)}
USED = [d for d in DAYS if d not in G4_LATE and d not in GFS_LATE]


def url(d, f):
    return f"{AWS}/gefs.{d:%Y%m%d}/00/atmos/pgrb2sp25/geavg.t00z.pgrb2s.0p25.f{f:03d}"


def head(u):
    req = urllib.request.Request(u, method="HEAD", headers=UA)
    for i in range(6):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                lm = r.headers.get("Last-Modified")
                return (email.utils.parsedate_to_datetime(lm).replace(tzinfo=None) if lm else None), int(r.headers.get("Content-Length") or 0)
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None, 0
            if i == 5:
                raise
        except Exception:
            if i == 5:
                raise
        time.sleep(2 ** i)
    return None, 0


def kst(m):
    x = (m + 540) % 1440
    return f"{int(x // 60):02d}:{int(x % 60):02d}"


def mins(d, t):
    return (t - dt.datetime(d.year, d.month, d.day)).total_seconds() / 60


jobs = [(d, f, k) for d in DAYS for f in FS for k in ("grib", "idx")]
def one(j):
    d, f, k = j
    return (d, f, k, *head(url(d, f) + (".idx" if k == "idx" else "")))
t0 = time.time()
with cf.ThreadPoolExecutor(24) as ex:
    res = list(ex.map(one, jobs))
print(f"HEAD {len(jobs):,}회, {time.time() - t0:.0f}초")
with open(OUT / "geavg_times.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["run", "f", "kind", "last_modified", "length"])
    for d, f, k, t, n in res:
        w.writerow([d.isoformat(), f, k, t.isoformat() if t else "", n])
miss = [(str(d), f, k) for d, f, k, t, _ in res if t is None]
print(f"없는 파일 {len(miss)}개 {miss[:12]}")

by = collections.defaultdict(list)
late = collections.defaultdict(list)
for d, f, k, t, _ in res:
    if t is None:
        continue
    m = mins(d, t)
    by[(f, k)].append(m)
    if m > 480:
        late[d].append((f, k, m))
print("f·종류 | 게시 KST 중앙값·99번째·최대 | 8시간 초과 일수")
for key in sorted(by):
    v = sorted(by[key])
    print(f"f{key[0]:03d} {key[1]:4s} | {kst(statistics.median(v))} {kst(v[int(len(v) * 0.99)])} {kst(v[-1])} | {sum(x > 480 for x in v)}")
print(f"\n00 UTC + 8시간을 넘는 항목이 있는 실행 {len(late)}일")
for d in sorted(late):
    fs = sorted({x[0] for x in late[d]})
    kinds = sorted({x[1] for x in late[d]})
    a, b = min(x[2] for x in late[d]) / 60, max(x[2] for x in late[d]) / 60
    print(f"  {d} [{'평가' if d >= EVAL else '학습'}] f {fs} 종류 {kinds} 지연 {a:.1f}~{b:.1f}시간 ({len(late[d])}개)")
print("G4 목록에만 있는 실행:", sorted(str(d) for d in G4_LATE - set(late)))
print("geavg에서만 늦은 실행:", sorted(str(d) for d in set(late) - G4_LATE))

def src(m):
    return m + 540 - 1440                             # 대상일 D 0시 KST 기준 분. 실행 D-1 00 UTC = D-1 09:00 KST
ok = [(mins(d, t), d, f, k) for d, f, k, t, _ in res if t and d not in late]
ok.sort(key=lambda x: x[0])
print(f"\n자기 늦은 날을 뺀 {len(ok):,}개: 중앙 {kst(statistics.median(x[0] for x in ok))}({src(statistics.median(x[0] for x in ok)):.1f}분), 최대 {kst(ok[-1][0])}({src(ok[-1][0]):.1f}분), 최대 위치 {ok[-1][1]} f{ok[-1][2]:03d} {ok[-1][3]}")
print("상위 5개:", [(str(x[1]), x[2], x[3], round(src(x[0]), 1)) for x in ok[-5:]])
used = set(USED)
u = [x for x in ok if x[1] in used]
print(f"쓰는 {len(USED):,}회의 {len(u):,}개: 최대 {src(max(x[0] for x in u)):.1f}분, -481분을 넘는 항목 {sum(src(x[0]) > -481 for x in u)}개, -420분을 넘는 항목 {sum(src(x[0]) > -420 for x in u)}개")

g = {}
for r in csv.DictReader(open(GESPR, encoding="utf-8")):
    if int(r["f"]) in FS and r["last_modified"]:
        g[(dt.date.fromisoformat(r["run"]), int(r["f"]), r["kind"])] = dt.datetime.fromisoformat(r["last_modified"])
diff = [(t - g[(d, f, k)]).total_seconds() / 60 for d, f, k, t, _ in res if t and (d, f, k) in g]
print(f"\ngeavg − gespr 게시 시각(분), {len(diff):,}쌍: 중앙 {statistics.median(diff):+.2f}, 최소 {min(diff):+.1f}, 최대 {max(diff):+.1f}, |차이| 5분 초과 {sum(abs(x) > 5 for x in diff)}개")
idx = sum(n for d, f, k, t, n in res if k == "idx" and d in used)
print(f"쓰는 실행의 .idx 합계 {idx / 1e6:.2f} MB")
print("끝")
