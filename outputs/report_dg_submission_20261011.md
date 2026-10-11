# [DG] 리더보드 비교용 제출 파일 보고 (2026-10-11)

결론: `outputs/submissions/e4ens5_mirror_dg/`를 만들었습니다(생성만, 미제출). 제출 검사와 check_submission을 통과했고, selftest는 56/56 일치했습니다. composition 해시는 `e4ens5_mirror`와 같습니다. 학습은 하지 않았습니다.

## 커밋 (push 안 함)
- `502460e`: CLAUDE.md [DG-final] 규칙 (최종값 계산 전에 이 변경만 커밋)
- `ac05abe`: `src/make_dg_submission.py`, `outputs/submission_log.csv`(한 줄), `outputs/selftest_log.csv`(이번 실행 기록)
- `c0c3f14`: RUNBOOK 1-1 표 행 + 2장 예산표 첫 후보, STORY.md 4장 한 줄
- 제출 폴더는 원래 git 제외라 커밋되지 않습니다. 이 보고서도 커밋하지 않았습니다.

## s·t̄ (학습 구간 전체로 한 번만 계산)
```
s = -0.510 %/년 (기울기 대상 208곳, 기준 b, 학습 구간 ts ≤ 2025-06-01 00:00:00+09:00)
t̄ = 4.392년 (2024-05-23)
평가 구간 보정률: 평균 -0.777%, 시작 -0.522% (2025-06-01 01:00:00+09:00), 끝 -1.031% (2026-06-01 00:00:00+09:00)
```
- s가 −3 ~ 0%/년 안에 있어 파일을 만들었습니다.
- 학습 구간은 train_final과 같게 `ts ≤ TRAIN_END`로 맞췄습니다. 00:00은 해가 없는 시각이라 `<`와 결과가 같습니다.

## 검사
```
[OK] 제출 검사 통과 → ...\outputs\submissions\e4ens5_mirror_dg 저장
[OK] 파일 검사 ...\outputs\submissions\e4ens5_mirror_dg
묶음 설비용량(kW): {'G1': 21372.5, 'G2': 21282.9} | 발전소 수: {'G1': 128, 'G2': 125}
예측 합계(MWh): {'G1': 30154.7, 'G2': 30452.2}
[OK] 검사 통과
check_submission.py 종료 코드 0
일치 56/56
selftest.py 종료 코드 0
```

## 나란히 비교
```
SHA256 forecast      e4ens5_mirror      E962C6AD12658E4BE6B27DC58481D42EC02A68B982AE3D83573851421788ED1D
SHA256 forecast      e4ens5_mirror_dg   0DE387AB975ECBF49B366F9C2D838F5D28A76E3AB19D27ED96486345AAF977DA
SHA256 composition   e4ens5_mirror      CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE
SHA256 composition   e4ens5_mirror_dg   CE8A2F446EFE936ADD72A3896F4F3EC41831BDFBD667830641DFB552EBBC90EE
폴더            e4ens5_mirror e4ens5_mirror_dg     차이%
설비용량 G1(kW)        21,372.5         21,372.5   0.000
설비용량 G2(kW)        21,282.9         21,282.9   0.000
예측 합계 G1(MWh)      30,391.4         30,154.7  -0.779
예측 합계 G2(MWh)      30,691.1         30,452.2  -0.778
예측 합계(MWh)         61,082.4         60,607.0  -0.778
composition 해시 같음: True
```

## submission_log.csv에 추가한 줄
```
2026-10-11,outputs/submissions/e4ens5_mirror_dg/,"[DG] 성능 감소 반영 후처리: e4ens5_mirror forecast × (1 + s(t − t̄)), s=-0.510%/년 (기울기 대상 208곳, 기준 b), t̄=4.392년(2024-05-23), 학습 구간 ts ≤ 2025-06-01 00:00 | E4 = e4ens5_mirror 예측 재사용 | 구성=e4ens5_mirror composition 그대로 | [DG] 리더보드 후보(판정 v2, fold2·3) | 생성만(미제출)","NA(cv3dg fold3 S: S1=7297264375, S2=7299318998)",통과
```

## 문서
- RUNBOOK 1-1 표에 `e4ens5_mirror_dg` 행을 넣었습니다(생성 방법, s·t̄, 해시 앞 16자, 검사 결과).
- RUNBOOK 2장 예산표의 "3~17 이후 실험" 아래에 `e4ens5_mirror_dg ([DG] 리더보드 후보)`를 첫 후보 행으로 넣었습니다. 예정일은 비워 두었고 상태는 "대기"입니다.
- STORY.md 4장의 BC2 줄 아래에 지시한 문장을 넣었습니다.

## 알아 둘 점
- **지난 보고의 추론이 틀렸습니다.** 지난 보고에서 "평가 구간 보정률이 fold3보다 커질 것" [추론]이라고 했지만, 실제로는 더 작습니다. 최종 s(−0.51%/년, 208곳)가 fold3에서 쓴 s(−1.02%/년, 106곳)의 절반이기 때문입니다. 평가 구간 평균 −0.78%로 fold3 적용 구간 평균 −1.32%보다 작습니다.
- 대상 발전소가 바뀐 것이 원인일 수 있지만, 확인하지 않았습니다. [DG-final]에 따라 이 값을 다시 조정하지 않았습니다.
- 그래서 검증에서 본 개선 크기(fold3 약 −3.2M)가 평가 구간에 그대로 옮겨진다고 보기는 어렵습니다 [추론].
