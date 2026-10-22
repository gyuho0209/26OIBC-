# tools/official_validator.py — 운영측 제출 형식 검증 코드

- 출처: 2026-10-22 운영팀 공지 (노션 https://app.notion.com/p/Validator-3fe10e0a193380ab925fc25abbf6a1ca)
- 원본 파일명 `validate_submission.py`. 저장소에서는 `tools/official_validator.py`로 이름만 바꿨다. **내용 수정 없음.**
- SHA256 `824f12173bca92b583ffcad18ddf2b65497d389a6865d16eeade7168657cfb67` (2026-10-22 받은 파일 기준)
- 이 파일은 고치지 않는다. 운영측이 새 버전을 내면 같은 방식으로 통째로 바꾸고 이 문서에 날짜·해시를 적는다.

## 사용법

```powershell
& .venv\Scripts\python.exe tools\official_validator.py `
    --composition outputs\submissions\<이름>\composition.csv `
    --forecast outputs\submissions\<이름>\forecast.csv `
    --data data\raw
"종료 코드 $LASTEXITCODE"   # 0 = 통과, 1 = 무효(형식 위반), 2 = 파일을 읽을 수 없음
```

- `--data`는 항상 `data\raw`로 지정한다. 기본값(`../OIBC2026_dataset`)은 이 저장소에 없다.
- 검사 내용: 공식 무효 조건 1~6. 집합 설비용량을 넘는 예측은 `[참고]`로 출력만 하고 무효 사유가 아니다. 점수는 계산하지 않는다.
- `smp.csv`는 파일 전체를 읽지만 `ts` 열로 채점 시간축(8,760시각)만 만든다. SMP 값은 쓰지 않는다.
- pandas 2.0 이상 필요 (`format="ISO8601"`). 2026-10-22 `.venv`의 pandas 3.0.6에서 실행 확인.
