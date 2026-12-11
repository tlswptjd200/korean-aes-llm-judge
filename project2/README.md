# 잡캐스팅: '말로 찾기' 해석기 (자연어처리 Term Project #2, Step 3)

"사람 덜 만나고 야근 적은 일"처럼 말로 쓴 직업 선호를 14개 조건(슬롯)으로 바꾸고,
한국직업정보(KNOW) 재직자조사 559개 직업 표에서 맞는 직업을 찾아 근거와 함께 보여 준다.

- 데이터 확장: 직업 35개(직업백과 일부) → **559개** (KNOW 2019 재직자조사, 응답자 17,143명)
- 모델 파인튜닝: 한국어 RoBERTa(`jhgan/ko-sroberta-multitask`)를 LLM이 만든 문장으로 학습(지식 증류), CPU
- 비교: 규칙 해석기 / Gemini 제로샷 / 파인튜닝 모델

기술 보고서: [report/technical_report.md](report/technical_report.md)

## 실행

```
pip install -r requirements.txt
cd src
python download.py      # data.go.kr 15114089 원자료 → raw/
python build_jobs.py    # 응답자 → 직업 559개 표 work/jobs.csv
python gen_data.py      # 교사 LLM으로 학습 문장 → work/synth.jsonl (이미 포함, 다시 만들 때만)
python train.py         # 파인튜닝 → work/parser_model/
python llm_parser.py    # Gemini 제로샷 기준선 예측
python evaluate.py      # out/results.csv 등
python jobcast.py "사람 덜 만나고 야근 적은 일"
```

Gemini 키는 저장소 최상위 `.env`의 `GEMINI_API_KEY` (커밋하지 않음).

## 폴더

| 경로 | 내용 | 저장소 |
|---|---|---|
| `src/` | 코드 | O |
| `eval/handwritten.jsonl` | 생성기와 따로 손으로 쓴 평가 문장 60개 | O |
| `work/synth.jsonl` | 교사 LLM이 만든 학습·평가 문장 | O |
| `out/` | 결과 표·그림 | O |
| `raw/`, `work/jobs.csv` | 공공누리 제4유형(변경금지) 원자료와 파생 표 | X (스크립트로 재생성) |
| `work/parser_model/` | 파인튜닝 가중치 | X |

## 출처

한국고용정보원, 「한국직업정보(KNOW) 재직자조사 성격·지식」(2019), 공공데이터포털 15114089, 공공누리 제4유형.
