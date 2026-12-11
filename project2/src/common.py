"""공통 경로, 조건(슬롯) 정의, Gemini 클라이언트."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # project2/
RAW = ROOT / "raw"        # 공공데이터포털 원자료 (저장소에 올리지 않음)
WORK = ROOT / "work"      # 원자료에서 만든 중간 산출물 (저장소에 올리지 않음)
EVAL = ROOT / "eval"      # 평가 문장 (직접 작성, 저장소에 포함)
OUT = ROOT / "out"        # 실험 결과 표·그림 (저장소에 포함)
for p in (RAW, WORK, OUT):
    p.mkdir(exist_ok=True)

SEED = 0
GEMINI_MODEL = "gemini-3.5-flash-lite"

# ---------------------------------------------------------------------------
# 말로 찾기 조건 체계: 슬롯마다 -1(덜/낮게), 0(언급 없음), +1(더/높게)
# 이름, 사용자가 쓰는 말의 예, 직업 표에서 대응하는 지표 설명
# ---------------------------------------------------------------------------
SLOTS: dict[str, dict] = {
    "people":       {"ko": "사람 상대",     "plus": "사람 만나고 소통하는 일",   "minus": "사람 덜 만나는 일, 혼자 하는 일"},
    "hours":        {"ko": "근무시간",       "plus": "오래 일해도 괜찮음",        "minus": "야근 적고 칼퇴, 근무시간 짧은 일"},
    "stability":    {"ko": "고용 안정",      "plus": "안정적이고 오래 다닐 수 있는 일", "minus": "안정성은 상관없음, 프리랜서도 괜찮음"},
    "growth":       {"ko": "발전 가능성",    "plus": "전망 좋고 성장하는 일",     "minus": "(거의 쓰이지 않음)"},
    "wage":         {"ko": "연봉",           "plus": "돈 많이 버는 일",           "minus": "돈은 적어도 괜찮음"},
    "emotional":    {"ko": "감정노동",       "plus": "(거의 쓰이지 않음)",        "minus": "감정노동 없는 일, 진상 손님 없는 일"},
    "creativity":   {"ko": "창의성",         "plus": "새로운 아이디어 내는 일",   "minus": "정해진 대로 하는 일"},
    "analysis":     {"ko": "분석·수리",      "plus": "숫자, 분석, 논리적인 일",   "minus": "수학 싫음, 계산 없는 일"},
    "leadership":   {"ko": "리더십",         "plus": "사람을 이끄는 일",          "minus": "앞에 나서지 않는 일"},
    "independence": {"ko": "독립성",         "plus": "내 재량대로, 간섭 없이",    "minus": "지시받는 게 편함"},
    "tech":         {"ko": "IT·기술",        "plus": "컴퓨터, 코딩, 기술 쓰는 일", "minus": "컴퓨터 잘 못함, 기계치"},
    "arts":         {"ko": "예술·디자인",    "plus": "그림, 디자인, 예술 하는 일", "minus": "예술 감각 필요 없는 일"},
    "care":         {"ko": "돌봄·도움",      "plus": "아픈 사람 돕기, 가르치기, 상담", "minus": "남 돌보는 일은 싫음"},
    "hands_on":     {"ko": "현장·손기술",    "plus": "몸 쓰고 손으로 만드는 일, 현장 일", "minus": "몸 쓰는 일 싫음, 사무실 일"},
}
SLOT_NAMES = list(SLOTS)
LABEL2ID = {-1: 0, 0: 1, 1: 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def empty_cond() -> dict:
    return {"slots": {s: 0 for s in SLOT_NAMES}, "wage_min": None}


def load_key() -> str:
    """저장소 최상위 .env 의 GEMINI_API_KEY."""
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    env = ROOT.parent / ".env"
    for line in env.read_text(encoding="utf-8").splitlines():
        if line.startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("GEMINI_API_KEY 가 없습니다 (.env)")


def gemini_client():
    from google import genai
    from google.genai import types
    return genai.Client(api_key=load_key(), http_options=types.HttpOptions(
        timeout=60000, retry_options=types.HttpRetryOptions(attempts=3)))


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
