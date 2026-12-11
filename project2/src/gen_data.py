"""LLM(교사)으로 '말로 찾기' 학습 문장을 만든다.

라벨을 먼저 뽑고(조건 조합) → 교사 LLM 에게 그 조건'만' 담은 자연스러운 문장을 쓰게 한다.
그래서 정답 라벨은 생성 단계에서 정해져 있고, LLM 이 라벨을 붙이지 않는다.

출력 work/synth.jsonl: {"cid", "text", "slots", "wage_min", "split"}
분할은 조건(cid) 단위로 train 80 / dev 10 / test 10 → 같은 조건의 다른 표현이 학습·평가에 섞이지 않는다.
중단 후 다시 실행하면 이어서 만든다.
"""
import argparse
import json
import random

from google.genai import types

from common import SEED, SLOTS, SLOT_NAMES, WORK, empty_cond, gemini_client, read_jsonl

# 무료 등급은 모델별 일일 호출 한도가 있어, 한도(429)에 걸리면 다음 교사 모델로 넘어간다.
# 기준선으로 쓰는 gemini-3.5-flash-lite 는 교사에서 뺀다.
TEACHERS = ["gemini-3.5-flash", "gemini-3-flash-preview", "gemini-2.5-flash", "gemini-3.1-flash-lite",
            "gemini-flash-lite-latest", "gemini-2.5-flash-lite"]
OUT = WORK / "synth.jsonl"
PER_COND = 3          # 조건 하나당 문장 수
PER_CALL = 16         # 호출 하나에 넣는 조건 수

ONLY = {"growth": [1], "emotional": [-1]}   # 한쪽 방향만 자연스러운 슬롯
PERSONAS = ["고등학생", "대학교 1학년", "졸업반 대학생", "취업 준비생", "사회초년생", "이직을 고민하는 30대 직장인",
            "경력단절 후 재취업하려는 40대", "진로 상담 중인 학부모"]
STYLES = ["짧은 반말", "공손한 존댓말", "채팅하듯 줄임말과 ㅋㅋ 섞어서", "고민을 털어놓듯 길게", "검색창에 치듯 키워드 위주로"]
WAGE_MIN = [2400, 2800, 3000, 3500, 4000, 5000, 6000]


def sample_condition(rng: random.Random) -> dict:
    cond = empty_cond()
    if rng.random() < 0.04:            # 조건 없는 문장('아무거나 추천해줘')
        return cond
    k = rng.choice([1, 2, 2, 3, 3, 3, 4])
    for s in rng.sample(SLOT_NAMES, k):
        cond["slots"][s] = rng.choice(ONLY.get(s, [1, 1, -1]) if s not in ("people", "hours", "hands_on") else [1, -1, -1])
    if cond["slots"]["wage"] == 1 and rng.random() < 0.5:
        cond["wage_min"] = rng.choice(WAGE_MIN)
    return cond


def describe(cond: dict) -> str:
    parts = []
    for s, v in cond["slots"].items():
        if v:
            parts.append(f"- {SLOTS[s]['ko']}: {'원함/높게' if v > 0 else '피함/낮게'} (예: {SLOTS[s]['plus' if v > 0 else 'minus']})")
    if cond["wage_min"]:
        parts.append(f"- 연봉 하한: 연 {cond['wage_min']}만 원 이상 (숫자를 반드시 넣되, '연봉 X천', '초봉 X만 원', '월 X만' 등 표현은 자유롭게)")
    return "\n".join(parts) if parts else "- (조건 없음: 뭘 해야 할지 모르겠다, 아무거나 추천해 달라는 식의 막연한 문장)"


SYSTEM = """당신은 한국어 진로 상담 서비스의 학습 데이터를 만드는 작가입니다.
각 항목의 '조건'만 담은, 실제 사용자가 검색창이나 채팅에 칠 법한 한국어 문장을 씁니다.
규칙:
1. 주어진 조건은 모두 드러나야 하고, 주어지지 않은 조건(다른 선호)은 절대 넣지 않습니다.
2. 예시 문구를 그대로 베끼지 말고, 간접적·구어적 표현을 섞습니다 (예: '사람 상대하면 기 빨려요', '저녁 있는 삶').
3. 같은 항목의 문장 3개는 표현·길이·어순이 서로 달라야 합니다.
4. 직업 이름은 쓰지 않습니다."""

SCHEMA = types.Schema(type="ARRAY", items=types.Schema(
    type="OBJECT", required=["id", "sentences"], properties={
        "id": types.Schema(type="INTEGER"),
        "sentences": types.Schema(type="ARRAY", items=types.Schema(type="STRING")),
    }))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200, help="조건 조합 수")
    args = ap.parse_args()
    rng = random.Random(SEED)
    conds = [sample_condition(rng) for _ in range(args.n)]
    splits = ["train"] * 8 + ["dev", "test"]
    meta = [(i, c, rng.choice(PERSONAS), rng.choice(STYLES), splits[i % 10]) for i, c in enumerate(conds)]

    done = {r["cid"] for r in read_jsonl(OUT)} if OUT.exists() else set()
    todo = [m for m in meta if m[0] not in done]
    print(f"조건 {len(meta)}개 중 {len(done)}개 완료, {len(todo)}개 남음")
    client = gemini_client()
    cfg = types.GenerateContentConfig(system_instruction=SYSTEM, temperature=1.0,
                                      response_mime_type="application/json", response_schema=SCHEMA)
    teachers = list(TEACHERS)
    with open(OUT, "a", encoding="utf-8") as f:
        for b in range(0, len(todo), PER_CALL):
            batch = todo[b:b + PER_CALL]
            prompt = "\n\n".join(
                f"[항목 id={cid}] 화자: {persona}, 말투: {style}\n조건:\n{describe(c)}"
                for cid, c, persona, style, _ in batch) + f"\n\n각 항목마다 문장 {PER_COND}개를 JSON 으로 주세요."
            items, tries = None, 0
            while items is None and teachers and tries < 2 * len(TEACHERS):
                tries += 1
                try:
                    items = json.loads(client.models.generate_content(model=teachers[0], contents=prompt, config=cfg).text)
                except Exception as e:
                    msg = str(e)
                    print(teachers[0], "실패:", msg[:100], flush=True)
                    if "429" in msg or "404" in msg:
                        teachers.pop(0)      # 이 모델은 오늘 한도 소진 → 다음 모델
                    else:
                        teachers.append(teachers.pop(0))   # 일시 과부하(503 등) → 다른 모델로 같은 묶음 재시도
            if not teachers:
                print("모든 교사 모델 한도 소진. 내일 다시 실행하면 이어서 만든다.")
                break
            if items is None:
                continue
            teacher = teachers[0]
            by_id = {it["id"]: it["sentences"] for it in items}
            for cid, c, persona, style, split in batch:
                for t in by_id.get(cid, [])[:PER_COND]:
                    f.write(json.dumps({"cid": cid, "text": t.strip(), "slots": c["slots"], "wage_min": c["wage_min"],
                                        "persona": persona, "style": style, "split": split,
                                        "teacher": teacher}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{min(b + PER_CALL, len(todo))}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
