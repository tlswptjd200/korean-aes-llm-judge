"""기준선 2: LLM 제로샷 해석기 (Gemini, 예시 없이 조건 설명만 주고 JSON 으로 받기).

python llm_parser.py --model gemini-3.5-flash-lite
결과는 work/pred_<model>.jsonl 에 문장별로 캐시(중단 후 이어서 실행).
"""
import argparse
import json
import time

from google.genai import types

from common import SLOTS, SLOT_NAMES, WORK, empty_cond, gemini_client, read_jsonl
from evaluate import load_eval_sets

PER_CALL = 25

SYSTEM = "당신은 진로 추천 서비스의 질의 해석기입니다. 사용자의 문장에서 직업 선호 조건을 뽑아 JSON 으로만 답합니다.\n\n" + \
    "조건(슬롯)마다 값은 1(원함/높게), -1(피함/낮게), 0(언급 없음) 중 하나입니다. 문장에 드러난 것만 표시하고 추측하지 않습니다.\n" + \
    "\n".join(f"- {s} ({v['ko']}): 1 예) {v['plus']} / -1 예) {v['minus']}" for s, v in SLOTS.items()) + \
    "\n\nwage_min 은 문장에 연봉·월급 숫자 하한이 있을 때만 '연 만원' 단위 정수로 (월급은 ×12), 없으면 null." + \
    "\n숫자 하한이 있으면 wage 는 1 입니다."

ITEM = types.Schema(type="OBJECT", required=["id", "wage_min"] + SLOT_NAMES, properties={
    "id": types.Schema(type="INTEGER"),
    "wage_min": types.Schema(type="INTEGER", nullable=True),
    **{s: types.Schema(type="INTEGER", enum=None) for s in SLOT_NAMES},
})
SCHEMA = types.Schema(type="ARRAY", items=ITEM)


def to_cond(d: dict) -> dict:
    c = empty_cond()
    for s in SLOT_NAMES:
        v = int(d.get(s) or 0)
        c["slots"][s] = max(-1, min(1, v))
    w = d.get("wage_min")
    c["wage_min"] = int(w) if w else None
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    args = ap.parse_args()
    out = WORK / f"pred_{args.model}.jsonl"
    done = {r["text"] for r in read_jsonl(out)} if out.exists() else set()
    texts = sorted({r["text"] for rows in load_eval_sets().values() for r in rows} - done)
    print(f"{args.model}: {len(done)}개 완료, {len(texts)}개 남음")
    client = gemini_client()
    cfg = types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.0,
                                      response_mime_type="application/json", response_schema=SCHEMA)
    with open(out, "a", encoding="utf-8") as f:
        for b in range(0, len(texts), PER_CALL):
            batch = texts[b:b + PER_CALL]
            prompt = "\n".join(f"[{i}] {t}" for i, t in enumerate(batch))
            t0 = time.perf_counter()
            try:
                items = json.loads(client.models.generate_content(model=args.model, contents=prompt, config=cfg).text)
            except Exception as e:
                print("실패:", str(e)[:120])
                continue
            sec = (time.perf_counter() - t0) / len(batch)
            by_id = {it["id"]: it for it in items}
            for i, t in enumerate(batch):
                if i in by_id:
                    f.write(json.dumps({"text": t, **to_cond(by_id[i]), "sec": sec}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{min(b + PER_CALL, len(texts))}/{len(texts)}", flush=True)


if __name__ == "__main__":
    main()
