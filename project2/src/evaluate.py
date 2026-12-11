"""세 해석기(규칙 / LLM 제로샷 / 파인튜닝) 비교.

평가셋
- synth_test: 교사 LLM 이 만든 문장 중 test 분할(학습에 안 쓴 조건 조합)
- handwritten: 생성기와 따로 손으로 쓴 60문장 (eval/handwritten.jsonl)

지표
- slot_f1: (슬롯, 방향) 쌍 단위 micro F1, '언급 없음'은 음성
- exact: 14개 슬롯이 모두 맞은 문장 비율
- wage_acc: 정답이나 예측에 연봉 하한이 있는 문장에서 하한 값이 정확히 맞은 비율
- top10_jacc: 예측 조건과 정답 조건으로 각각 추천한 상위 10개 직업의 자카드 유사도 (추천 결과 수준의 영향)
- ms: 문장 하나 해석 시간(ms). LLM 은 25문장 묶음 호출 시간을 문장 수로 나눈 값
"""
import json
import time

import numpy as np
import pandas as pd

from common import EVAL, OUT, SLOT_NAMES, SLOTS, WORK, empty_cond, read_jsonl

LLM_MODELS = ["gemini-3.5-flash-lite"]


def full(r):
    c = empty_cond()
    c["slots"].update(r["slots"])
    c["wage_min"] = r.get("wage_min")
    return {"text": r["text"], **c}


def load_eval_sets():
    sets = {"handwritten": [full(r) for r in read_jsonl(EVAL / "handwritten.jsonl")]}
    synth = WORK / "synth.jsonl"
    if synth.exists():
        sets["synth_test"] = [full(r) for r in read_jsonl(synth) if r["split"] == "test"]
    return sets


def metrics(gold, pred):
    from recommend import topk_set
    tp = fp = fn = em = 0
    wage_hit = wage_n = 0
    jacc = []
    per_slot = {s: [0, 0, 0] for s in SLOT_NAMES}
    for g, p in zip(gold, pred):
        ok = True
        for s in SLOT_NAMES:
            gv, pv = g["slots"][s], p["slots"][s]
            if gv != pv:
                ok = False
            if gv and gv == pv:
                tp += 1; per_slot[s][0] += 1
            if pv and gv != pv:
                fp += 1; per_slot[s][1] += 1
            if gv and gv != pv:
                fn += 1; per_slot[s][2] += 1
        em += ok
        if g["wage_min"] or p["wage_min"]:
            wage_n += 1
            wage_hit += g["wage_min"] == p["wage_min"]
        a, b = topk_set(g), topk_set(p)
        jacc.append(1.0 if not a and not b else len(a & b) / max(1, len(a | b)))
    f = lambda t, p_, n: 2 * t / max(1, 2 * t + p_ + n)
    return ({"slot_f1": f(tp, fp, fn), "exact": em / len(gold), "wage_acc": wage_hit / max(1, wage_n),
             "top10_jacc": float(np.mean(jacc))},
            {s: f(*v) for s, v in per_slot.items()})


def run_rule(texts):
    from rule_parser import parse
    t0 = time.perf_counter()
    preds = [parse(t) for t in texts]
    return preds, (time.perf_counter() - t0) / len(texts) * 1000


def run_finetuned(texts):
    from train import Parser
    p = Parser()
    preds = p.parse_many(texts)
    t0 = time.perf_counter()
    for t in texts[:50]:
        p.parse(t)                       # 한 문장씩 (실서비스 조건) 지연시간
    return preds, (time.perf_counter() - t0) / min(50, len(texts)) * 1000


def run_llm(model, texts):
    path = WORK / f"pred_{model}.jsonl"
    if not path.exists():
        return None, None
    cache = {r["text"]: r for r in read_jsonl(path)}
    if any(t not in cache for t in texts):
        print(f"  {model}: 예측 누락 {sum(t not in cache for t in texts)}개 → 제외")
        return None, None
    preds = [{"slots": cache[t]["slots"], "wage_min": cache[t]["wage_min"]} for t in texts]
    return preds, float(np.mean([cache[t]["sec"] for t in texts])) * 1000


def main():
    rows, slot_rows, errors = [], [], []
    for set_name, data in load_eval_sets().items():
        texts = [r["text"] for r in data]
        runners = {"rule": lambda: run_rule(texts), "finetuned": lambda: run_finetuned(texts)}
        for m in LLM_MODELS:
            runners[f"llm:{m}"] = (lambda m=m: run_llm(m, texts))
        for name, fn in runners.items():
            preds, ms = fn()
            if preds is None:
                continue
            m, per = metrics(data, preds)
            rows.append({"set": set_name, "n": len(data), "method": name, **m, "ms": ms})
            slot_rows += [{"set": set_name, "method": name, "slot": s, "ko": SLOTS[s]["ko"], "f1": v} for s, v in per.items()]
            if set_name == "handwritten":
                for g, p in zip(data, preds):
                    if g["slots"] != p["slots"] or g["wage_min"] != p["wage_min"]:
                        diff = {s: (g["slots"][s], p["slots"][s]) for s in SLOT_NAMES if g["slots"][s] != p["slots"][s]}
                        errors.append({"method": name, "text": g["text"], "diff(gold,pred)": diff,
                                       "wage(gold,pred)": (g["wage_min"], p["wage_min"])})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(slot_rows).to_csv(OUT / "results_per_slot.csv", index=False, encoding="utf-8-sig")
    with open(OUT / "errors_handwritten.jsonl", "w", encoding="utf-8") as f:
        for e in errors:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
