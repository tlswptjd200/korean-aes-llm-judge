"""잡캐스팅 '말로 찾기' 파이프라인: 문장 → 조건 해석 → 직업 점수 → 추천과 근거.

python jobcast.py "사람 덜 만나고 야근 적은 일"
python jobcast.py --parser rule "초봉 3천 이상인 IT 쪽"
문장을 주지 않으면 대화형으로 계속 입력받는다.
"""
import argparse

from common import SLOTS
from recommend import recommend


def load_parser(kind: str):
    if kind == "finetuned":
        from train import MODEL_DIR, Parser
        if (MODEL_DIR / "head.pt").exists():
            return Parser().parse
        print("(파인튜닝 모델이 없어 규칙 해석기를 씁니다: python train.py 먼저 실행)")
    from rule_parser import parse
    return parse


def show(text: str, parse, k: int):
    cond = parse(text)
    picked = [f"{SLOTS[s]['ko']} {'↑' if v > 0 else '↓'}" for s, v in cond["slots"].items() if v]
    if cond["wage_min"]:
        picked.append(f"초임 연봉 ≥ {cond['wage_min']:,}만 원")
    print(f"\n▶ {text}\n  해석: {', '.join(picked) or '(조건 없음)'}")
    recs = recommend(cond, k)
    if not recs:
        print("  조건을 찾지 못했어요. 원하는 일이나 피하고 싶은 일을 조금 더 말해 주세요.")
    for i, r in enumerate(recs, 1):
        wage = f"{r['wage']:,.0f}만 원" if r["wage"] == r["wage"] else "정보 없음"
        print(f"  {i}. {r['job']} ({r['field']}) · 연봉 중앙값 {wage} · 주 {r['hours']:.0f}시간 · 만족도 {r['satisfaction']}/5"
              f"\n     근거: {', '.join(r['reasons']) or '조건 종합'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*")
    ap.add_argument("--parser", choices=["finetuned", "rule"], default="finetuned")
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()
    parse = load_parser(args.parser)
    if args.text:
        show(" ".join(args.text), parse, args.k)
        return
    while True:
        try:
            t = input("\n어떤 일을 찾고 있나요? (끝내려면 Enter) > ").strip()
        except EOFError:
            break
        if not t:
            break
        show(t, parse, args.k)


if __name__ == "__main__":
    main()
