"""말로 찾기 해석기 파인튜닝: 한국어 RoBERTa 인코더 + 슬롯 14개 × 3방향 분류 헤드 (CPU).

입력: work/synth.jsonl 의 train/dev.  출력: work/parser_model/ (가중치), out/train_log.csv
wage_min(숫자 하한)은 모델이 아니라 rule_parser.parse_wage_min 으로 뽑는다(숫자 추출은 규칙이 정확하고 설명 가능).
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from common import LABEL2ID, ID2LABEL, OUT, SEED, SLOT_NAMES, WORK, empty_cond, read_jsonl
from rule_parser import parse_wage_min

BASE = "jhgan/ko-sroberta-multitask"
MODEL_DIR = WORK / "parser_model"
MAX_LEN = 64


class SlotParser(nn.Module):
    def __init__(self, base: str = BASE):
        super().__init__()
        self.enc = AutoModel.from_pretrained(base)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(self.enc.config.hidden_size, len(SLOT_NAMES) * 3)

    def forward(self, input_ids, attention_mask):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)          # mean pooling
        return self.head(self.drop(pooled)).view(-1, len(SLOT_NAMES), 3)


def encode_labels(rows):
    return torch.tensor([[LABEL2ID[r["slots"][s]] for s in SLOT_NAMES] for r in rows])


class Parser:
    """학습된 모델로 문장 → 조건."""

    def __init__(self, model_dir=MODEL_DIR):
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = SlotParser(str(model_dir / "encoder"))
        self.model.head.load_state_dict(torch.load(model_dir / "head.pt"))
        self.model.eval()

    @torch.no_grad()
    def parse_many(self, texts, bs=32):
        out = []
        for i in range(0, len(texts), bs):
            enc = self.tok(texts[i:i + bs], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            pred = self.model(enc["input_ids"], enc["attention_mask"]).argmax(-1).tolist()
            for t, p in zip(texts[i:i + bs], pred):
                c = empty_cond()
                c["slots"] = {s: ID2LABEL[k] for s, k in zip(SLOT_NAMES, p)}
                c["wage_min"] = parse_wage_min(t)
                if c["wage_min"] is not None and c["slots"]["wage"] == 0:
                    c["slots"]["wage"] = 1
                out.append(c)
        return out

    def parse(self, text):
        return self.parse_many([text])[0]


def slot_f1(gold, pred):
    """(슬롯, 방향) 쌍 단위 micro F1. 0(언급 없음)은 음성으로 본다."""
    tp = ((gold == pred) & (gold != LABEL2ID[0])).sum()
    fp = ((pred != LABEL2ID[0]) & (gold != pred)).sum()
    fn = ((gold != LABEL2ID[0]) & (gold != pred)).sum()
    return 2 * tp / max(1, 2 * tp + fp + fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--bs", type=int, default=16)
    args = ap.parse_args()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(8)

    rows = read_jsonl(WORK / "synth.jsonl")
    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "dev"]
    print(f"train {len(train)}, dev {len(dev)}")
    tok = AutoTokenizer.from_pretrained(BASE)
    model = SlotParser()
    # '언급 없음'(0)이 대부분이라 방향 라벨에 가중치
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([3.0, 1.0, 3.0]))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(train) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / (0.1 * steps)) * max(0.0, (steps - s) / (0.9 * steps)))

    def batches(data, shuffle):
        idx = np.random.permutation(len(data)) if shuffle else np.arange(len(data))
        for i in range(0, len(data), args.bs):
            part = [data[j] for j in idx[i:i + args.bs]]
            enc = tok([r["text"] for r in part], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            yield enc, encode_labels(part)

    log, best = [], -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for enc, y in batches(train, True):
            logits = model(enc["input_ids"], enc["attention_mask"])
            loss = loss_fn(logits.reshape(-1, 3), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
        model.eval()
        golds, preds = [], []
        with torch.no_grad():
            for enc, y in batches(dev, False):
                preds.append(model(enc["input_ids"], enc["attention_mask"]).argmax(-1))
                golds.append(y)
        g, p = torch.cat(golds).numpy(), torch.cat(preds).numpy()
        f1, em = slot_f1(g, p), (g == p).all(1).mean()
        log.append({"epoch": ep, "train_loss": tot / len(train), "dev_slot_f1": f1, "dev_exact": em, "sec": time.time() - t0})
        print(log[-1], flush=True)
        if f1 > best:
            best = f1
            model.enc.save_pretrained(MODEL_DIR / "encoder")
            tok.save_pretrained(MODEL_DIR)
            torch.save(model.head.state_dict(), MODEL_DIR / "head.pt")
    pd.DataFrame(log).to_csv(OUT / "train_log.csv", index=False)
    print("best dev slot F1", round(best, 4))


if __name__ == "__main__":
    main()
