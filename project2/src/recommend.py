"""조건 → 직업 점수 → 상위 직업과 근거.

점수 = Σ_slot (조건값 × 직업의 슬롯 z점수). wage_min 이 있으면 초임 연봉 중앙값이 그 이상인 직업만 남긴다.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from common import SLOTS, SLOT_NAMES, WORK


@lru_cache(maxsize=1)
def load_jobs() -> pd.DataFrame:
    return pd.read_csv(WORK / "jobs.csv")


def score(cond: dict, jobs: pd.DataFrame | None = None) -> pd.DataFrame:
    jobs = load_jobs() if jobs is None else jobs
    w = np.array([cond["slots"][s] for s in SLOT_NAMES], dtype=float)
    f = jobs[[f"f_{s}" for s in SLOT_NAMES]].to_numpy()
    out = jobs.assign(score=f @ w)
    if cond.get("wage_min"):
        out = out[out["wage_start"].fillna(0) >= cond["wage_min"]]
    return out.sort_values("score", ascending=False)


def recommend(cond: dict, k: int = 5) -> list[dict]:
    if not any(cond["slots"].values()) and not cond.get("wage_min"):
        return []
    res = []
    for _, r in score(cond).head(k).iterrows():
        contrib = sorted(((cond["slots"][s] * r[f"f_{s}"], s) for s in SLOT_NAMES if cond["slots"][s]), reverse=True)
        reasons = [f"{SLOTS[s]['ko']} {'낮음' if cond['slots'][s] < 0 else '높음'}" for c, s in contrib if c > 0.3][:3]
        res.append({"job": r["job"], "field": r["field"], "score": round(float(r["score"]), 2),
                    "wage": r["wage"], "wage_start": r["wage_start"], "hours": r["hours"],
                    "satisfaction": round(float(r["bq12_5"]), 2), "reasons": reasons})
    return res


def topk_set(cond: dict, k: int = 10) -> set:
    if not any(cond["slots"].values()) and not cond.get("wage_min"):
        return set()
    return set(score(cond).head(k)["knowcode"])
