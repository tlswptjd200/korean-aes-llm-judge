"""KNOW 재직자조사 원자료(응답자 17,143명)를 직업 570개 표로 묶는다.

출력 work/jobs.csv: 직업 1행, 원지표 평균·중앙값 + 조건(슬롯)별 직업 점수(z점수).
원자료가 공공누리 제4유형(변경금지)이라 결과 표도 저장소에 올리지 않고 이 스크립트로 다시 만든다.
"""
import numpy as np
import pandas as pd

from common import RAW, SLOT_NAMES, WORK

# 한국고용직업분류(KECO) 2018 대분류
KECO_MAJOR = {
    "0": "경영·사무·금융·보험", "1": "연구·공학기술", "2": "교육·법률·사회복지·경찰·소방·군인",
    "3": "보건·의료", "4": "예술·디자인·방송·스포츠", "5": "미용·여행·숙박·음식·경비·청소",
    "6": "영업·판매·운전·운송", "7": "건설·채굴", "8": "설치·정비·생산", "9": "농림어업",
}

# 슬롯 → 직업 지표(평균한 뒤 직업 간 z점수). 부호는 '슬롯 +1'이 뜻하는 방향.
SLOT_FEATURES = {
    "people":       ["sq7", "sq5", "kq5_1", "kq32_1"],      # 사회성, 협조, 고객서비스, 의사소통
    "hours":        ["hours", "wlb_problem"],               # 주당 근로시간, 일-생활 균형 어려움
    "stability":    ["bq9"],                                # 직업 안정성
    "growth":       ["bq10"],                               # 발전 가능성
    "wage":         ["log_wage"],                           # 연봉 중앙값(로그)
    "emotional":    ["bq17"],                               # 감정노동 비율
    "creativity":   ["sq15"],                               # 혁신
    "analysis":     ["sq16", "kq14_1", "kq3_1"],            # 분석적 사고, 산수와 수학, 경제와 회계
    "leadership":   ["sq4", "kq6_1", "kq1_1"],              # 리더십, 인사, 경영 및 행정
    "independence": ["sq14"],                               # 독립성
    "tech":         ["kq9_1", "kq10_1", "kq31_1"],          # 컴퓨터와 전자공학, 공학과 기술, 통신
    "arts":         ["kq26_1", "kq11_1"],                   # 예술, 디자인
    "care":         ["kq21_1", "kq22_1", "kq23_1", "kq18_1", "sq6"],  # 의료, 상담, 교육, 심리, 배려
    "hands_on":     ["kq13_1", "kq7_1", "kq12_1"],          # 기계, 상품제조 및 공정, 건축및설계
}


def main():
    df = pd.read_csv(RAW / "know2019_raw.csv", encoding="cp949").copy()
    df["wlb_problem"] = df[[f"bq16_{i}" for i in range(1, 6)]].mean(axis=1)
    mean_cols = ([f"sq{i}" for i in range(1, 17)] + [f"kq{i}_1" for i in range(1, 34)]
                 + ["bq7", "bq9", "bq10", "bq11", "bq12_5", "bq17", "wlb_problem"])
    g = df.groupby("knowcode")
    jobs = g[mean_cols].mean()
    jobs["job"] = g["job"].first()
    jobs["keco"] = g["keco18_4digit"].first().astype(int).astype(str).str.zfill(4)
    jobs["field"] = jobs["keco"].str[0].map(KECO_MAJOR)
    jobs["n"] = g.size()
    jobs["wage"] = g["bq31_1"].median()          # 임금근로자 연봉 중앙값 (만원)
    jobs["wage_start"] = g["bq31_2"].median()    # 초임 연봉 중앙값 (만원)
    jobs["hours"] = g["bq30"].median()           # 주당 근로시간 중앙값
    jobs["log_wage"] = np.log(jobs["wage"])

    z = (jobs - jobs.mean(numeric_only=True)) / jobs.std(numeric_only=True)
    for slot in SLOT_NAMES:
        jobs[f"f_{slot}"] = z[SLOT_FEATURES[slot]].mean(axis=1)
    # 결측(연봉 응답이 없는 직업 등)은 평균(0)으로
    jobs[[f"f_{s}" for s in SLOT_NAMES]] = jobs[[f"f_{s}" for s in SLOT_NAMES]].fillna(0.0)

    jobs = jobs.reset_index().sort_values("knowcode")
    jobs.to_csv(WORK / "jobs.csv", index=False, encoding="utf-8-sig")
    print(f"직업 {len(jobs)}개, 응답자 {len(df)}명 → {WORK / 'jobs.csv'}")
    print(jobs.groupby("field").size().to_string())
    print("연봉 결측 직업:", int(jobs["wage"].isna().sum()))


if __name__ == "__main__":
    main()
