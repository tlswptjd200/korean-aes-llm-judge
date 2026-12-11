"""공공데이터포털에서 KNOW 재직자조사(성격·지식) 원자료를 내려받는다.

데이터: 한국고용정보원_한국직업정보(KNOW)_재직자조사_성격_지식 (data.go.kr 15114089)
이용조건: 공공누리 제4유형(출처표시, 상업적 이용금지, 변경금지) → 원자료는 저장소에 올리지 않는다.
"""
import io
import zipfile

import requests

from common import RAW

PAGE = "https://www.data.go.kr/data/15114089/fileData.do"
DETAIL_PK = "uddi:c2ffab8e-2587-4905-8525-f19476c5f856"


def main():
    s = requests.Session()
    s.get(PAGE, timeout=30)
    r = s.post("https://www.data.go.kr/tcs/dss/selectFileDataDownload.do", timeout=30, data={
        "publicDataDetailPk": DETAIL_PK, "publicDataPk": "15114089",
        "atchFileId": "", "fileDetailSn": "1", "publicDataTyCode": "PR0051"})
    info = r.json()
    if not info.get("status"):
        raise SystemExit(f"다운로드 정보 요청 실패: {info.get('error')}. {PAGE} 에서 직접 받아 raw/ 에 풀어 두세요.")
    url = (f"https://www.data.go.kr/cmm/cmm/fileDownload.do?atchFileId={info['atchFileId']}"
           f"&fileDetailSn={info['fileDetailSn']}")
    z = zipfile.ZipFile(io.BytesIO(s.get(url, timeout=120).content))
    for m in z.infolist():
        out = RAW / ("know2019_raw.csv" if m.filename.endswith(".csv") else "know2019_codebook.xlsx")
        out.write_bytes(z.read(m))
        print("saved", out, m.file_size)


if __name__ == "__main__":
    main()
