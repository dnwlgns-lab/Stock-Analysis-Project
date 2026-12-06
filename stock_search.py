"""종목 검색: 한국 전 종목(KRX 공식 목록) + 네이버 증권 + 야후 파이낸스"""
import difflib
import re
import threading

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from config import ALIAS, BIG, KRX_CACHE, US_KR

CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
HANGUL = "[가-힣ㄱ-ㅎ]"


def normalize(s: str) -> str:
    """공백 제거 + 소문자"""
    return re.sub(r"\s+", "", str(s)).lower()


def chosung(s: str) -> str:
    """'삼성전자' -> 'ㅅㅅㅈㅈ'"""
    return "".join(CHO[(ord(c) - 0xAC00) // 588] if "가" <= c <= "힣" else c for c in str(s))


class StockSearcher:
    """종목 이름/코드/티커로 검색한다. 검색 결과는 [(야후 티커, 종목명), ...]"""

    def __init__(self):
        self.df: pd.DataFrame | None = None
        self.source = ""
        self._ready = threading.Event()

    @property
    def count(self) -> int:
        return 0 if self.df is None else len(self.df)

    # ---------- 종목 목록 로딩 ----------
    def load(self) -> None:
        """저장본 -> KRX KIND -> FinanceDataReader 순서로 시도 (백그라운드 스레드에서 호출)"""
        df, fresh = self._read_cache(), False
        if df is not None:
            self.source = "저장된 목록"
        else:
            df, self.source, fresh = self._download_kind(), "KRX 공식 목록", True
            if df is None:
                df, self.source, fresh = self._download_fdr(), "FinanceDataReader", True
        if df is not None:
            if fresh:
                try:
                    df.to_csv(KRX_CACHE, index=False, encoding="utf-8")
                except Exception:
                    pass
            df = df.copy()
            df["key"] = df["Name"].map(normalize)
            df["cho"] = df["Name"].map(chosung)
        self.df = df
        self._ready.set()

    @staticmethod
    def _read_cache():
        try:
            df = pd.read_csv(KRX_CACHE, dtype={"Code": str})
            return df if len(df) > 500 else None
        except Exception:
            return None

    @staticmethod
    def _download_kind():
        """KRX 상장법인 전체 목록 (추가 라이브러리 설치 불필요)"""
        strip = lambda x: re.sub(r"<[^>]+>", "", x).strip()
        for scheme in ("http://", "https://"):
            try:
                r = requests.get(scheme + "kind.krx.co.kr/corpgeneral/corpList.do?method=download&searchType=13",
                                 timeout=20, headers={"User-Agent": "Mozilla/5.0"})
                rows = re.findall(r"<tr[^>]*>(.*?)</tr>", r.content.decode("euc-kr", errors="ignore"), re.S)
                head = [strip(h) for h in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", rows[0], re.S)]
                idx = lambda n, d: head.index(n) if n in head else d
                i_name, i_mkt, i_code = idx("회사명", 0), idx("시장구분", 1), idx("종목코드", 2)
                data = []
                for row in rows[1:]:
                    td = [strip(x) for x in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
                    if len(td) <= max(i_name, i_mkt, i_code):
                        continue
                    mkt = td[i_mkt]
                    suffix = (".KS" if "유가" in mkt or "KOSPI" in mkt.upper()
                              else ".KQ" if "코스닥" in mkt or "KOSDAQ" in mkt.upper() else None)
                    if suffix and td[i_code]:
                        data.append((td[i_code].zfill(6), td[i_name], mkt, suffix))
                if len(data) > 500:
                    return pd.DataFrame(data, columns=["Code", "Name", "Market", "Suffix"])
            except Exception:
                continue
        return None

    @staticmethod
    def _download_fdr():
        try:
            import FinanceDataReader as fdr
            df = fdr.StockListing("KRX")[["Code", "Name", "Market"]]
            df = df[df["Market"].astype(str).str.startswith(("KOSPI", "KOSDAQ"))].copy()
            df["Suffix"] = np.where(df["Market"].astype(str).str.startswith("KOSPI"), ".KS", ".KQ")
            return df if len(df) > 500 else None
        except Exception:
            return None

    # ---------- 검색 ----------
    def search(self, query: str) -> list[tuple[str, str]]:
        query = query.strip()
        if not query:
            return []
        self._ready.wait(timeout=90)
        key = normalize(query)
        alias_key = key
        for a, b in ALIAS.items():
            alias_key = alias_key.replace(a, b)

        found: list[tuple[str, str]] = []
        if key in US_KR:
            found.append((US_KR[key], query))
        strong = False
        if self.df is not None:
            local, strong = self._search_local(query, alias_key)
            found += local
        if not strong:                                           # ETF, 해외주식 한글 이름 등
            found += self._search_naver(query)
        if not found or not re.search(HANGUL, query):            # 영어 이름/티커
            found += self._search_yahoo(query)

        results = self._dedupe(found)
        return results or self._check_ticker(query)

    def _search_local(self, query: str, key: str):
        """KRX 목록에서 검색. 반환: (결과, 이름이 실제로 일치했는지)"""
        df = self.df
        if re.fullmatch(r"[0-9A-Za-z]{6}", query) and (df["Code"] == query.upper()).any():
            hit = df[df["Code"] == query.upper()]
            return [(r.Code + r.Suffix, r.Name) for r in hit.itertuples()], True

        cands = []                                               # (등급, 행) 등급이 낮을수록 정확
        if re.fullmatch(r"[ㄱ-ㅎ]+", query):                      # 초성 검색
            cands += [(2, r) for r in df[df["cho"].str.contains(query, regex=False)].itertuples()]
        else:
            keys = df["key"]
            cands += [(0, r) for r in df[keys == key].itertuples()]
            cands += [(1, r) for r in df[keys.str.startswith(key) & (keys != key)].itertuples()]
            cands += [(2, r) for r in df[keys.str.contains(key, regex=False) & ~keys.str.startswith(key)].itertuples()]
            if len(cands) < 3:                                   # 오타 보정
                for k in difflib.get_close_matches(key, keys.tolist(), n=5, cutoff=0.5):
                    cands += [(3, r) for r in df[keys == k].itertuples()]
        cands.sort(key=lambda c: (c[0], c[1].Name not in BIG, len(c[1].Name)))
        results = [(r.Code + r.Suffix, r.Name) for _, r in cands[:15]]
        return results, any(c[0] < 3 for c in cands)

    @staticmethod
    def _search_naver(query: str) -> list[tuple[str, str]]:
        try:
            r = requests.get("https://ac.stock.naver.com/ac", params={"q": query, "target": "stock"},
                             timeout=8, headers={"User-Agent": "Mozilla/5.0"})
            out = []
            for it in r.json().get("items", []):
                code, kind, nation = it.get("code"), str(it.get("typeCode", "")).upper(), it.get("nationCode", "KOR")
                if code and nation == "KOR":
                    out.append((code + (".KQ" if "KOSDAQ" in kind else ".KS"), it.get("name", code)))
                elif code and nation == "USA":
                    out.append((str(it.get("reutersCode") or code).split(".")[0], it.get("name", code)))
            return out
        except Exception:
            return []

    @staticmethod
    def _search_yahoo(query: str) -> list[tuple[str, str]]:
        try:
            return [(r["symbol"], r.get("shortname") or r.get("longname") or r["symbol"])
                    for r in yf.Search(query, max_results=8).quotes]
        except Exception:
            return []

    @staticmethod
    def _check_ticker(query: str) -> list[tuple[str, str]]:
        """마지막 수단: 입력한 티커가 실제로 있는지 확인"""
        if re.fullmatch(r"[A-Za-z0-9.\-^=]{1,12}", query):
            try:
                if not yf.Ticker(query.upper()).history(period="5d").empty:
                    return [(query.upper(), query.upper())]
            except Exception:
                pass
        return []

    @staticmethod
    def _dedupe(items):
        seen, out = set(), []
        for symbol, name in items:
            if symbol not in seen:
                seen.add(symbol)
                out.append((symbol, name))
        return out
