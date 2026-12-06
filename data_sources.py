"""외부에서 데이터를 가져오는 곳: 주가(야후) / 뉴스(네이버 증권·Finviz 크롤링) / 로컬 LLM(Ollama)"""
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime
from html import unescape
from urllib.parse import urljoin

import requests
import yfinance as yf

from config import OLLAMA_MODEL, OLLAMA_URL


# ---------- 주가 ----------
def is_korean(ticker: str) -> bool:
    return ticker.endswith((".KS", ".KQ"))


def money(value: float, kr: bool) -> str:
    return f"{value:,.0f}원" if kr else f"${value:,.2f}"


def get_prices(ticker: str, period: str, interval: str):
    return yf.Ticker(ticker).history(period=period, interval=interval)


# ---------- 뉴스 ----------
@dataclass
class NewsItem:
    title: str
    link: str
    date: str


class NewsCrawler:
    """뉴스 사이트에 직접 접속해서 종목 뉴스를 수집(크롤링)한다. 실행할 때마다 새로 가져와서 항상 최신이에요.
    - 한국 종목: 네이버 증권 종목 뉴스 (종목코드로 조회 -> 그 종목 기사만)
    - 해외 종목: Finviz 종목 페이지의 뉴스 표 (HTML을 BeautifulSoup으로 파싱)
    기사 날짜는 'YYYY-MM-DD HH:MM'으로 저장하고, 전체를 최신순(오늘 기사 먼저)으로 정렬해서 돌려준다."""

    HEADERS = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
               "Accept-Language": "ko-KR,ko;q=0.9,en;q=0.8"}

    def __init__(self, limit: int = 12, max_pages: int = 3):
        self.limit, self.max_pages = limit, max_pages

    def fetch(self, name: str, kr: bool, ticker: str = "") -> list[NewsItem]:
        try:
            found = self._crawl_naver(ticker.split(".")[0]) if kr else self._crawl_finviz(ticker)
        except Exception as e:
            print(f"[뉴스 크롤링 실패] {name}: {e}")
            return []
        if not found:
            print(f"[뉴스 크롤링] {name}: 기사를 찾지 못했어요 (지원하지 않는 종목이거나 사이트 구조 변경/접속 차단)")
        found.sort(key=lambda x: x[0], reverse=True)              # 최신순
        seen, out = set(), []
        for _, item in found:
            if item.title not in seen:
                seen.add(item.title)
                out.append(item)
        return out[: self.limit]

    # ---------- 한국: 네이버 증권 종목 뉴스 ----------
    def _crawl_naver(self, code: str) -> list[tuple[datetime, NewsItem]]:
        """예전 HTML 뉴스 페이지(finance.naver.com/item/news_news.naver)는 2026-09부터 폐쇄(HTTP 410)돼서,
        네이버 증권 모바일이 쓰는 뉴스 주소(JSON)를 읽는다. 비공식 주소라 바뀔 수 있어요."""
        found = []
        headers = {**self.HEADERS, "Referer": f"https://m.stock.naver.com/domestic/stock/{code}/news"}
        for page in range(1, self.max_pages + 1):
            try:
                data = self._get_json(f"https://m.stock.naver.com/api/news/stock/{code}",
                                      {"pageSize": 20, "page": page}, headers)
            except Exception:
                if found:                                   # 앞 페이지에서 받은 기사는 살린다
                    break
                raise
            articles = self._flatten_articles(data)
            for it in articles:
                title = unescape(re.sub(r"<[^>]+>", "", str(it.get("title", "")))).strip()
                try:
                    when = datetime.strptime(re.sub(r"\D", "", str(it.get("datetime", "")))[:12], "%Y%m%d%H%M")
                except ValueError:
                    continue
                link = it.get("mobileNewsUrl") or (
                    f"https://n.news.naver.com/mnews/article/{it.get('officeId')}/{it.get('articleId')}")
                if title:
                    found.append((when, NewsItem(title, link, when.strftime("%Y-%m-%d %H:%M"))))
            if not articles or len(found) >= self.limit * 2:
                break
            time.sleep(0.3)                                 # 서버에 부담 주지 않게 잠깐 쉬기
        return found

    @staticmethod
    def _get_json(url: str, params: dict, headers: dict, tries: int = 3):
        """가끔 502가 나서 몇 번 다시 시도한다."""
        reason = ""
        for i in range(tries):
            try:
                r = requests.get(url, params=params, headers=headers, timeout=10)
                if r.status_code == 200:
                    return r.json()
                reason = f"HTTP {r.status_code}"
            except Exception as e:
                reason = str(e)
            time.sleep(0.5 * (i + 1))
        raise RuntimeError(f"네이버 증권 뉴스 요청 실패 ({reason})")

    @staticmethod
    def _flatten_articles(data) -> list[dict]:
        """응답 모양이 {total, items} 한 개이든, [{total, items}, ...] 묶음 목록이든 기사만 꺼낸다."""
        groups = data if isinstance(data, list) else [data]
        out = []
        for g in groups:
            if isinstance(g, dict):
                if isinstance(g.get("items"), list):
                    out += [i for i in g["items"] if isinstance(i, dict)]
                elif "title" in g:
                    out.append(g)
        return out

    # ---------- 해외: Finviz 뉴스 표 (HTML 크롤링) ----------
    def _crawl_finviz(self, ticker: str) -> list[tuple[datetime, NewsItem]]:
        if not ticker:
            return []
        try:
            from bs4 import BeautifulSoup                   # 해외 종목에서만 필요 (없어도 한국 종목은 동작)
        except ImportError:
            print("[뉴스 크롤링] 해외 종목 뉴스는 beautifulsoup4가 필요해요: pip install beautifulsoup4")
            return []
        r = requests.get("https://finviz.com/quote.ashx", params={"t": ticker.upper(), "p": "d"},
                         timeout=10, headers=self.HEADERS)
        soup = BeautifulSoup(r.text, "html.parser")
        found, day = [], None
        for row in soup.select("#news-table tr, table.fullview-news-outer tr"):
            cells, a = row.find_all("td"), row.select_one("a[href]")
            if len(cells) < 2 or not a:
                continue
            text = cells[0].get_text(" ", strip=True)                   # 'Nov-30-26 09:30AM' / 'Today 09:30AM' / '08:15AM'
            m = re.search(r"(?:(\w{3}-\d{2}-\d{2})\s+)?(\d{1,2}:\d{2}\s?[AP]M)", text)
            if not m:
                continue
            if m.group(1):
                day = datetime.strptime(m.group(1), "%b-%d-%y").date()
            elif "Today" in text:
                day = datetime.now().date()
            if day is None:
                continue
            clock = datetime.strptime(m.group(2).replace(" ", ""), "%I:%M%p").time()
            when = datetime.combine(day, clock)
            found.append((when, NewsItem(a.get_text(strip=True), urljoin("https://finviz.com", a["href"]),
                                         when.strftime("%Y-%m-%d %H:%M"))))
        return found


# ---------- 로컬 LLM ----------
class OllamaClient:
    """뉴스 + 차트 분석 텍스트를 보내서 초보자용 요약/확률/시나리오(JSON)를 받는다."""

    def __init__(self, url: str = OLLAMA_URL, model: str = OLLAMA_MODEL, timeout: int = 240):
        self.url, self.model, self.timeout = url, model, timeout

    def analyze(self, name: str, news: list[NewsItem], tech_text: str) -> dict:
        """성공하면 분석 dict, 실패하면 {"error": 메시지}"""
        try:
            r = requests.post(self.url, json={"model": self.model, "prompt": self._build_prompt(name, news, tech_text),
                                              "stream": False, "format": "json"}, timeout=self.timeout)
            return json.loads(r.json()["response"])
        except Exception as e:
            return {"error": f"로컬 AI(Ollama)를 사용할 수 없어요. Ollama가 켜져 있는지 확인해 주세요.\n({e})"}

    @staticmethod
    def _build_prompt(name: str, news: list[NewsItem], tech_text: str) -> str:
        titles = "\n".join(f"- {n.title}" for n in news) or "(뉴스 없음)"
        return f"""너는 주식을 처음 하는 사람에게 설명해 주는 친절한 선생님이다. 종목: {name}
[최신 뉴스 제목]\n{titles}\n[차트 분석]\n{tech_text}
규칙: 반드시 한국어, 중학생도 이해할 쉬운 말, 전문용어를 쓰면 괄호로 쉬운 설명을 붙인다.
주어진 정보만 근거로 하고 확실한 것처럼 단정하지 않는다. prob 합은 100. 아래 JSON으로만 답해라.
{{"beginner_summary":"이 종목이 요즘 어떤 상황인지 초보자용 2~3문장",
"news_summary":"뉴스 핵심 3~4줄 요약","sentiment":"긍정|중립|부정",
"prob":{{"up":0,"flat":0,"down":0}},
"scenarios":[{{"name":"상승 시나리오","prob":0,"reason":"쉬운 이유"}},
{{"name":"횡보 시나리오","prob":0,"reason":"쉬운 이유"}},{{"name":"하락 시나리오","prob":0,"reason":"쉬운 이유"}}],
"key_risks":["주의할 점1","주의할 점2"],"beginner_tip":"초보자가 이 종목을 볼 때 알아둘 점 1~2문장"}}"""
