"""분석 로직: 기술적 분석 / 몬테카를로 예측 / 확률 계산 / 전체 분석 파이프라인"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from config import FORECAST_DAYS
from data_sources import NewsCrawler, NewsItem, OllamaClient, get_prices, is_korean, money


class TechnicalAnalyzer:
    """일봉 데이터로 지표를 계산하고 초보자용 설명 문장을 만든다."""

    def __init__(self, daily: pd.DataFrame, kr: bool):
        self.daily = daily
        self.kr = kr

    @staticmethod
    def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        c = d["Close"]
        d["MA20"], d["MA60"] = c.rolling(20).mean(), c.rolling(60).mean()
        std = c.rolling(20).std()
        d["BBU"], d["BBL"] = d["MA20"] + 2 * std, d["MA20"] - 2 * std
        delta = c.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        d["RSI"] = 100 - 100 / (1 + gain / loss)
        d["MACD"] = c.ewm(span=12).mean() - c.ewm(span=26).mean()
        d["SIG"] = d["MACD"].ewm(span=9).mean()
        return d

    def summarize(self) -> tuple[str, int]:
        """(쉬운 설명 텍스트, 기술적 종합 점수 -4~+4)"""
        d = self.add_indicators(self.daily).dropna()
        if len(d) < 5:
            return "데이터가 부족해서 분석하기 어려워요.", 0
        last, prev = d.iloc[-1], d.iloc[-2]
        ret = d["Close"].pct_change().dropna()
        mdd = (d["Close"] / d["Close"].cummax() - 1).min()
        vol = ret.std() * np.sqrt(252)
        sharpe = ret.mean() / ret.std() * np.sqrt(252) if ret.std() else 0
        hi, lo = self.daily["Close"].max(), self.daily["Close"].min()
        pos = (last.Close - lo) / (hi - lo) * 100 if hi > lo else 50
        day = last.Close / prev.Close - 1

        score = (1 if last.MA20 > last.MA60 else -1) + (1 if last.MACD > last.SIG else -1) \
            + (1 if last.Close > last.MA20 else -1) \
            + (1 if last.RSI < 30 else -1 if last.RSI > 70 else 0)
        vol_txt = "차분한 편" if vol < 0.2 else "보통" if vol < 0.4 else "롤러코스터급으로 출렁이는 편"
        lines = [
            f"📌 현재가: {money(last.Close, self.kr)} (전날 대비 {day:+.1%})",
            "📈 요즘 흐름: " + ("20일 평균선이 60일 평균선 위에 있어요 → 최근 오르는 흐름이에요." if last.MA20 > last.MA60
                             else "20일 평균선이 60일 평균선 아래에 있어요 → 최근 내리는 흐름이에요."),
            "💹 평균 대비 위치: " + ("현재가가 20일 평균보다 위예요 (평균보다 비싸게 거래 중)" if last.Close > last.MA20
                                else "현재가가 20일 평균보다 아래예요 (평균보다 싸게 거래 중)"),
            f"🌡 과열도(RSI {last.RSI:.0f}): " + ("너무 많이 올라서 과열 상태예요. 잠깐 쉬어갈 수 있어요." if last.RSI > 70
                                           else "너무 많이 떨어진 상태예요. 반등할 수도 있어요." if last.RSI < 30 else "보통 수준이에요."),
            "⚡ 힘의 방향(MACD): " + ("오르는 힘이 더 세요." if last.MACD > last.SIG else "내리는 힘이 더 세요."),
            "📏 가격 띠(볼린저): " + ("위쪽 띠를 뚫었어요 (단기 급등)." if last.Close > last.BBU
                                 else "아래쪽 띠를 뚫었어요 (단기 급락)." if last.Close < last.BBL else "정상 범위 안에 있어요."),
            f"🎢 출렁임(변동성 {vol:.0%}): {vol_txt}.",
            f"📉 1년 중 최악의 하락(MDD {mdd:.0%}): 100만원이 {100 * (1 + mdd):.0f}만원까지 줄었던 적이 있어요.",
            f"📍 1년 가격 위치: 최저가~최고가 중 {pos:.0f}% 지점 ({'높은 편' if pos > 70 else '낮은 편' if pos < 30 else '중간'})",
            f"🏅 위험 대비 성과(샤프 {sharpe:.2f}): " + ("괜찮은 편이에요." if sharpe > 1 else "보통이에요." if sharpe > 0 else "최근 1년은 별로였어요."),
            "", f"🚦 기술적 종합 점수: {score:+d} (−4 매우 약세 ~ +4 매우 강세)"]
        return "\n".join(lines), score


@dataclass
class ForecastResult:
    paths: np.ndarray          # (시뮬레이션 수, 일수) 가격 경로
    probs: dict                # {"up","flat","down"} 퍼센트


class MonteCarloForecaster:
    """과거 수익률의 평균/변동성으로 미래 가격 경로를 여러 번 시뮬레이션한다."""

    def __init__(self, days: int = FORECAST_DAYS, simulations: int = 3000):
        self.days, self.simulations = days, simulations

    def run(self, df: pd.DataFrame, bias: float = 0.0) -> ForecastResult:
        close = df["Close"].dropna()
        r = np.log(close / close.shift(1)).dropna()
        mu, sigma = r.mean() + bias * r.std() * 0.1, r.std()      # bias: LLM의 방향성을 약하게 반영
        shocks = np.random.normal(mu, sigma, (self.simulations, self.days))
        paths = close.iloc[-1] * np.exp(np.cumsum(shocks, axis=1))
        change = paths[:, -1] / close.iloc[-1] - 1
        probs = {"up": (change > 0.02).mean() * 100, "flat": (abs(change) <= 0.02).mean() * 100,
                 "down": (change < -0.02).mean() * 100}
        return ForecastResult(paths, probs)


def normalize_probs(p: dict) -> dict | None:
    """LLM이 준 확률을 합 100으로 정규화 (이상하면 None)"""
    try:
        v = {k: max(float(p.get(k, 0)), 0) for k in ("up", "flat", "down")}
        total = sum(v.values())
        return {k: v[k] / total * 100 for k in v} if total > 0 else None
    except Exception:
        return None


def blend_probs(llm_probs: dict | None, mc_probs: dict) -> dict:
    """LLM 확률과 통계(몬테카를로) 확률의 평균. LLM이 없으면 통계만 사용."""
    if not llm_probs:
        return dict(mc_probs)
    return {k: (llm_probs[k] + mc_probs[k]) / 2 for k in mc_probs}


# ---------- 전체 분석 파이프라인 ----------
@dataclass
class AnalysisResult:
    ticker: str
    name: str
    kr: bool
    daily: pd.DataFrame
    tech_text: str
    score: int
    news: list[NewsItem]
    ai: dict
    probs: dict            # 최종(LLM+통계) 확률
    mc_probs: dict         # 통계 모델만의 확률
    paths: np.ndarray


class AnalysisPipeline:
    """각 부품(뉴스/LLM/예측기)을 조립해서 한 종목을 끝까지 분석한다."""

    def __init__(self, news=None, llm=None, forecaster=None):
        self.news = news or NewsCrawler()
        self.llm = llm or OllamaClient()
        self.forecaster = forecaster or MonteCarloForecaster()

    def run(self, ticker: str, name: str,
            on_status: Callable[[str], None] = lambda m: None,
            on_partial: Callable[[list[NewsItem], str], None] = lambda n, t: None) -> AnalysisResult | None:
        kr = is_korean(ticker)
        on_status("데이터 수집 중...")
        daily = get_prices(ticker, "1y", "1d")
        if daily.empty:
            on_status("가격 데이터를 가져오지 못했어요 (지원하지 않는 종목일 수 있어요)")
            return None

        tech_text, score = TechnicalAnalyzer(daily, kr).summarize()
        news = self.news.fetch(name, kr, ticker)
        on_partial(news, tech_text)                      # AI 분석 전에 먼저 화면에 보여주기

        on_status("AI가 뉴스와 차트를 읽는 중... (수십 초 걸려요)")
        ai = self.llm.analyze(name, news, tech_text)
        llm_probs = None if "error" in ai else normalize_probs(ai.get("prob", {}))
        bias = (llm_probs["up"] - llm_probs["down"]) / 100 if llm_probs else 0.0
        forecast = self.forecaster.run(daily, bias)
        return AnalysisResult(ticker, name, kr, daily, tech_text, score, news, ai,
                              blend_probs(llm_probs, forecast.probs), forecast.probs, forecast.paths)
