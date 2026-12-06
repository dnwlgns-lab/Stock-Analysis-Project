"""실시간 주식 AI 분석기 (기말 프로젝트) - 실행 파일 (화면 + 차트)
실행: python main.py
사전 준비: pip install -r requirements.txt / Ollama 설치 후 `ollama pull qwen2.5:7b`
"""
import sys
import threading
import tkinter as tk
import webbrowser
from tkinter import scrolledtext, ttk

import matplotlib
matplotlib.use("TkAgg")
import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from analysis import AnalysisPipeline, AnalysisResult, TechnicalAnalyzer
from config import CHART_GUIDE, DISCLAIMER, FORECAST_DAYS, GLOSSARY, PERIODS, REFRESH_MS
from data_sources import get_prices, is_korean, money
from stock_search import StockSearcher

# ==================== 차트 그리기 ====================
matplotlib.rcParams["font.family"] = ("Malgun Gothic" if sys.platform.startswith("win")
                                      else "AppleGothic" if sys.platform == "darwin" else "NanumGothic")
matplotlib.rcParams["axes.unicode_minus"] = False


def draw_price_chart(fig, df: pd.DataFrame, title: str, kr: bool) -> None:
    d = TechnicalAnalyzer.add_indicators(df)
    fig.clear()
    gs = fig.add_gridspec(3, 1, height_ratios=[3, 1, 1], hspace=0.1)
    ax_price = fig.add_subplot(gs[0])
    ax_vol = fig.add_subplot(gs[1], sharex=ax_price)
    ax_rsi = fig.add_subplot(gs[2], sharex=ax_price)

    ax_price.plot(d.index, d.Close, label="가격", lw=1.5)
    ax_price.plot(d.index, d.MA20, label="20일 평균선(단기)", lw=1)
    ax_price.plot(d.index, d.MA60, label="60일 평균선(장기)", lw=1)
    ax_price.fill_between(d.index, d.BBL, d.BBU, alpha=0.1, label="보통 움직이는 범위")
    ax_price.set_title(f"{title}  현재 {money(d.Close.iloc[-1], kr)}")
    ax_price.legend(loc="upper left", fontsize=8)

    width = (d.index[1] - d.index[0]).total_seconds() / 86400 * 0.8 if len(d) > 1 else 0.8
    ax_vol.bar(d.index, d.Volume, width=width)
    ax_vol.set_ylabel("거래량")

    ax_rsi.plot(d.index, d.RSI, color="purple")
    ax_rsi.axhline(70, ls="--", c="r", lw=.6)
    ax_rsi.axhline(30, ls="--", c="g", lw=.6)
    ax_rsi.set_ylim(0, 100)
    ax_rsi.set_ylabel("과열도(RSI)")
    for ax in (ax_price, ax_vol):
        ax.tick_params(labelbottom=False)
    fig.autofmt_xdate()


def draw_forecast_chart(fig, daily: pd.DataFrame, paths: np.ndarray, name: str) -> None:
    fig.clear()
    ax = fig.add_subplot(111)
    hist = daily["Close"].iloc[-90:]
    future = pd.bdate_range(hist.index[-1] + pd.Timedelta(days=1), periods=paths.shape[1])
    p5, p25, p50, p75, p95 = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    ax.plot(hist.index, hist.values, label="과거 가격")
    ax.plot(future, p50, "--", c="orange", label="가장 흔한 예상 경로")
    ax.fill_between(future, p25, p75, alpha=0.35, color="orange", label="절반의 경우가 들어오는 범위")
    ax.fill_between(future, p5, p95, alpha=0.15, color="orange", label="대부분(90%)이 들어오는 범위")
    ax.set_title(f"{name} 앞으로 {FORECAST_DAYS}영업일 예상 (정답이 아니라 '가능한 범위'예요)")
    ax.legend(loc="upper left", fontsize=8)
    fig.autofmt_xdate()


# ==================== 화면에 보여줄 문장 만들기 ====================
def verdict_text(p: dict) -> str:
    """최종 확률 -> 신호등 한 줄 결론"""
    if p["up"] >= 40 and p["up"] > p["down"] + 10:
        head = "🟢 앞으로 오를 가능성이 더 높게 보여요"
    elif p["down"] >= 40 and p["down"] > p["up"] + 10:
        head = "🔴 앞으로 내릴 가능성이 더 높게 보여요"
    else:
        head = "🟡 방향이 뚜렷하지 않아요 (오를지 내릴지 비슷해요)"
    return head + "\n※ 확정이 아닌 참고용 예상이에요"


def ai_report_text(ai: dict, mc_probs: dict) -> str:
    """LLM 결과(dict) -> 보기 좋은 리포트 문장"""
    if "error" in ai:
        body = ai["error"] + "\n\n(AI 없이 통계 예측과 차트 분석만 표시돼요)"
    else:
        icons = {"상승": "🟢", "횡보": "🟡", "하락": "🔴"}
        body = (f"💬 쉽게 말하면\n{ai.get('beginner_summary', '')}\n\n"
                f"📰 뉴스 요약 (분위기: {ai.get('sentiment', '-')})\n{ai.get('news_summary', '')}\n\n🔮 앞으로 시나리오\n")
        for s in ai.get("scenarios", []):
            name = str(s.get("name", ""))
            icon = next((v for k, v in icons.items() if k in name), "•")
            body += f"\n{icon} {name} (AI 추정 {s.get('prob')}%)\n   왜? {s.get('reason')}\n"
        body += "\n⚠ 조심할 점\n" + "\n".join(f"  - {r}" for r in ai.get("key_risks", []))
        body += f"\n\n🎓 초보자 팁\n{ai.get('beginner_tip', '')}"
    return (body + f"\n\n📊 통계 모델(과거 움직임 3000번 시뮬레이션) 결과: 오름 {mc_probs['up']:.0f}% / "
            f"비슷 {mc_probs['flat']:.0f}% / 내림 {mc_probs['down']:.0f}%"
            f"\n   (한 달 뒤 ±2% 넘게 움직이면 오름/내림으로 계산해요)\n\n{DISCLAIMER}")


# ==================== 화면(GUI) ====================
FONT = ("맑은 고딕", 10)


class StockApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("실시간 주식 AI 분석기 (초보자용)")
        self.geometry("1400x850")
        self.searcher = StockSearcher()
        self.pipeline = AnalysisPipeline()
        self.ticker, self.name, self.kr, self.news = "", "", True, []
        self._refresh_loop_started = False

        self._build_toolbar()
        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True)
        self._build_chart_panel(body)
        self._build_result_panel(body)
        threading.Thread(target=self._load_stock_list, daemon=True).start()

    # ---------------- 화면 구성 ----------------
    def _build_toolbar(self):
        bar = ttk.Frame(self, padding=6)
        bar.pack(fill="x")
        ttk.Label(bar, text="종목 검색:").pack(side="left")
        self.entry = ttk.Entry(bar, width=20)
        self.entry.pack(side="left", padx=4)
        self.entry.bind("<Return>", lambda e: self.on_search())
        ttk.Button(bar, text="검색", command=self.on_search).pack(side="left")
        self.combo = ttk.Combobox(bar, width=32, state="readonly")
        self.combo.pack(side="left", padx=6)
        self.combo.bind("<<ComboboxSelected>>", lambda e: self.on_select())
        self.period = ttk.Combobox(bar, values=list(PERIODS), width=12, state="readonly")
        self.period.set("5일(5분봉)")
        self.period.pack(side="left", padx=6)
        self.period.bind("<<ComboboxSelected>>", lambda e: self.refresh_chart())
        self.status = ttk.Label(bar, text="")
        self.status.pack(side="left", padx=10)

    def _build_chart_panel(self, body):
        frame = ttk.Frame(body)
        body.add(frame, weight=3)
        tabs = ttk.Notebook(frame)
        tabs.pack(fill="both", expand=True)
        self.fig_price, self.fig_forecast = Figure(figsize=(8, 6)), Figure(figsize=(8, 6))
        self.canvas_price = self._add_chart_tab(tabs, self.fig_price, "실시간 차트")
        self.canvas_forecast = self._add_chart_tab(tabs, self.fig_forecast, "미래 예측 차트")
        ttk.Label(frame, text=CHART_GUIDE, justify="left", foreground="#555",
                  wraplength=800).pack(fill="x", padx=6, pady=4)

    @staticmethod
    def _add_chart_tab(tabs, fig, title):
        tab = tk.Frame(tabs)
        tabs.add(tab, text=title)
        canvas = FigureCanvasTkAgg(fig, tab)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        return canvas

    def _build_result_panel(self, body):
        frame = ttk.Frame(body, padding=6)
        body.add(frame, weight=2)
        self.verdict = ttk.Label(frame, text="🚦 종목을 검색하면 결론이 여기에 표시돼요",
                                 font=("맑은 고딕", 13, "bold"), wraplength=520, justify="left")
        self.verdict.pack(fill="x", pady=(0, 6))

        box = ttk.LabelFrame(frame, text="앞으로 한 달 예상 확률 (AI + 통계 평균)")
        box.pack(fill="x")
        self.bars = {}
        for key, label in (("up", "오름 ▲"), ("flat", "비슷 ■"), ("down", "내림 ▼")):
            row = ttk.Frame(box)
            row.pack(fill="x", padx=6, pady=2)
            ttk.Label(row, text=label, width=8).pack(side="left")
            bar = ttk.Progressbar(row, maximum=100)
            bar.pack(side="left", fill="x", expand=True, padx=4)
            value = ttk.Label(row, text="-", width=7)
            value.pack(side="left")
            self.bars[key] = (bar, value)

        tabs = ttk.Notebook(frame)
        tabs.pack(fill="both", expand=True, pady=6)
        self.text_ai = scrolledtext.ScrolledText(tabs, wrap="word", font=FONT)
        self.text_tech = scrolledtext.ScrolledText(tabs, wrap="word", font=FONT)
        self.text_gloss = scrolledtext.ScrolledText(tabs, wrap="word", font=FONT)
        self.text_gloss.insert("end", GLOSSARY)
        news_tab = ttk.Frame(tabs)
        self.news_list = tk.Listbox(news_tab, font=FONT)
        self.news_list.pack(fill="both", expand=True)
        self.news_list.bind("<Double-Button-1>", self.open_news)
        for widget, title in ((self.text_ai, "쉬운 요약·시나리오"), (self.text_tech, "차트 분석"),
                              (news_tab, "뉴스(더블클릭=열기)"), (self.text_gloss, "용어사전")):
            tabs.add(widget, text=title)

    # ---------------- 이벤트 ----------------
    def set_status(self, msg: str):
        self.after(0, lambda: self.status.config(text=msg))

    @staticmethod
    def set_text(widget, text: str):
        widget.config(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", text)

    def _load_stock_list(self):
        self.set_status("한국 종목 목록 불러오는 중... (처음 한 번만, 인터넷 필요)")
        self.searcher.load()
        if self.searcher.count:
            self.set_status(f"준비 완료! 한국 {self.searcher.count:,}개 종목 ({self.searcher.source}) - 예: 삼성, 하이닉스, 에코프로, 테슬라, AAPL")
        else:
            self.set_status("⚠ 한국 종목 목록 로딩 실패 (인터넷 확인) → 검색 시 네이버 검색으로 대신 시도해요")

    def on_search(self):
        self.set_status("검색 중...")

        def job():
            results = self.searcher.search(self.entry.get())
            self.after(0, lambda: self._show_search_results(results))
        threading.Thread(target=job, daemon=True).start()

    def _show_search_results(self, results):
        self.combo["values"] = [f"{s} | {n}" for s, n in results]
        if results:
            self.combo.current(0)
            self.on_select()
        else:
            self.set_status("검색 결과가 없어요. 인터넷 연결을 확인하거나 다른 이름으로 시도해 보세요.")

    def on_select(self):
        if not self.combo.get():
            return
        self.ticker, self.name = [s.strip() for s in self.combo.get().split("|", 1)]
        self.kr = is_korean(self.ticker)
        self.refresh_chart()
        threading.Thread(target=self._analyze, args=(self.ticker, self.name), daemon=True).start()

    def open_news(self, _event):
        sel = self.news_list.curselection()
        if sel:
            webbrowser.open(self.news[sel[0]].link)

    # ---------------- 실시간 차트 ----------------
    def refresh_chart(self, from_timer: bool = False):
        if not self.ticker:
            return
        ticker, name, kr = self.ticker, self.name, self.kr

        def job():
            try:
                period, interval = PERIODS[self.period.get()]
                df = get_prices(ticker, period, interval)
                self.after(0, lambda: self._draw_price(ticker, name, kr, df))
            except Exception as e:
                self.set_status(f"차트 오류: {e}")
        threading.Thread(target=job, daemon=True).start()
        if from_timer or not self._refresh_loop_started:
            self._refresh_loop_started = True
            self.after(REFRESH_MS, lambda: self.refresh_chart(from_timer=True))

    def _draw_price(self, ticker, name, kr, df):
        if ticker != self.ticker:
            return
        if df.empty:
            return self.set_status("가격 데이터가 없어요 (장이 닫혔거나 지원하지 않는 종목일 수 있어요)")
        draw_price_chart(self.fig_price, df, f"{name} ({ticker})", kr)
        self.canvas_price.draw_idle()

    # ---------------- 전체 분석 ----------------
    def _analyze(self, ticker: str, name: str):
        try:
            result = self.pipeline.run(
                ticker, name, on_status=self.set_status,
                on_partial=lambda news, tech: self.after(0, lambda: self._show_partial(ticker, news, tech)))
        except Exception as e:
            return self.set_status(f"분석 중 오류: {e}")
        if result and ticker == self.ticker:
            self.after(0, lambda: self._show_result(result))
            self.set_status("분석 완료 ✔ (차트는 30초마다 자동 갱신)")

    def _show_partial(self, ticker, news, tech_text):
        if ticker != self.ticker:
            return
        self.news = news
        self.news_list.delete(0, "end")
        for n in news:
            self.news_list.insert("end", f"[{n.date[5:16]}] {n.title}")
        self.set_text(self.text_tech, tech_text)

    def _show_result(self, r: AnalysisResult):
        for key, (bar, label) in self.bars.items():
            bar["value"] = r.probs[key]
            label.config(text=f"{r.probs[key]:.1f}%")
        self.verdict.config(text=verdict_text(r.probs))
        self.set_text(self.text_ai, ai_report_text(r.ai, r.mc_probs))
        draw_forecast_chart(self.fig_forecast, r.daily, r.paths, r.name)
        self.canvas_forecast.draw_idle()


if __name__ == "__main__":
    StockApp().mainloop()
