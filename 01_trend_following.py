"""
趋势跟踪 - 双均线交叉策略 (Dual Moving Average Crossover)
=========================================================
核心逻辑：短期均线上穿长期均线 → 买入；下穿 → 卖出。

用法：
    python 01_trend_following.py

首次运行会自动下载数据，后续读取本地缓存。
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

# ── 中文字体设置 ──────────────────────────────────────
plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
# ─────────────────────────────────────────────────────

# ── 配置 ──────────────────────────────────────────────
CODE = "000300"        # 沪深300指数（可改成个股，如 "000858" 五粮液）
START_DATE = "20200101"
END_DATE = "20241231"

SHORT_WINDOW = 5       # 短期均线天数
LONG_WINDOW = 20       # 长期均线天数
INITIAL_CASH = 100000  # 初始资金

CACHE_DIR = Path("./data")
CACHE_DIR.mkdir(exist_ok=True)
# ─────────────────────────────────────────────────────


def fetch_data(code: str) -> pd.DataFrame:
    """从 akshare 获取日线数据，返回带 'Close' 列的 DataFrame。"""
    cache_file = CACHE_DIR / f"{code}.parquet"

    if cache_file.exists():
        df = pd.read_parquet(cache_file)
        print(f"✅ 从缓存读取: {cache_file}")
    else:
        import akshare as ak

        # akshare 的指数历史数据接口
        df = ak.stock_zh_index_daily(symbol=f"sh{code}")
        # 如果上面接口查不到，试试个股接口
        # df = ak.stock_zh_a_hist(symbol=code, period="daily",
        #                         start_date=START_DATE, end_date=END_DATE, adjust="qfq")

        df.to_parquet(cache_file)
        print(f"✅ 数据已缓存: {cache_file}")

    # 统一列名
    df.rename(
        columns={
            "date": "Date",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        },
        inplace=True,
    )
    df["Date"] = pd.to_datetime(df["Date"])
    df.sort_values("Date", inplace=True)

    # 按配置的日期范围截取
    start = pd.to_datetime(START_DATE)
    end = pd.to_datetime(END_DATE)
    df = df[(df["Date"] >= start) & (df["Date"] <= end)].copy()
    df.reset_index(drop=True, inplace=True)
    return df


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """添加技术指标：均线、信号、持仓。"""
    df = df.copy()

    # 均线
    df["MA_Short"] = df["Close"].rolling(window=SHORT_WINDOW).mean()
    df["MA_Long"] = df["Close"].rolling(window=LONG_WINDOW).mean()

    # 信号: 1=买入, -1=卖出, 0=持有
    df["Signal"] = 0
    df.loc[df["MA_Short"] > df["MA_Long"], "Signal"] = 1
    df.loc[df["MA_Short"] <= df["MA_Long"], "Signal"] = -1

    # 交易信号（变化点才交易）
    df["Position"] = df["Signal"].diff()

    return df


def backtest(df: pd.DataFrame):
    """回测：模拟资金曲线和交易记录。"""
    df = df.copy()

    cash = INITIAL_CASH
    shares = 0
    trades = []
    equity_curve = []

    for i in range(len(df)):
        price = df.loc[i, "Close"]
        signal = df.loc[i, "Position"]

        # 买入信号（金叉）
        if signal == 2:  # diff: 从 -1 → 1, diff=2
            shares = cash // price
            cash -= shares * price
            trades.append({"date": df.loc[i, "Date"], "type": "BUY", "price": price, "shares": shares})

        # 卖出信号（死叉）
        elif signal == -2:  # diff: 从 1 → -1, diff=-2
            cash += shares * price
            trades.append({"date": df.loc[i, "Date"], "type": "SELL", "price": price, "shares": shares})
            shares = 0

        # 记录每日总资产
        total_equity = cash + shares * price
        equity_curve.append(
            {"Date": df.loc[i, "Date"], "Equity": total_equity, "Holdings": shares * price, "Cash": cash}
        )

    # 平仓
    if shares > 0:
        last_price = df.iloc[-1]["Close"]
        cash += shares * last_price
        shares = 0

    equity_df = pd.DataFrame(equity_curve)
    result = pd.concat([df, equity_df[["Equity", "Holdings", "Cash"]]], axis=1)

    # 计算收益率
    result["Daily_Return"] = result["Equity"].pct_change()
    result["Strategy_Return"] = (result["Equity"] / INITIAL_CASH - 1) * 100
    result["Buy_Hold_Return"] = (result["Close"] / result.iloc[0]["Close"] - 1) * 100

    total_return = (cash / INITIAL_CASH - 1) * 100
    n_years = (df.iloc[-1]["Date"] - df.iloc[0]["Date"]).days / 365.25
    annual_return = ((cash / INITIAL_CASH) ** (1 / n_years) - 1) * 100

    print(f"\n{'='*40}")
    print(f"  策略总收益率:  {total_return:+.2f}%")
    print(f"  年化收益率:    {annual_return:+.2f}%")
    print(f"  交易次数:      {len(trades)} 次")
    print(f"{'='*40}\n")

    return result, trades


def plot_results(df: pd.DataFrame, trades: list):
    """三图：价格与均线、资金曲线、收益率对比。"""
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(f"双均线回测 ({SHORT_WINDOW}/{LONG_WINDOW}) — {CODE}", fontsize=14)

    # ── 图1：价格与均线 ──
    ax1 = axes[0]
    ax1.plot(df["Date"], df["Close"], label="Close", color="gray", alpha=0.5, linewidth=1)
    ax1.plot(df["Date"], df["MA_Short"], label=f"MA{SHORT_WINDOW}", color="blue", linewidth=1)
    ax1.plot(df["Date"], df["MA_Long"], label=f"MA{LONG_WINDOW}", color="red", linewidth=1)

    # 标记买卖点
    for t in trades:
        color = "green" if t["type"] == "BUY" else "red"
        marker = "^" if t["type"] == "BUY" else "v"
        ax1.scatter(t["date"], t["price"], color=color, marker=marker, s=100, zorder=5)

    ax1.set_ylabel("Price")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.3)

    # ── 图2：资金曲线 ──
    ax2 = axes[1]
    ax2.fill_between(df["Date"], df["Equity"], INITIAL_CASH, where=(df["Equity"] >= INITIAL_CASH),
                      color="green", alpha=0.3, label="Profit")
    ax2.fill_between(df["Date"], df["Equity"], INITIAL_CASH, where=(df["Equity"] < INITIAL_CASH),
                      color="red", alpha=0.3, label="Loss")
    ax2.plot(df["Date"], df["Equity"], color="black", linewidth=1.5)
    ax2.axhline(y=INITIAL_CASH, color="gray", linestyle="--", alpha=0.5)
    ax2.set_ylabel("Equity (¥)")
    ax2.legend(loc="upper left")
    ax2.grid(alpha=0.3)

    # ── 图3：策略 vs 买入持有 ──
    ax3 = axes[2]
    ax3.plot(df["Date"], df["Strategy_Return"], label="Strategy", color="blue", linewidth=1.5)
    ax3.plot(df["Date"], df["Buy_Hold_Return"], label="Buy & Hold", color="orange",
             linewidth=1, linestyle="--")
    ax3.axhline(y=0, color="gray", linestyle="--", alpha=0.3)
    ax3.set_ylabel("Return (%)")
    ax3.set_xlabel("Date")
    ax3.legend(loc="upper left")
    ax3.grid(alpha=0.3)

    # 日期格式
    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))

    plt.tight_layout()
    plt.savefig(f"backtest_{CODE}_{SHORT_WINDOW}_{LONG_WINDOW}.png", dpi=150)
    print(f"📊 图表已保存: backtest_{CODE}_{SHORT_WINDOW}_{LONG_WINDOW}.png")
    # plt.show()  # 取消注释可在桌面环境显示


if __name__ == "__main__":
    # 1. 获取数据
    df = fetch_data(CODE)

    # 2. 计算指标
    df = add_technical_indicators(df)

    # 3. 回测
    result_df, trades = backtest(df)

    # 4. 可视化
    plot_results(result_df, trades)
