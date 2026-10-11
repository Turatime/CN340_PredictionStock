"""
task4_trading/visualization/visualize.py (CNN)
  plot_equity_curves : มูลค่าพอร์ต (เริ่ม 100,000 บาท) ของแต่ละกลยุทธ์ตลอด Test 3 fold (2024-2026) หลังหักต้นทุน
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_equity_curves(daily, names, ticker, path, capital=100_000):
    d = pd.to_datetime(daily["Date"])
    fig, ax = plt.subplots(figsize=(13, 5.5))
    for n in names:
        eq = capital * (1 + daily[f"net_{n}"] / 100).cumprod()
        style = {"color": "black", "lw": 1.8} if n == "Buy & Hold" else {"lw": 1.1}
        ax.plot(d, eq, label=f"{n} ({(eq.iloc[-1] / capital - 1) * 100:+.1f}%)", **style)
    ax.axhline(capital, color="black", lw=0.6)
    top = ax.get_ylim()[1]
    for f, g in daily.groupby("Fold"):
        start = pd.to_datetime(g["Date"]).min()
        ax.axvline(start, color="gray", lw=0.6, ls=":")
        ax.text(start, top, f" Fold {f}", va="top", fontsize=8, color="gray")
    ax.set_ylabel("Portfolio value (THB)")
    ax.set_title(f"{ticker} Task 4 CNN signals: equity after commission + half-tick (task4_trading cost rules), out-of-sample 2024-2026")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
