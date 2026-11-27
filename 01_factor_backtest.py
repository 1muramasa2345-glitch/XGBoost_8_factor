# -*- coding: utf-8 -*-
"""
01_factor_backtest.py —— 滚动窗口因子回测（对应原项目 23_roll_window_factor_backtest.py）

与"原版"一致的部分（输出格式不变）：
  - 输出文件：rolling_6M.csv、rolling_12M.csv、summary_6M.csv、summary_12M.csv
              heatmap_{rankic_mean,rankicir,ls_cum_ret}_{6,12}M.png
              ls_window_<factor>_{6,12}M.png
  - 每个窗口的指标定义：窗口内 RankIC 均值、RankICIR、十分组多空累计收益
  - 半年 / 一年滚动窗口的划分方式

与"原版"不同的部分：
  - 因子库换成本版自建的 147 个因子（9 大族，见 README 第 1 节），
    本地缺估值目录时其中 4 个纯估值因子不可用，实际参与统计 143 个
  - 多空收益用「T+1 开盘买入」的真实可交易口径（panel.fwd_return(1)）
  - IC 与多空方向一致性检查：原版因子方向固定为"高因子值做多"，而库里约一半因子
    的 IC 稳定为负，固定方向会让多空反向。这里额外输出方向诊断
    （factor_sign_stability.csv）与方向热力图。
  - 新增 factor_weights.csv / factor_weights.png：组合优化给出的带方向权重
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from data_loader import load_and_merge_data
from factors import Panel, compute_factors
from factor_combine import (CombineConfig, build_composite, monthly_calendar,
                            rank_ic_frame, quintile_spread_frame)

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = C.FACTOR_OUT_DIR


# ==================== 窗口划分 ====================
def build_windows(dates, window_months: int) -> list:
    """返回 [(window_name, start_date, end_date), ...]，与原项目一致。"""
    dates = pd.Series(sorted(pd.to_datetime(dates)))
    start = pd.Timestamp(dates.iloc[0])
    end = pd.Timestamp(dates.iloc[-1])
    windows, current = [], start
    while current < end:
        nxt = current + pd.DateOffset(months=window_months)
        if nxt > end:
            nxt = end + pd.Timedelta(days=1)
        cur_str, nxt_str = current.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")
        win = dates[(dates >= cur_str) & (dates < nxt_str)]
        if len(win):
            ws, we = win.iloc[0], win.iloc[-1]
            name = f"{pd.Timestamp(ws).strftime('%Y-%m')}_{pd.Timestamp(we).strftime('%Y-%m')}"
            windows.append((name, ws, we))
        current = nxt
    return windows


# ==================== 窗口指标 ====================
def window_metrics(ic: pd.DataFrame, ls: pd.DataFrame, start, end) -> pd.DataFrame:
    """对每个因子，计算 [start, end] 内的 RankIC 均值、ICIR、多空累计收益。"""
    m = (ic.index >= start) & (ic.index <= end)
    ic_w = ic.loc[m]
    ls_w = ls.loc[m]
    rec = pd.DataFrame({
        "rankic_mean": ic_w.mean(),
        "rankicir": ic_w.mean() / ic_w.std().replace(0, np.nan),
        "ls_cum_ret": (1.0 + ls_w).prod() - 1.0,
        "ls_mean": ls_w.mean(),
        "n_days": ic_w.notna().sum(),
    })
    return rec


def run_rolling(ic: pd.DataFrame, ls: pd.DataFrame, dates, window_months: int):
    windows = build_windows(dates, window_months)
    print(f"\n[窗口] {window_months} 个月，共 {len(windows)} 个窗口")
    for name, s, e in windows:
        print(f"  {name}: {pd.Timestamp(s).date()} ~ {pd.Timestamp(e).date()}")

    records = []
    for f in ic.columns:
        for name, s, e in windows:
            r = window_metrics(ic[[f]], ls[[f]], s, e).iloc[0]
            records.append(dict(factor=f, window=name,
                                window_start=pd.Timestamp(s).strftime("%Y-%m-%d"),
                                window_end=pd.Timestamp(e).strftime("%Y-%m-%d"),
                                rankic_mean=r["rankic_mean"], rankicir=r["rankicir"],
                                ls_cum_ret=r["ls_cum_ret"]))
    return pd.DataFrame(records)


# ==================== 方向诊断 ====================
def trailing_sign(ic: pd.Series, window: int = 252, min_periods: int = 120,
                  min_t: float = 0.8, strong_t: float = 2.0) -> pd.Series:
    """滚动 IC 方向（带显著性过滤 + 迟滞），只用历史数据。"""
    mu = ic.rolling(window, min_periods=min_periods).mean()
    sd = ic.rolling(window, min_periods=min_periods).std()
    n = ic.rolling(window, min_periods=min_periods).count()
    t = mu / (sd / np.sqrt(n.clip(lower=1)))
    out = np.zeros(len(ic))
    prev = 0
    for i in range(len(ic)):
        if not np.isfinite(t.iloc[i]) or abs(t.iloc[i]) < min_t:
            out[i] = 0.0
            continue
        cur = float(np.sign(mu.iloc[i]))
        if prev != 0 and cur != prev and abs(t.iloc[i]) < strong_t:
            cur = prev
        out[i] = cur
        prev = cur
    return pd.Series(out, index=ic.index)


def factor_sign_stability(ic: pd.DataFrame, ls: pd.DataFrame,
                          result: pd.DataFrame, window_months: int) -> pd.DataFrame:
    rows = []
    for f in ic.columns:
        sgn = trailing_sign(ic[f])
        ic_adj = (ic[f] * sgn).dropna()
        ls_adj = (ls[f] * sgn).dropna()
        sub = result[result["factor"] == f].sort_values("window_start")
        ws = np.sign(sub["rankic_mean"].fillna(0).values)
        ws = ws[ws != 0]
        flips = int((np.diff(ws) != 0).sum()) if len(ws) > 1 else 0
        flip_rate = flips / max(len(ws) - 1, 1)
        pos_ratio = float((sub["rankic_mean"] > 0).mean())
        rows.append(dict(
            factor=f,
            n_windows=int(sub["window"].nunique()),
            window_sign_flip=flips,
            window_flip_rate=flip_rate,
            dominant_sign_ratio=max(pos_ratio, 1 - pos_ratio),
            ic_mean_fixed=float(ic[f].mean()),
            icir_fixed=float(ic[f].mean() / ic[f].std() * np.sqrt(252)) if ic[f].std() > 0 else np.nan,
            ic_mean_adj=float(ic_adj.mean()) if len(ic_adj) else np.nan,
            icir_adj=float(ic_adj.mean() / ic_adj.std() * np.sqrt(252)) if len(ic_adj) and ic_adj.std() > 0 else np.nan,
            ls_sharpe_fixed=float(ls[f].mean() / ls[f].std() * np.sqrt(252)) if ls[f].std() > 0 else np.nan,
            ls_sharpe_adj=float(ls_adj.mean() / ls_adj.std() * np.sqrt(252)) if len(ls_adj) and ls_adj.std() > 0 else np.nan,
            n_no_trade_days=int((sgn == 0).sum()),
        ))
    return pd.DataFrame(rows).sort_values("icir_adj", ascending=False)


# ==================== 绘图 ====================
def plot_factor_heatmap(result_df, metric, window_months, output_dir):
    pivot = result_df.pivot(index="factor", columns="window", values=metric)
    pivot = pivot.reindex(pivot.mean(axis=1).sort_values(ascending=False).index)
    fig, ax = plt.subplots(figsize=(max(12, len(pivot.columns) * 1.2),
                                    max(8, len(pivot) * 0.35)))
    vmax = np.nanmax(np.abs(pivot.values))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_title(f"因子 × 窗口 {metric} 热力图（{window_months}M 窗口）")
    plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, f"heatmap_{metric}_{window_months}M.png"), dpi=130)
    plt.close(fig)
    print(f"  [图] heatmap_{metric}_{window_months}M.png")


def plot_ls_curve(result_df, factor, window_months, output_dir):
    sub = result_df[result_df["factor"] == factor].sort_values("window_start")
    if len(sub) == 0:
        return
    fig, ax = plt.subplots(figsize=(max(10, len(sub) * 1.2), 5))
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in sub["ls_cum_ret"]]
    ax.bar(range(len(sub)), sub["ls_cum_ret"].values, color=colors)
    ax.set_xticks(range(len(sub)))
    ax.set_xticklabels(sub["window"].values, rotation=45, ha="right", fontsize=8)
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_title(f"{factor} 各窗口多空累计收益（{window_months}M）")
    ax.set_ylabel("累计收益")
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, f"ls_window_{factor}_{window_months}M.png"), dpi=120)
    plt.close(fig)


def plot_sign_heatmap(result_df, window_months, output_dir):
    """窗口 RankIC 符号热力图：红色=正 IC，蓝色=负 IC（一眼看出方向反转）。"""
    pivot = result_df.pivot(index="factor", columns="window", values="rankic_mean")
    pivot = pivot.reindex(pivot.mean(axis=1).sort_values(ascending=False).index)
    fig, ax = plt.subplots(figsize=(max(12, len(pivot.columns) * 1.2),
                                    max(8, len(pivot) * 0.35)))
    im = ax.imshow(np.sign(pivot.values), aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_title(f"因子 × 窗口 RankIC 方向（红=正/蓝=负，{window_months}M）")
    plt.colorbar(im, ax=ax, shrink=0.8, ticks=[-1, 0, 1])
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, f"heatmap_sign_{window_months}M.png"), dpi=130)
    plt.close(fig)
    print(f"  [图] heatmap_sign_{window_months}M.png")


def plot_weights(weights: pd.DataFrame, output_dir):
    """组合优化后的因子权重时序（堆叠面积图）。"""
    w = weights.dropna(how="all").fillna(0.0)
    if w.empty:
        return
    top = w.abs().mean().sort_values(ascending=False).head(12).index
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.stackplot(w.index, [w[c].values for c in top], labels=list(top), alpha=0.9)
    ax.set_title("因子组合优化：带方向权重时序（Top12）")
    ax.set_ylabel("权重")
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "factor_weights.png"), dpi=140)
    plt.close(fig)
    print("  [图] factor_weights.png")


# ==================== 主流程 ====================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 66)
    print("滚动窗口因子回测（44 因子 + COMPOSITE）")
    print("=" * 66)

    merged = load_and_merge_data(C.VAL_DIR, C.PRICE_DIR)
    panel = Panel(merged)
    print(f"[面板] {panel.shape[0]} 个交易日 x {panel.shape[1]} 只股票")

    print("[计算] 44 个因子 ...")
    facs = compute_factors(panel)

    # ---------- 组合优化后的 composite（权重与诊断单独输出，供 02 使用） ----------
    print("[计算] 因子组合优化（方向稳定化 + ICIR 门槛 + 正交化） ...")
    cal = monthly_calendar(panel, min_lookback=C.MIN_HISTORY)
    cfg = CombineConfig(**C.COMBINE)
    comp, weights, diag = build_composite(facs, panel, cal, cfg, verbose=True,
                                          hist_calendar=cal, horizon="period")
    print(f"[组合] 每次调仓使用因子数均值 {diag['n_factors'].mean():.1f}")

    # ---------- 日度 IC / 多空 ----------
    print("[计算] 日度 RankIC 与十分组多空收益 ...")
    fwd1 = panel.fwd_return(1)
    ic = rank_ic_frame(facs, fwd1)
    ls = quintile_spread_frame(facs, fwd1, q=0.1)

    # 缺字段导致整列为 NaN 的因子（例如没有估值目录时的 SP_TTM 等）直接跳过
    valid = [f for f in ic.columns if ic[f].notna().any()]
    skipped = [f for f in ic.columns if f not in valid]
    if skipped:
        print(f"[跳过] 以下因子整列为空（缺字段），不参与统计：{skipped}")
    ic, ls = ic[valid], ls[valid]

    # 保存权重与方向诊断（新增）
    weights.to_csv(os.path.join(OUT_DIR, "factor_weights.csv"), encoding="utf-8-sig",
                   index_label="date")
    diag.to_csv(os.path.join(OUT_DIR, "combine_diagnostics.csv"), index=False,
                encoding="utf-8-sig")
    plot_weights(weights, OUT_DIR)

    for months in C.WINDOWS if hasattr(C, "WINDOWS") else [6, 12]:
        print("\n" + "=" * 66)
        print(f"{months} 个月窗口")
        print("=" * 66)
        result = run_rolling(ic, ls, panel.dates, months)
        result.to_csv(os.path.join(OUT_DIR, f"rolling_{months}M.csv"),
                      index=False, encoding="utf-8-sig")

        summary = result.groupby("factor").agg(
            rankic_mean=("rankic_mean", "mean"),
            rankicir_mean=("rankicir", "mean"),
            ls_cum_mean=("ls_cum_ret", "mean"),
            rankic_std_across_windows=("rankic_mean", "std"),
            n_windows=("window", "count"),
        ).sort_values("rankicir_mean", ascending=False)
        summary.to_csv(os.path.join(OUT_DIR, f"summary_{months}M.csv"),
                       encoding="utf-8-sig")
        print(f"\n[{months}M 汇总]")
        print(summary.to_string())

        stab = factor_sign_stability(ic, ls, result, months)
        stab.to_csv(os.path.join(OUT_DIR, f"factor_sign_stability_{months}M.csv"),
                    index=False, encoding="utf-8-sig")
        print(f"\n[方向稳定性 {months}M] 窗口方向翻转次数 Top 10（越大越说明原来“符号会反转”）:")
        print(stab.sort_values("window_flip_rate", ascending=False)
              .head(10)[["factor", "n_windows", "window_sign_flip", "window_flip_rate",
                         "dominant_sign_ratio", "icir_fixed", "icir_adj", "ls_sharpe_adj"]]
              .round(3).to_string(index=False))
        print(f"[方向稳定性 {months}M] 全体因子：固定方向 ICIR 均值 {stab['icir_fixed'].mean():.3f}"
              f" -> 方向自适应 ICIR 均值 {stab['icir_adj'].mean():.3f}")

        # 图
        print("\n[绘图]")
        for metric in ["rankic_mean", "rankicir", "ls_cum_ret"]:
            plot_factor_heatmap(result, metric, months, OUT_DIR)
        plot_sign_heatmap(result, months, OUT_DIR)
        for factor in ic.columns:
            plot_ls_curve(result, factor, months, OUT_DIR)

    print(f"\n[输出] 全部结果已保存至 {os.path.abspath(OUT_DIR)}")


if __name__ == "__main__":
    main()
