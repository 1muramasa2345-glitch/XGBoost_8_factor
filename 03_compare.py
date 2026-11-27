# -*- coding: utf-8 -*-
"""
03_compare.py —— 原版结果 vs 本版结果的对比报告

读取：
  原版：../backtest_output_xgb8_12m/period_records.csv
        ../backtest_output_xgb10/period_records.csv       （两版原代码的输出）
  本版：backtest_output/period_records.csv
输出：
  comparison/comparison_summary.csv   （各版本绩效指标）
  comparison/comparison.png           （多头/基准/多空 净值曲线对比）
  comparison/comparison.txt           （同样的表格文本版）
"""

import os
import sys
import importlib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import config as C

mb = importlib.import_module("02_model_backtest")

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = "comparison"


def load_records(path):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, parse_dates=["rebalance_date"])
    return df if len(df) else None


def metrics(df):
    """用与原版一致的 evaluate_performance 计算四组指标。"""
    res = {}
    for name, col in [("纯多头", "long_only_ret_net"), ("基准", "benchmark_ret"),
                      ("超额", "excess_ret"), ("多空", "long_short_ret_net")]:
        perf = mb.evaluate_performance(df, col)
        if perf:
            res[name] = perf
    return res


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    sources = [
        ("原版-A（8因子/12M训练）", os.path.join(ROOT, "backtest_output_xgb8_12m", "period_records.csv")),
        ("原版-B（10因子）", os.path.join(ROOT, "backtest_output_xgb10", "period_records.csv")),
        ("v2（ML 当因子）", os.path.join(ROOT, "项目_v2", C.MODEL_OUT_DIR, "period_records.csv")),
        ("v3（本版）", os.path.join(HERE, C.MODEL_OUT_DIR, "period_records.csv")),
    ]

    frames = {}
    for tag, path in sources:
        df = load_records(path)
        if df is None:
            print(f"[跳过] 未找到 {path}")
            continue
        df["ym"] = df["rebalance_date"].dt.to_period("M")
        frames[tag] = df

    if not frames:
        print("没有可对比的结果")
        return

    def build_row(tag, df):
        m = metrics(df)
        return dict(
            版本=tag,
            区间=f"{df['rebalance_date'].min().date()} ~ {df['rebalance_date'].max().date()}",
            多头年化=m["纯多头"]["年化收益"], 多头夏普=m["纯多头"]["夏普比率"],
            基准年化=m["基准"]["年化收益"],
            超额年化=m["超额"]["年化收益"], 超额夏普=m["超额"]["夏普比率"],
            多空年化=m["多空"]["年化收益"], 多空夏普=m["多空"]["夏普比率"],
            多空胜率=m["多空"]["胜率"], 平均换手=m["多空"]["平均换手率"],
            调仓次数=m["多空"]["调仓次数"],
        )

    summary = pd.DataFrame([build_row(t, df) for t, df in frames.items()])
    summary.to_csv(os.path.join(OUT_DIR, "comparison_summary.csv"),
                   index=False, encoding="utf-8-sig")

    # ---- 对齐区间（只取各版本都存在的月份），避免区间不同造成误读 ----
    common = None
    for df in frames.values():
        s = set(df["ym"])
        common = s if common is None else (common & s)
    aligned = pd.DataFrame([build_row(t, df[df["ym"].isin(common)])
                            for t, df in frames.items()])
    aligned.to_csv(os.path.join(OUT_DIR, "comparison_aligned.csv"),
                   index=False, encoding="utf-8-sig")

    curves = {}
    for tag, df in frames.items():
        curves[tag] = (df["rebalance_date"],
                       (1 + df["long_only_ret_net"].fillna(0)).cumprod(),
                       (1 + df["benchmark_ret"].fillna(0)).cumprod(),
                       (1 + df["long_short_ret_net"].fillna(0)).cumprod())

    # 文本表
    def render(df, title):
        out = ["=" * 96, title, "=" * 96, ""]
        for _, r in df.iterrows():
            out.append(f"【{r['版本']}】{r['区间']}  调仓 {r['调仓次数']} 次")
            out.append(f"   多头：年化 {r['多头年化']:+.2%}，夏普 {r['多头夏普']:+.2f}"
                       f" | 基准年化 {r['基准年化']:+.2%}")
            out.append(f"   超额：年化 {r['超额年化']:+.2%}，夏普 {r['超额夏普']:+.2f}")
            out.append(f"   多空：年化 {r['多空年化']:+.2%}，夏普 {r['多空夏普']:+.2f}，"
                       f"胜率 {r['多空胜率']:.2%}，平均换手 {r['平均换手']:.2%}")
            out.append("")
        return "\n".join(out)

    text = render(summary, "原版 / v2 / v3 绩效对比（各自全区间）")
    text += "\n" + render(aligned, "原版 / v2 / v3 绩效对比（对齐到共同月份，避免区间差异）")
    print(text)
    with open(os.path.join(OUT_DIR, "comparison.txt"), "w", encoding="utf-8") as f:
        f.write(text)

    # 图：左=多头 vs 基准，右=多空
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    colors = ["#8c8c8c", "#1f77b4", "#7f7f7f", "#d62728"]
    for (tag, (d, nav_l, nav_b, nav_ls)), c in zip(curves.items(), colors):
        is_main = tag.startswith("v3")
        axes[0].plot(d, nav_l, label=f"{tag} - 多头", color=c, lw=2.0 if is_main else 1.1,
                     ls="-" if is_main else "--")
        axes[1].plot(d, nav_ls, label=f"{tag} - 多空", color=c, lw=2.0 if is_main else 1.1,
                     ls="-" if is_main else "--")
    if curves:
        first = next(iter(curves.values()))
        axes[0].plot(first[0], first[2], label="基准（等权，原版）", color="black",
                     lw=1.0, ls=":", alpha=0.8)
    axes[0].set_title("多头净值对比")
    axes[1].set_title("多空净值对比")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="best")
    fig.autofmt_xdate()
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "comparison.png"), dpi=150)
    plt.close(fig)
    print(f"\n[输出] {os.path.abspath(OUT_DIR)}/comparison_summary.csv, comparison.png, comparison.txt")


if __name__ == "__main__":
    main()
