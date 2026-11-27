# -*- coding: utf-8 -*-
"""
02_model_backtest.py —— 因子组合(COMPOSITE) + ML 残差模型 的月度滚动回测
（对应原项目 xgboost_2.5.py / model_code_with_backtest_1m.py；这是 v3）

核心结构（与 v2 的"ML 只当一个因子"不同）：
  1. COMPOSITE：只由因子的组合优化得到 —— 方向判断（滚动多空收益 + 显著性 + 迟滞）
     → 均值-方差权重 → 逐日正交化 → COMPOSITE 分数。ML 不参与这一步。
  2. ML 残差：XGB 不预测收益，而是学
        标签 = 收益分位 − COMPOSITE 分位
     即"因子组合解释不了的那部分"。所以它必须提供增量信息，否则残差≈0、学不到东西。
  3. 最终打分 = COMPOSITE(分位) + λ · ML残差，λ 由**滚动验证**逐期选择
     （只用此刻之前、且已完全实现的验证期；网格 0~1，提升不足则取更小的 λ）。
  4. 样本外纪律：因子方向/权重、组合优化候选配置、λ、XGB 本身，全部只用过去数据；
     组合构建里的宽度/成本/截断/空头风控是事前设定的设计约定，不参与拟合。

输出（内容/格式与原项目一致）：
  backtest_output/period_records.csv、capital_curve.png/csv、nav_curve.csv、
  feature_importance.csv/png，以及相同格式的绩效评估打印
数据读取与原来一致（data_loader.load_and_merge_data：估值 parquet + 清洗行情 parquet，6 位代码内连接）。
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from data_loader import load_and_merge_data
from factors import Panel, compute_factors, cs_rank_pct
from factor_combine import (CombineConfig, build_composite, monthly_calendar,
                            build_period_return)

try:
    import xgboost as xgb
except ImportError:  # pragma: no cover
    xgb = None

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


# ==================== 基础工具 ====================
def _xs_ic(score, ret) -> float:
    """截面 RankIC（只对两边都非空的股票）。"""
    s = pd.Series(score).dropna()
    r = pd.Series(ret).reindex(s.index).dropna()
    s = s.reindex(r.index)
    if len(r) < 60 or s.nunique() < 2:
        return np.nan
    return float(s.corr(r, method="spearman"))


def build_training_set(panel, feats: dict, label: pd.DataFrame, pos: int,
                       horizon: int, lookback: int, step: int):
    """取 pos 之前、标签已完全实现的截面样本（每 step 天一个，降低重叠）。"""
    end = pos - horizon - 2
    start = max(0, end - lookback)
    if end <= start:
        return None, None, None
    names = list(feats.keys())
    Xs, ys = [], []
    for s in range(start, end, step):
        y = label.iloc[s]
        Xi = pd.DataFrame({k: feats[k].iloc[s] for k in names})
        m = y.notna() & Xi.notna().all(axis=1)
        if m.sum() < 80:
            continue
        Xs.append(Xi[m].values)
        ys.append(y[m].values)
    if not Xs:
        return None, None, None
    return np.vstack(Xs), np.concatenate(ys), panel.dates[end]


def predict_scores(model, feats: dict, pos: int) -> pd.Series:
    names = list(feats.keys())
    X = pd.DataFrame({k: feats[k].iloc[pos] for k in names}).dropna()
    if X.empty:
        return pd.Series(dtype=float)
    return pd.Series(model.predict(X.values), index=X.index)


# ==================== 1. COMPOSITE：候选配置的滚动择优 ====================
def build_candidates(panel, facs, cal, verbose: bool = True):
    """
    对 CANDIDATE_GRID 里每个配置，用 walk-forward 权重算 composite（日度），
    再按滚动验证（过去 VAL_WINDOW 期的 IC）逐期选出当期使用哪个配置。
    """
    periods = build_period_return(panel, cal)          # 行=调仓日，列=股票
    T = len(panel.dates)
    cands = []
    for cand in C.CANDIDATE_GRID:
        cfg = CombineConfig(**{**C.COMBINE, **cand})
        comp, w, dg = build_composite(facs, panel, cal, cfg, verbose=False,
                                      hist_calendar=cal, horizon="period")
        ics = []
        for i, p in enumerate(cal):
            if i >= len(periods):
                ics.append(np.nan)
                continue
            ics.append(_xs_ic(comp.iloc[p], periods.iloc[i]))
        cands.append(dict(comp=comp, w=w, dg=dg, ic=pd.Series(ics), params=cand))

    comp_sel = pd.DataFrame(np.nan, index=panel.dates, columns=panel.codes)
    weights_sel = pd.DataFrame(np.nan, index=[panel.dates[p] for p in cal],
                               columns=list(facs.keys()))
    diag_rows, sel_rows = [], []
    n_c = len(cands)
    for i, p in enumerate(cal):
        end = i - int(C.VAL_LAG)
        lo = max(0, end - C.VAL_WINDOW)
        chosen, val_ic = 0, np.nan
        if end - lo >= C.VAL_MIN:
            scores = np.array([cands[c]["ic"].iloc[lo:end].mean() for c in range(n_c)])
            if np.isfinite(scores).any():
                chosen = int(np.nanargmax(scores))
                val_ic = float(scores[chosen])
        p_next = cal[i + 1] if i + 1 < len(cal) else T
        comp_sel.iloc[slice(p, p_next)] = cands[chosen]["comp"].iloc[slice(p, p_next)].values
        w = cands[chosen]["w"]
        if panel.dates[p] in w.index:
            weights_sel.loc[panel.dates[p]] = w.loc[panel.dates[p]].values
        dg = cands[chosen]["dg"]
        if len(dg):
            row = dg[dg["date"] == panel.dates[p]]
            if len(row):
                rec = row.iloc[0].to_dict()
                rec["candidate"] = chosen
                rec["val_ic"] = val_ic
                diag_rows.append(rec)
        sel_rows.append({"date": panel.dates[p], "candidate": chosen,
                         "params": str(cands[chosen]["params"]), "val_ic": val_ic})

    sel_df = pd.DataFrame(sel_rows)
    if verbose:
        cnt = sel_df["candidate"].value_counts().sort_index().to_dict()
        print(f"[COMPOSITE] 候选配置 {n_c} 个，滚动验证窗口 {C.VAL_WINDOW} 期；"
              f"各候选被选用次数 {cnt}")
    return comp_sel, weights_sel, pd.DataFrame(diag_rows), sel_df, periods


# ==================== 2. ML 残差模型（walk-forward） ====================
def orth_to_base(df: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """
    逐日截面上把 df 对 base（这里是 COMPOSITE 分位）做线性回归取残差。
    目的：让残差模型"看不到" COMPOSITE 的线性成分，否则它只会学成 −COMPOSITE，
    表面 IC 很高、实际没有增量（见 README 里的对照实验）。
    """
    out = df.copy()
    vals = out.values.astype(float)
    bvals = base.reindex(columns=df.columns).values.astype(float)
    for t in range(vals.shape[0]):
        y, x = vals[t], bvals[t]
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 60:
            continue
        xv, yv = x[m], y[m]
        v = np.var(xv)
        if v <= 0:
            continue
        b = np.cov(xv, yv, ddof=0)[0, 1] / v
        a = yv.mean() - b * xv.mean()
        vals[t] = y - (a + b * x)
    return pd.DataFrame(vals, index=df.index, columns=df.columns)


def ml_residual(panel, facs, cal, comp_sel, comp_rank, verbose: bool = True):
    """
    标签 = 收益分位 − COMPOSITE 分位（都是当日截面分位，范围 [0,1]）。
    特征：锚因子的截面分位，**再对 COMPOSITE 分位正交化**（防止模型只会反推 COMPOSITE）。
    预测：同样对 COMPOSITE 正交化，并按截面标准差缩放（让 λ 有"相对权重"的含义）。
    每个调仓日只用"标签已完全实现"的过去样本训练，只预测当日截面。
    """
    if xgb is None:
        raise ImportError("需要 xgboost：pip install xgboost，或把 USE_ML_RESIDUAL 设为 False")
    feats_raw = {f: cs_rank_pct(facs[f]) for f in C.ANCHOR_FACTORS if f in facs}
    if verbose:
        print("[ML] 特征对 COMPOSITE 正交化 ...")
    feats = {k: orth_to_base(v, comp_rank) for k, v in feats_raw.items()}
    feat_names = list(feats.keys())

    fwd = panel.fwd_return(C.ML_LABEL_HORIZON)
    ret_rank = fwd.rank(axis=1, pct=True)
    label = ret_rank - comp_rank                    # 残差标签 ∈ [-1, 1]

    pred = pd.DataFrame(np.nan, index=panel.dates, columns=panel.codes)
    imps, meta = [], []
    for p in cal:
        X, y, end = build_training_set(panel, feats, label, p, C.ML_LABEL_HORIZON,
                                       C.TRAIN_LOOKBACK_DAYS, C.TRAIN_SAMPLE_STEP)
        if X is None or len(X) < 3000:
            continue
        model = xgb.XGBRegressor(**C.XGB_PARAMS)
        model.fit(X, y)
        s = predict_scores(model, feats, p)
        if len(s) == 0:
            continue
        pred.loc[panel.dates[p], s.index] = s.values
        imps.append({"rebalance_date": panel.dates[p],
                     **{f: v for f, v in zip(feat_names, model.feature_importances_)}})
        meta.append({"date": panel.dates[p], "train_cutoff": end, "n_train": len(X)})
    # 预测也要对 COMPOSITE 正交化（双保险），并缩放到与 comp_z 同量级
    pred = orth_to_base(pred, comp_rank)
    scale = (comp_rank.sub(0.5).mul(2.0)).std(axis=1)
    pred = pred.div(pred.std(axis=1).replace(0, np.nan), axis=0).mul(scale, axis=0)
    if verbose:
        n = pred.dropna(how="all").shape[0]
        print(f"[ML] walk-forward 残差模型：{n} 个月度截面，平均截面 "
              f"{int(pred.notna().sum(axis=1).max())} 只股票")
    return pred, pd.DataFrame(imps), pd.DataFrame(meta)


# ==================== 3. λ 的滚动验证 ====================
def select_lambda(panel, comp_sel, pred, cal, periods, verbose: bool = True):
    """
    对每个调仓期 i：在 λ ∈ LAMBDA_GRID 上，用过去 VAL_WINDOW 期（末端滞后 VAL_LAG）
    的验证 IC 选 λ；只有明显优于更小 λ 时才提高 λ（LAMBDA_TOL）。
    """
    comp_z = (cs_rank_pct(comp_sel) - 0.5) * 2.0     # [-1, 1]
    rows = []
    for i, p in enumerate(cal):
        end = i - int(C.VAL_LAG)
        lo = max(0, end - C.VAL_WINDOW)
        lam = 0.0
        ics_by_lam = {}
        if end - lo >= C.VAL_MIN and C.USE_ML_RESIDUAL:
            for lam_c in C.LAMBDA_GRID:
                ics = []
                for v in range(lo, end):
                    if v >= len(periods):
                        continue
                    pv = cal[v]
                    ml = pred.iloc[pv].reindex(comp_z.columns)
                    if ml.notna().sum() < 60:
                        continue
                    s = comp_z.iloc[pv] + lam_c * ml.fillna(0.0)
                    ics.append(_xs_ic(s, periods.iloc[v]))
                ics_by_lam[lam_c] = float(np.nanmean(ics)) if ics else np.nan
            best_ic = ics_by_lam.get(0.0, np.nan)
            for lam_c in C.LAMBDA_GRID:
                if lam_c == 0.0:
                    continue
                ic = ics_by_lam.get(lam_c, np.nan)
                if not np.isfinite(ic):
                    continue
                if (not np.isfinite(best_ic)) or (ic > best_ic + C.LAMBDA_TOL):
                    lam = lam_c
                    best_ic = ic
        row = {"date": panel.dates[p], "lambda": lam,
               "val_ic_base": ics_by_lam.get(0.0, np.nan)}
        row.update({f"val_ic_lam{k:.1f}": v for k, v in ics_by_lam.items()})
        rows.append(row)
    lam_df = pd.DataFrame(rows)
    if verbose:
        used = (lam_df["lambda"] > 0).sum()
        print(f"[λ] 滚动验证窗口 {C.VAL_WINDOW} 期：{int(used)}/{len(lam_df)} 期给 ML 残差权重，"
              f"平均 λ={lam_df['lambda'].mean():.2f}")
    return lam_df


# ==================== 4. 组合构建 ====================
def neutralize_size(score: pd.Series, lncap: pd.Series) -> pd.Series:
    df = pd.DataFrame({"s": score, "cap": lncap}).dropna()
    if len(df) < 60:
        return score
    A = np.column_stack([np.ones(len(df)), df["cap"].values])
    beta, *_ = np.linalg.lstsq(A, df["s"].values, rcond=None)
    return pd.Series(df["s"].values - A @ beta, index=df.index)


def leg_return(rets: pd.Series, names: list, clip: float = None) -> float:
    r = rets.reindex(names).dropna()
    if len(r) == 0:
        return np.nan
    if clip:
        r = r.clip(-clip, clip)
    return float(r.mean())


# ==================== 5. 回测主循环 ====================
def run_backtest(panel, facs, comp_sel, pred, lam_df, rebal, verbose: bool = True,
                 meta: pd.DataFrame = None):
    """
    最终打分 = COMPOSITE 分位 + λ · ML 残差预测；其余组合构建与 v2 一致。
    """
    dates = panel.dates
    meta_map = meta.set_index("date") if meta is not None and len(meta) else None
    lam_map = lam_df.set_index("date")["lambda"]
    comp_z = (cs_rank_pct(comp_sel) - 0.5) * 2.0

    records, diag_records = [], []
    prev_long, prev_short = set(), set()
    prev_score = None
    n_skip = 0

    for i, p in enumerate(rebal):
        cz = comp_z.iloc[p].dropna()
        if len(cz) < 60:
            n_skip += 1
            continue
        lam = float(lam_map.get(dates[p], 0.0))
        if C.USE_ML_RESIDUAL and lam > 0:
            ml = pred.iloc[p].reindex(cz.index).fillna(0.0)
            raw = cz + lam * ml
        else:
            ml = pd.Series(0.0, index=cz.index)
            raw = cz
        score = raw.rank(pct=True)
        if C.NEUTRALIZE_SIZE:
            score = neutralize_size(score, panel.lncap.iloc[p])
        if prev_score is not None and C.SMOOTH > 0:
            score = ((1 - C.SMOOTH) * score.rank(pct=True)
                     + C.SMOOTH * prev_score.reindex(score.index).fillna(0.5).rank(pct=True))
        prev_score = score

        tradable = panel.tradable.iloc[p]
        score = score[score.index.isin(tradable.index[tradable.values])]
        k = max(int(len(score) * C.TOP_FRAC), C.MIN_NAMES)
        srt = score.sort_values(ascending=False)
        longs = srt.index[:k].tolist()

        short_pool = srt
        if getattr(C, "SHORT_VOL_CUT", None) and "VOL_20" in facs:
            vol = facs["VOL_20"].iloc[p].reindex(score.index)
            cut = vol.quantile(C.SHORT_VOL_CUT)
            keep = set(vol[vol <= cut].dropna().index)
            short_pool = srt[srt.index.isin(keep)]
        shorts = short_pool.index[-k:].tolist()
        if len(longs) < C.MIN_NAMES or len(shorts) < C.MIN_NAMES:
            continue

        p_next = rebal[i + 1] if i + 1 < len(rebal) else None
        entry = p + 1
        exit_ = (p_next + 1) if p_next is not None else len(dates) - 1
        if exit_ >= len(dates):
            break
        rets = panel.O.iloc[exit_] / panel.O.iloc[entry] - 1.0

        long_ret = leg_return(rets, longs, C.CLIP_RET)
        short_ret = leg_return(rets, shorts, C.CLIP_RET)
        if np.isnan(long_ret) or np.isnan(short_ret):
            continue
        ls_ret = long_ret - short_ret
        bench = leg_return(rets, list(rets.dropna().index), C.CLIP_RET)
        ls_raw = leg_return(rets, longs, None) - leg_return(rets, shorts, None)

        cur_long, cur_short = set(longs), set(shorts)
        if not prev_long:
            tau_long = tau_short = 1.0
        else:
            tau_long = len(cur_long.symmetric_difference(prev_long)) / (2 * len(cur_long))
            tau_short = len(cur_short.symmetric_difference(prev_short)) / (2 * len(cur_short))
        prev_long, prev_short = cur_long, cur_short
        cost_long = 2 * C.TRADE_COST * tau_long
        cost_short = 2 * C.TRADE_COST * tau_short
        turnover = (tau_long + tau_short) / 2

        records.append({
            "rebalance_date": dates[p],
            "next_date": dates[p_next] if p_next is not None else dates[-1] + pd.Timedelta(days=1),
            "train_cutoff": (meta_map.loc[dates[p], "train_cutoff"]
                             if meta_map is not None and dates[p] in meta_map.index else pd.NaT),
            "n_train": (meta_map.loc[dates[p], "n_train"]
                        if meta_map is not None and dates[p] in meta_map.index else np.nan),
            "long_ret": long_ret, "short_ret": short_ret,
            "long_only_ret": long_ret, "long_short_ret": ls_ret,
            "long_only_ret_net": long_ret - cost_long,
            "long_short_ret_net": ls_ret - cost_long - cost_short,
            "turnover": turnover,
            "n_long": len(longs), "n_short": len(shorts),
            "long_stocks": ",".join(longs), "short_stocks": ",".join(shorts),
        })

        ic_slice = rets.reindex(cz.index).dropna()
        diag_records.append({
            "rebalance_date": dates[p],
            "ic_composite": _xs_ic(comp_z.iloc[p], ic_slice),
            "ic_ml": _xs_ic(ml, ic_slice),
            "ic_final": _xs_ic(raw, ic_slice),
            "lambda": lam,
            "n_cross": len(ic_slice),
            "tau_long": tau_long, "tau_short": tau_short,
            "benchmark_raw": bench, "ls_raw": ls_raw,
        })

        if verbose and ((i + 1) % 6 == 0 or i == 0 or i == len(rebal) - 1):
            print(f"  [{i+1}/{len(rebal)}] {dates[p].date()} -> "
                  f"{str(dates[p_next].date()) if p_next is not None else '末'} : "
                  f"多头 {long_ret:+.2%}, 空头 {short_ret:+.2%}, 多空 {ls_ret:+.2%}, "
                  f"λ={lam:.1f}, 换手 {turnover:.2%}")

    period_df = pd.DataFrame(records)
    diag_df = pd.DataFrame(diag_records)
    if not period_df.empty:
        period_df["benchmark_ret"] = diag_df["benchmark_raw"].values
        period_df["excess_ret"] = period_df["long_only_ret_net"] - period_df["benchmark_ret"]
    if verbose and n_skip:
        print(f"  [提示] {n_skip} 个调仓日因 composite 尚未就绪而跳过")
    return period_df, diag_df


# ==================== 6. 绩效评估（与原版一致） ====================
def evaluate_performance(period_df, ret_col, periods_per_year=12):
    rets = period_df[ret_col].dropna().values
    if len(rets) == 0:
        return {}
    nav = np.cumprod(1 + rets)
    total_return = nav[-1] - 1
    n_periods = len(rets)
    annual_return = (1 + total_return) ** (periods_per_year / n_periods) - 1
    peak = np.maximum.accumulate(nav)
    drawdown = (nav - peak) / peak
    max_drawdown = drawdown.min()
    mean_ret, std_ret = rets.mean(), rets.std()
    sharpe = (mean_ret / std_ret) * np.sqrt(periods_per_year) if std_ret > 0 else np.nan
    return {"总收益": total_return, "年化收益": annual_return, "最大回撤": max_drawdown,
            "夏普比率": sharpe, "胜率": (rets > 0).mean(),
            "平均换手率": period_df["turnover"].mean(), "调仓次数": n_periods}


def print_performance(name, perf):
    if not perf:
        print(f"\n===== {name} =====\n  无有效记录")
        return
    print(f"\n===== {name} =====")
    print(f"  总收益:     {perf['总收益']:.2%}")
    print(f"  年化收益:   {perf['年化收益']:.2%}")
    print(f"  最大回撤:   {perf['最大回撤']:.2%}")
    print(f"  夏普比率:   {perf['夏普比率']:.3f}")
    print(f"  胜率:       {perf['胜率']:.2%}")
    print(f"  平均换手率: {perf['平均换手率']:.2%}")
    print(f"  调仓次数:   {perf['调仓次数']}")


# ==================== 7. 图表（与原版一致） ====================
def plot_capital_curve(period_df, output_path):
    df = period_df.copy()
    df["capital_long"] = C.INITIAL_CAPITAL * (1 + df["long_only_ret_net"]).cumprod()
    df["capital_bench"] = C.INITIAL_CAPITAL * (1 + df["benchmark_ret"]).cumprod()
    df["capital_ls"] = C.INITIAL_CAPITAL * (1 + df["long_short_ret_net"].fillna(0)).cumprod()

    start_row = pd.DataFrame({
        "next_date": [df["rebalance_date"].iloc[0]],
        "capital_long": [C.INITIAL_CAPITAL],
        "capital_bench": [C.INITIAL_CAPITAL],
        "capital_ls": [C.INITIAL_CAPITAL],
    })
    plot_df = pd.concat([start_row, df[["next_date", "capital_long", "capital_bench", "capital_ls"]]],
                        ignore_index=True)
    plot_df = plot_df.rename(columns={"next_date": "date"}).sort_values("date").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(plot_df["date"], plot_df["capital_long"], marker="o", markersize=3,
            label="Long position", color="#1f77b4")
    ax.plot(plot_df["date"], plot_df["capital_bench"], marker="s", markersize=3,
            label="Market", color="#ff7f0e")
    ax.plot(plot_df["date"], plot_df["capital_ls"], marker="^", markersize=3,
            label="Long-short", color="#d62728")
    ax.axhline(C.INITIAL_CAPITAL, color="gray", linestyle="--", linewidth=0.8,
               label=f"Initial Capital {C.INITIAL_CAPITAL:.0f}")
    ax.set_title("Monthly Capital Curve", fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Capital")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"资金曲线图已保存至 {output_path}")
    csv_path = output_path.replace(".png", ".csv")
    plot_df.to_csv(csv_path, index=False)
    print(f"逐月资金量已保存至 {csv_path}")

    print(f"\n===== 每月资金变化（起点 {C.INITIAL_CAPITAL:.0f}） =====")
    print(f"{'日期':<12} {'多头资金':>10} {'基准资金':>10} {'多空资金':>10}")
    for _, row in plot_df.iterrows():
        print(f"{row['date'].date()!s:<12} "
              f"{row['capital_long']:>10.2f} "
              f"{row['capital_bench']:>10.2f} "
              f"{row['capital_ls']:>10.2f}")


def plot_feature_importance(output_dir):
    path = os.path.join(output_dir, "feature_importance.csv")
    if not os.path.exists(path):
        return
    imp_df = pd.read_csv(path, parse_dates=["rebalance_date"])
    factors = [c for c in imp_df.columns if c != "rebalance_date"]
    fig, ax = plt.subplots(figsize=(12, 6))
    for f in factors:
        ax.plot(imp_df["rebalance_date"], imp_df[f], marker="o", markersize=2,
                label=f, alpha=0.7)
    ax.set_title("Feature Importance Over Time")
    ax.set_xlabel("Rebalance Date")
    ax.set_ylabel("Importance")
    ax.legend(loc="best", fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "feature_importance.png"), dpi=150)
    plt.close()
    print(f"特征重要性时序图已保存至 {os.path.join(output_dir, 'feature_importance.png')}")


# ==================== 8. 主流程 ====================
def main():
    print("=" * 66)
    print("v3：COMPOSITE（因子组合优化） + ML 残差模型（λ 滚动验证）")
    print("=" * 66)
    OUT_DIR = C.MODEL_OUT_DIR
    os.makedirs(OUT_DIR, exist_ok=True)

    merged = load_and_merge_data(C.VAL_DIR, C.PRICE_DIR)
    panel = Panel(merged)
    print(f"[面板] {panel.shape[0]} 个交易日 x {panel.shape[1]} 只股票")
    print("[计算] 因子库 ...")
    facs = compute_factors(panel)
    print(f"[因子库] {len(facs)} 个因子")

    cal = monthly_calendar(panel, min_lookback=C.MIN_HISTORY)
    print("[计算] COMPOSITE（因子组合优化 + 候选配置滚动择优）...")
    comp_sel, weights_sel, diag_sel, sel_df, periods = build_candidates(panel, facs, cal)

    print("[计算] ML 残差模型（标签 = 收益分位 − COMPOSITE 分位）...")
    comp_rank = cs_rank_pct(comp_sel)
    pred, imp_df, ml_meta = ml_residual(panel, facs, cal, comp_sel, comp_rank)

    print("[计算] λ 的滚动验证 ...")
    lam_df = select_lambda(panel, comp_sel, pred, cal, periods)

    dates = panel.dates
    start_i = int(np.searchsorted(dates, dates[0] + pd.DateOffset(months=C.INITIAL_TRAIN_MONTHS)))
    rebal = [p for p in cal if p >= start_i and p + C.LABEL_HORIZON + 3 < len(dates)]
    print(f"  数据范围 {dates[0].date()} ~ {dates[-1].date()}，调仓 {len(rebal)} 次")

    weights_sel.to_csv(os.path.join(OUT_DIR, "factor_weights.csv"),
                       encoding="utf-8-sig", index_label="date")
    diag_sel.to_csv(os.path.join(OUT_DIR, "combine_diagnostics.csv"),
                    index=False, encoding="utf-8-sig")
    sel_df.to_csv(os.path.join(OUT_DIR, "candidate_selection.csv"),
                  index=False, encoding="utf-8-sig")
    lam_df.to_csv(os.path.join(OUT_DIR, "lambda_history.csv"),
                  index=False, encoding="utf-8-sig")
    if len(imp_df):
        imp_df.to_csv(os.path.join(OUT_DIR, "feature_importance.csv"),
                      index=False, encoding="utf-8-sig")
    if len(ml_meta):
        ml_meta.to_csv(os.path.join(OUT_DIR, "ml_walkforward.csv"),
                       index=False, encoding="utf-8-sig")

    print("\n===== 开始滚动回测 =====")
    period_df, score_diag = run_backtest(panel, facs, comp_sel, pred, lam_df, rebal,
                                         meta=ml_meta)
    if period_df.empty:
        print("回测没有产生任何持仓记录，退出")
        return

    cols = ["rebalance_date", "next_date", "train_cutoff", "n_train",
            "long_ret", "short_ret", "long_only_ret", "long_short_ret",
            "long_only_ret_net", "long_short_ret_net", "turnover",
            "n_long", "n_short", "long_stocks", "short_stocks",
            "benchmark_ret", "excess_ret"]
    period_df[cols].to_csv(os.path.join(OUT_DIR, "period_records.csv"), index=False)
    score_diag.to_csv(os.path.join(OUT_DIR, "score_diagnostics.csv"),
                      index=False, encoding="utf-8-sig")

    print("\n" + "=" * 50)
    print("绩效评估")
    print("=" * 50)
    print_performance("纯多头（扣成本）", evaluate_performance(period_df, "long_only_ret_net"))
    print_performance("基准（全市场等权）", evaluate_performance(period_df, "benchmark_ret"))
    print_performance("超额收益（多头 - 基准）", evaluate_performance(period_df, "excess_ret"))
    perf_ls = evaluate_performance(period_df, "long_short_ret_net")
    if perf_ls:
        print_performance("多空组合（扣成本）", perf_ls)

    print("\n" + "=" * 50)
    print("对照（不扣成本、逐股收益不截断）")
    print("=" * 50)
    ls_raw = score_diag["ls_raw"].dropna()
    print(f"  多空（毛收益，不截断）：均值 {ls_raw.mean():+.2%}/月，"
          f"年化夏普 {ls_raw.mean() / ls_raw.std() * np.sqrt(12):+.2f}，"
          f"胜率 {(ls_raw > 0).mean():.2%}")
    print(f"  IC：COMPOSITE {score_diag['ic_composite'].mean():+.3f}，"
          f"ML残差 {score_diag['ic_ml'].mean():+.3f}，最终 {score_diag['ic_final'].mean():+.3f}")
    print(f"  λ：平均 {score_diag['lambda'].mean():.2f}，"
          f"非零期数 {int((score_diag['lambda'] > 0).sum())}/{len(score_diag)}")

    print("\n" + "=" * 50)
    print("资金曲线")
    print("=" * 50)
    plot_capital_curve(period_df, os.path.join(OUT_DIR, "capital_curve.png"))

    period_df["nav_long"] = (1 + period_df["long_only_ret_net"]).cumprod()
    period_df["nav_bench"] = (1 + period_df["benchmark_ret"]).cumprod()
    period_df["nav_excess"] = (1 + period_df["excess_ret"]).cumprod()
    period_df[["rebalance_date", "next_date", "nav_long", "nav_bench", "nav_excess",
               "long_only_ret_net", "benchmark_ret", "excess_ret", "turnover"]].to_csv(
        os.path.join(OUT_DIR, "nav_curve.csv"), index=False)

    plot_feature_importance(OUT_DIR)
    print(f"\n详细结果已保存至 {OUT_DIR}/")


if __name__ == "__main__":
    main()
