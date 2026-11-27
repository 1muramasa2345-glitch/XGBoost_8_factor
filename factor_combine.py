# -*- coding: utf-8 -*-
"""
factor_combine.py —— 因子组合优化（对应原项目缺失的第 2、3 个问题）

三个核心模块：

A. 因子方向（符号）稳定化  —— 解决“因子正负反转”
   - 滚动窗口内用 RankIC 估计方向；
   - t 值、IC 符号一致性（same-sign ratio）双阈值过滤，不显著的因子权重置 0（宁缺勿乱）；
   - 迟滞（hysteresis）：方向改变必须有更强的证据（|t| >= strong_tstat）才翻转，
     否则沿用上期方向，避免因子方向月度来回跳。

B. 因子权重优化（组合优化）—— 解决“完全没有做因子组合优化”
   - 用滚动窗口内各因子的**日度多空收益**估计协方差 Σ（Ledoit-Wolf 式收缩）；
   - 用滚动窗口的 IC 均值 μ 作为因子预期收益；
   - 求解 max_w  w'μ / sqrt(w'Σw)  s.t. w >= 0, Σw = 1, w_i <= max_weight
     （解析解 w ∝ (Σ+λI)^-1 μ，再做非负/上限投影与归一化），并与 ICIR 权重做收缩混合；
   - 相关性高的冗余因子会被 Σ^-1 自动降权，等价于做了“因子层面的组合优化”。

C. 正交化（可选）
   - 对入选因子做逐日 Gram-Schmidt（按 |t| 从大到小），消除共线性；
   - composite = Σ w_i * 正交化后的 rank-z 分数。

所有统计量只使用 rebalance 日**之前**的数据，因子打分使用当日截面值，无未来信息。
"""

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from factors import cs_rank_pct, cs_winsorize


# ==================== 统计工具 ====================

def _row_rank_ic(x: np.ndarray, y_rank: np.ndarray, y_valid: np.ndarray) -> np.ndarray:
    """逐行（逐日）RankIC，x/y 形状一致，NaN 自动成对剔除。"""
    n = x.shape[0]
    out = np.full(n, np.nan)
    for t in range(n):
        r = x[t]
        ok = np.isfinite(r) & y_valid[t]
        if ok.sum() < 30:
            continue
        rr = rankdata(r[ok])
        yy = y_rank[t][ok]
        rr = rr - rr.mean()
        yy = yy - yy.mean()
        den = np.sqrt((rr ** 2).sum() * (yy ** 2).sum())
        if den > 0:
            out[t] = float((rr * yy).sum() / den)
    return out


def rank_ic_frame(factor_mats: dict, fwd: pd.DataFrame) -> pd.DataFrame:
    """全部因子的日度 RankIC（T x K）。"""
    y_valid = np.isfinite(fwd.values)
    # 先把前瞻收益按日转成秩，省掉重复排序
    y_rank = np.full(fwd.shape, np.nan)
    for t in range(fwd.shape[0]):
        ok = y_valid[t]
        if ok.sum() >= 30:
            y_rank[t, ok] = rankdata(fwd.values[t, ok])
    cols = {}
    for name, mat in factor_mats.items():
        cols[name] = _row_rank_ic(mat.values.astype(float), y_rank, y_valid)
    return pd.DataFrame(cols, index=fwd.index)


def quintile_spread_frame(factor_mats: dict, fwd: pd.DataFrame,
                          q: float = 0.2) -> pd.DataFrame:
    """全部因子的日度多空收益（多头=因子值最高的 q 组，空头=最低的 q 组，等权）。"""
    F = fwd.values
    cols = {}
    for name, mat in factor_mats.items():
        X = mat.values.astype(float)
        rets = np.full(len(F), np.nan)
        for t in range(len(F)):
            x = X[t]
            ok = np.isfinite(x) & np.isfinite(F[t])
            if ok.sum() < 30:
                continue
            idx = np.where(ok)[0]
            order = idx[np.argsort(x[ok])]
            k = max(int(len(order) * q), 5)
            rets[t] = F[t, order[-k:]].mean() - F[t, order[:k]].mean()
        cols[name] = rets
    return pd.DataFrame(cols, index=fwd.index)


def period_ic_frame(factor_mats: dict, period_ret: pd.DataFrame) -> pd.DataFrame:
    """
    与调仓周期一致的截面 RankIC：
      period_ret 的第 j 行 = 第 j 个调仓期（调仓日 T 的因子值 -> 本期持有收益）
    返回行=调仓期、列=因子 的 RankIC。
    """
    y_valid = np.isfinite(period_ret.values)
    y_rank = np.full(period_ret.shape, np.nan)
    for t in range(period_ret.shape[0]):
        ok = y_valid[t]
        if ok.sum() >= 30:
            y_rank[t, ok] = rankdata(period_ret.values[t, ok])
    cols = {name: _row_rank_ic(mat.reindex(period_ret.index).values.astype(float), y_rank, y_valid)
            for name, mat in factor_mats.items()}
    return pd.DataFrame(cols, index=period_ret.index)


def period_spread_frame(factor_mats: dict, period_ret: pd.DataFrame,
                        q: float = 0.2) -> pd.DataFrame:
    """与调仓周期一致的多空收益（每期一个观测），用于估计因子协方差。"""
    F = period_ret.values
    cols = {}
    for name, mat in factor_mats.items():
        X = mat.reindex(period_ret.index).values.astype(float)
        rets = np.full(len(F), np.nan)
        for t in range(len(F)):
            x = X[t]
            ok = np.isfinite(x) & np.isfinite(F[t])
            if ok.sum() < 30:
                continue
            idx = np.where(ok)[0]
            order = idx[np.argsort(x[ok])]
            k = max(int(len(order) * q), 5)
            rets[t] = F[t, order[-k:]].mean() - F[t, order[:k]].mean()
        cols[name] = rets
    return pd.DataFrame(cols, index=period_ret.index)


# ==================== 方向稳定化 + 权重优化 ====================

class CombineConfig:
    def __init__(self,
                 ic_window: int = 252,        # 估计窗口（交易日）
                 ic_min_periods: int = 120,
                 method: str = "max_ir",      # equal / icir / max_ir
                 sign_mode: str = "hysteresis",  # raw / filter / hysteresis
                 min_tstat: float = 0.8,      # 方向显著性下限
                 strong_tstat: float = 2.0,   # 翻转所需的更强证据（迟滞）
                 consistency_thr: float = 0.55,
                 max_weight: float = 0.25,
                 max_factors: int = 20,
                 icir_threshold: float = 0.3,
                 stat_source: str = "ic",       # ic / spread：用 RankIC 还是因子多空收益估计方向与权重
                 weight_lag: int = 1,           # 权重只用"严格早于成交时点"已实现的调仓期
                 member_ir_threshold: float = 0.10,   # 分层法：族内单因子的 IR 门槛
                 family_ir_threshold: float = 0.15,   # 分层法：族间 IR 门槛
                 max_families: int = 5,               # 分层法：最多保留几个族
                 family_max_weight: float = 0.35,     # 分层法：单族权重上限
                 cov_shrink: float = 0.5,
                 weight_shrink: float = 0.4,  # max_ir 权重向 ICIR 权重收缩的比例
                 orthogonalize: bool = True,
                 min_coverage: int = 30):
        self.ic_window = ic_window
        self.ic_min_periods = ic_min_periods
        self.method = method
        self.sign_mode = sign_mode
        self.min_tstat = min_tstat
        self.strong_tstat = strong_tstat
        self.consistency_thr = consistency_thr
        self.max_weight = max_weight
        self.max_factors = max_factors
        self.icir_threshold = icir_threshold
        self.stat_source = stat_source
        self.weight_lag = weight_lag
        self.member_ir_threshold = member_ir_threshold
        self.family_ir_threshold = family_ir_threshold
        self.max_families = max_families
        self.family_max_weight = family_max_weight
        self.cov_shrink = cov_shrink
        self.weight_shrink = weight_shrink
        self.orthogonalize = orthogonalize
        self.min_coverage = min_coverage


def _sign_and_tstat(ic_win: pd.DataFrame):
    """窗口内 IC 统计：均值、t 值、符号一致性。"""
    n = ic_win.notna().sum()
    mu = ic_win.mean()
    sd = ic_win.std().replace(0, np.nan)
    t = mu / (sd / np.sqrt(n.clip(lower=1)))
    pos_ratio = (ic_win > 0).sum() / n.clip(lower=1)
    consistency = np.maximum(pos_ratio, 1 - pos_ratio)
    return mu, sd, t, consistency


def _solve_max_ir(mu: np.ndarray, cov: np.ndarray, shrink: float,
                  max_weight: float) -> np.ndarray:
    """解析解 w ∝ (Σ+λI)^-1 μ，再投影到 {w>=0, w<=max_weight} 并归一。"""
    lam = shrink * np.trace(cov) / max(len(mu), 1)
    S = (1 - shrink) * cov + np.diag(np.full(len(mu), lam + 1e-8))
    try:
        w = np.linalg.solve(S, mu)
    except np.linalg.LinAlgError:
        w = mu.copy()
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    w = np.clip(w, 0.0, None)
    if w.sum() <= 1e-12:
        w = np.clip(mu, 0.0, None)
    if w.sum() <= 1e-12:
        w = np.ones_like(mu)
    w = w / w.sum()
    w = np.clip(w, 0.0, max_weight)
    return w / w.sum()


def compute_weights_at(ic_hist: pd.DataFrame, ret_hist: pd.DataFrame,
                       pos: int, cfg: CombineConfig,
                       prev_sign: dict) -> tuple:
    """
    用 [pos-ic_window, pos) 的数据估计因子方向与权重。
    ic_hist / ret_hist: 全样本的日度 IC、多空收益（行=交易日）。
    """
    lo = max(0, pos - cfg.ic_window)
    if pos - lo < cfg.ic_min_periods:
        lo = max(0, pos - cfg.ic_min_periods)
    ic_win = ic_hist.iloc[lo:pos]
    ret_win = ret_hist.iloc[lo:pos]
    need = max(min(cfg.ic_min_periods, cfg.ic_window), 5)
    if len(ic_win) < need:
        return None

    # 方向与权重既可以用 RankIC 估计，也可以直接用因子的多空收益估计。
    # stat_source="spread" 时，方向就是"过去这段因子多空是否赚钱"，与真正交易的东西一致。
    stat_win = ret_win if cfg.stat_source == "spread" else ic_win
    mu, sd, t, cons = _sign_and_tstat(stat_win)

    # ---- A. 方向：过滤 + 迟滞 ----
    sign = pd.Series(0.0, index=mu.index)
    for f in mu.index:
        m, tt, c = mu[f], t[f], cons[f]
        if not np.isfinite(m) or not np.isfinite(tt):
            continue
        if cfg.sign_mode == "raw":
            sign[f] = np.sign(m)
            continue
        if abs(tt) < cfg.min_tstat or c < cfg.consistency_thr:
            continue                                   # 不显著 -> 不用
        s = np.sign(m)
        prev = prev_sign.get(f)
        if cfg.sign_mode == "hysteresis" and prev is not None and prev != 0 and s != prev:
            if abs(tt) < cfg.strong_tstat:
                s = prev                               # 证据不够强 -> 沿用旧方向
        sign[f] = s

    usable = sign[sign != 0].index
    if len(usable) == 0:
        return None
    mu_s = mu[usable].copy()
    # 只在符号为正的因子上做多头组合：把方向翻到同侧
    mu_pos = (mu_s.abs()).fillna(0.0)

    # ---- B. 权重 ----
    if cfg.method == "equal" or len(usable) == 1:
        w = pd.Series(1.0 / len(usable), index=usable)
    else:
        icir = (mu_s.abs() / sd[usable].replace(0, np.nan)).fillna(0.0)
        w_icir = icir / icir.sum() if icir.sum() > 0 else pd.Series(1.0 / len(usable), index=usable)
        if cfg.method == "icir":
            w = w_icir
        elif cfg.method == "icir_threshold":
            # 只保留“扣掉噪声后仍有正信息”的因子，权重与超额 ICIR 成正比：
            # 这是集中化的组合优化——弱因子权重为 0，强因子获得大部分权重。
            excess = (icir - cfg.icir_threshold).clip(lower=0.0)
            if excess.sum() <= 1e-9:
                best = icir.idxmax()
                excess = pd.Series(0.0, index=usable)
                excess[best] = 1.0
            w = excess / excess.sum()
        else:
            cov = ret_win[usable].cov().fillna(0.0).values
            w_raw = _solve_max_ir(mu_pos.values, cov, cfg.cov_shrink, cfg.max_weight)
            w = pd.Series((1 - cfg.weight_shrink) * w_raw + cfg.weight_shrink * w_icir.values,
                          index=usable)
        w = w.clip(lower=0)
        if w.sum() <= 0:
            w = pd.Series(1.0 / len(usable), index=usable)
        w = w / w.sum()
        # 只保留最强的若干因子，其余置 0
        if len(w) > cfg.max_factors:
            keep = w.sort_values(ascending=False).head(cfg.max_factors).index
            w = w.where(w.index.isin(keep), 0.0)
            w = w / w.sum()
        # 单因子权重上限
        for _ in range(20):
            over = w > cfg.max_weight
            if not over.any():
                break
            excess = (w[over] - cfg.max_weight).sum()
            w[over] = cfg.max_weight
            rest = ~over & (w > 0)
            if rest.sum() == 0:
                break
            w[rest] = w[rest] + excess * w[rest] / w[rest].sum()
        w = w / w.sum()

    signed = w * sign[usable]        # 带方向的权重（直接乘在原始因子 rank-z 上）
    return signed, {"ic_mean": mu, "tstat": t, "consistency": cons, "sign": sign}


def _gram_schmidt_orthogonalize(z: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    """
    逐日 Gram-Schmidt：按 |weight| 从大到小，把每个因子对已入选因子回归取残差。
    返回正交化后的因子矩阵（同形状）。
    """
    order = weights.abs().sort_values(ascending=False).index.tolist()
    used = []
    out = pd.DataFrame(index=z.index, columns=z.columns, dtype=float)
    Z = z.values.astype(float)
    for f in order:
        x = Z[:, z.columns.get_loc(f)].copy()
        ok = np.isfinite(x)
        if ok.sum() < 30:
            continue
        resid = x.copy()
        if used:
            A = np.column_stack([Z[:, z.columns.get_loc(u)] for u in used])
            good = ok & np.isfinite(A).all(axis=1)
            if good.sum() > A.shape[1] + 10:
                beta, *_ = np.linalg.lstsq(A[good], x[good], rcond=None)
                resid[good] = x[good] - A[good] @ beta
        out[f] = resid
        used.append(f)
    return out


def monthly_calendar(panel, min_lookback: int = 130) -> list:
    """从数据起点开始、每月第一个交易日构成的“调仓日历”（用于估计因子权重）。"""
    cal, seen = [], set()
    for i, d in enumerate(panel.dates):
        if i < min_lookback:
            continue
        if (d.year, d.month) not in seen:
            seen.add((d.year, d.month))
            cal.append(i)
    return cal


def build_period_return(panel, rebal_positions: list) -> pd.DataFrame:
    """
    与调仓期一致的持有期收益矩阵：第 j 行 = 用第 j 个调仓日的因子值，
    从 T+1 开盘持有到下一个调仓日 T+1 开盘的收益。最后一行没有下一期，丢弃。
    """
    rows, idx = [], []
    for j in range(len(rebal_positions) - 1):
        p, p_next = rebal_positions[j], rebal_positions[j + 1]
        if p + 1 >= len(panel.dates) or p_next + 1 >= len(panel.dates):
            continue
        rows.append(panel.O.iloc[p_next + 1] / panel.O.iloc[p + 1] - 1.0)
        idx.append(panel.dates[p])
    return pd.DataFrame(rows, index=pd.Index(idx))


# ==================== 分层（族 → 因子）权重 ====================

FAMILY_ORDER = ["VAL", "SZ", "LIQ", "MOM", "REV", "VOL", "VP", "TEC", "MKT"]


def family_of(name: str) -> str:
    fam = name.split("_")[0]
    return fam if fam in FAMILY_ORDER else "OTH"


def _stats_matrix(hist: pd.DataFrame, cfg: CombineConfig):
    """
    对每个调仓期 t，只用"严格早于 t 且已完全实现"的窗口数据，算每个因子的
    mean / std / t 值 / 符号一致性。返回四个 (T x K) ndarray。
    """
    T, K = hist.shape
    mu = np.full((T, K), np.nan)
    sd = np.full((T, K), np.nan)
    tst = np.full((T, K), np.nan)
    cons = np.full((T, K), np.nan)
    lag = max(int(cfg.weight_lag), 0)
    for i in range(T):
        end = i - lag
        lo = max(0, end - cfg.ic_window)
        if end - lo < cfg.ic_min_periods:
            lo = max(0, end - cfg.ic_min_periods)
        if end - lo < max(min(cfg.ic_min_periods, cfg.ic_window), 5):
            continue
        w = hist.iloc[lo:end]
        n = w.notna().sum()
        mu[i] = w.mean().values
        sd[i] = w.std().values
        tst[i] = (mu[i] / (sd[i] / np.sqrt(n.clip(lower=1).values)))
        pos = (w > 0).sum().values / n.clip(lower=1).values
        cons[i] = np.maximum(pos, 1 - pos)
    return mu, sd, tst, cons


def _sign_matrix(mu, tst, cons, cfg: CombineConfig) -> np.ndarray:
    """逐期方向（显著性过滤 + 迟滞），只依赖当期及更早的统计量。"""
    T, K = mu.shape
    S = np.zeros((T, K))
    prev = np.zeros(K)
    for i in range(T):
        ok = (np.isfinite(mu[i]) & np.isfinite(tst[i])
              & (np.abs(tst[i]) >= cfg.min_tstat)
              & (cons[i] >= cfg.consistency_thr))
        s = np.where(ok, np.sign(mu[i]), 0.0)
        flip = ok & (prev != 0) & (s != prev) & (np.abs(tst[i]) < cfg.strong_tstat)
        s = np.where(flip, prev, s)
        S[i] = s
        prev = np.where(ok, s, prev)
    return S


def _hierarchical_weights(ic_hist: pd.DataFrame, ret_hist: pd.DataFrame,
                          factor_names: list, cfg: CombineConfig):
    """
    分层组合优化：
      1) 族内：每个因子按"过去窗口的因子多空收益"定方向、按 IR 门槛给权重，
         加权平均成"族分数"（族内多因子平均，能显著降低单因子的噪声/赢家诅咒）；
      2) 族间：用各族分数的历史多空收益再定一次方向与权重（同样的显著性/迟滞规则），
         最多保留 max_families 个族；
      3) 最终因子权重 = 族权重 × 族内权重。
    返回 (CW: T x K DataFrame, FW: T x F DataFrame, family_diag: DataFrame)。
    """
    if cfg.stat_source != "spread":
        raise ValueError("hierarchical 目前只支持 stat_source='spread'")
    S = ret_hist[factor_names].values.astype(float)      # T x K 因子多空收益
    mu, sd, tst, cons = _stats_matrix(ret_hist[factor_names], cfg)
    sign = _sign_matrix(mu, tst, cons, cfg)

    # ---- 族内权重（含方向）----
    ir = np.abs(mu) / np.where(sd > 0, sd, np.nan)
    excess = np.clip(ir - cfg.member_ir_threshold, 0.0, None)
    excess = np.where(sign != 0, excess, 0.0)
    excess = np.nan_to_num(excess, nan=0.0)
    fams = [family_of(n) for n in factor_names]
    fam_idx = {f: [k for k, ff in enumerate(fams) if ff == f] for f in FAMILY_ORDER}
    W = np.zeros_like(excess)                            # 族内归一化后的带方向权重
    for f, idx in fam_idx.items():
        if not idx:
            continue
        e = excess[:, idx]
        tot = e.sum(axis=1)
        W[:, idx] = np.where(tot[:, None] > 0,
                             e / np.where(tot[:, None] > 0, tot[:, None], 1.0) * sign[:, idx],
                             0.0)

    # ---- 族分数收益：第 t 期用第 t-1 期的族内权重 ----
    T = len(S)
    fam_spread = np.full((T, len(FAMILY_ORDER)), np.nan)
    for t in range(1, T):
        wprev = W[t - 1]
        for fi, f in enumerate(FAMILY_ORDER):
            idx = fam_idx[f]
            if not idx:
                continue
            w = wprev[idx]
            denom = np.abs(w).sum()
            if denom <= 1e-9:
                continue
            fam_spread[t, fi] = float(np.nansum(w * S[t, idx]) / denom)
    fam_df = pd.DataFrame(fam_spread, index=ret_hist.index, columns=FAMILY_ORDER)

    # ---- 族间权重 ----
    fmu, fsd, ftst, fcons = _stats_matrix(fam_df, cfg)
    fsign = _sign_matrix(fmu, ftst, fcons, cfg)
    fir = np.abs(fmu) / np.where(fsd > 0, fsd, np.nan)
    fex = np.clip(fir - cfg.family_ir_threshold, 0.0, None)
    fex = np.nan_to_num(fex, nan=0.0) * np.where(fsign != 0, 1.0, 0.0)
    FW = np.zeros_like(fex)
    for t in range(T):
        e = fex[t]
        valid = e > 0
        if not valid.any():
            continue
        if valid.sum() > cfg.max_families:
            keep = np.argsort(-e)[:cfg.max_families]
            e = np.where(np.isin(np.arange(len(e)), keep), e, 0.0)
        e = e / e.sum()
        e = np.clip(e, 0.0, cfg.family_max_weight)
        FW[t] = e / e.sum() if e.sum() > 0 else e
    FW = FW * np.where(fsign != 0, 1.0, 0.0)

    # ---- 合并：因子权重 = 族权重 × 族内权重 ----
    CW = np.zeros_like(W)
    for fi, f in enumerate(FAMILY_ORDER):
        idx = fam_idx[f]
        if not idx:
            continue
        CW[:, idx] = W[:, idx] * FW[:, [fi]]

    cw_df = pd.DataFrame(CW, index=ret_hist.index, columns=factor_names)
    fw_df = pd.DataFrame(FW, index=ret_hist.index, columns=FAMILY_ORDER)
    fam_diag = pd.DataFrame({
        "date": ret_hist.index,
        "n_factors": (np.abs(CW) > 0).sum(axis=1),
        "n_families": (FW != 0).sum(axis=1),
        "max_weight": np.abs(CW).max(axis=1),
        "expected": np.nansum(FW * fmu, axis=1),
    })
    return cw_df, fw_df, fam_diag


def build_composite(factor_mats: dict, panel, rebal_positions: list,
                    cfg: CombineConfig, verbose: bool = True,
                    ic_hist: pd.DataFrame = None, ret_hist: pd.DataFrame = None,
                    horizon: str = "period", hist_calendar: list = None):
    """
    输出：
      comp_daily: 日度 composite 分数宽表（当期权重作用于当期所有交易日）
      weights_df: 每次调仓日的带方向权重（index=date, columns=factor）
      diag_df   : 每次调仓日的方向/IC/t 值诊断

    horizon="period" 时，IC / 因子收益 / 协方差都按**真实调仓周期**计算，
    与持仓期一致（原项目从未做过这一步）；"daily" 则用日频统计。
    hist_calendar 是用于估计权重的调仓日历（默认从数据起点按月），
    它比实际交易区间更早，从而保证第一次调仓就有足够的历史观测。
    """
    if horizon == "period":
        if hist_calendar is None:
            hist_calendar = monthly_calendar(panel)
        period_ret = build_period_return(panel, hist_calendar)
        if ic_hist is None or ret_hist is None:
            ic_hist = period_ic_frame(factor_mats, period_ret)
            ret_hist = period_spread_frame(factor_mats, period_ret)
        cal_index = {p: i for i, p in enumerate(hist_calendar)}
    else:
        period_ret = None
        if ic_hist is None or ret_hist is None:
            fwd1 = panel.fwd_return(1)
            ic_hist = rank_ic_frame(factor_mats, fwd1)
            ret_hist = quintile_spread_frame(factor_mats, fwd1)
        cal_index = None

    names = list(factor_mats.keys())
    weights_df = pd.DataFrame(index=[panel.dates[p] for p in rebal_positions],
                              columns=names, dtype=float)
    diag_rows = []
    prev_sign = {}

    if cfg.method == "hierarchical":
        # 分层：族内先把同族因子平均成"族分数"，再在族之间做一次方向+权重优化
        cw_df, fw_df, fam_diag = _hierarchical_weights(ic_hist, ret_hist, names, cfg)
        fam_map = fam_diag.set_index("date")
        for p in rebal_positions:
            if horizon == "period":
                pos_hist = cal_index.get(p)
                if pos_hist is None:
                    continue
            else:
                pos_hist = p
            dt = panel.dates[p]
            t = pos_hist - cfg.weight_lag
            if t is None or t <= 0 or t >= len(cw_df.index):
                continue
            row = cw_df.iloc[t]
            row = row[row != 0]
            if len(row) == 0:
                diag_rows.append({"date": dt, "status": "no_significant_factor",
                                  "n_factors": 0, "n_families": 0,
                                  "max_weight": 0.0, "expected": np.nan})
                continue
            weights_df.loc[dt, row.index] = row.values
            diag_row = fam_map.iloc[t] if t < len(fam_map) else None
            diag_rows.append({
                "date": dt, "status": "ok",
                "n_factors": int((row != 0).sum()),
                "n_families": int(diag_row["n_families"]) if diag_row is not None else np.nan,
                "max_weight": float(row.abs().max()),
                "expected": float(diag_row["expected"]) if diag_row is not None else np.nan,
            })
            if verbose:
                print(f"  [组合] {dt.date()} 入选 {int((row != 0).sum())} 个因子 / "
                      f"{int(diag_row['n_families']) if diag_row is not None else 0} 个族")
        diag_df = pd.DataFrame(diag_rows)
    else:
        for j, p in enumerate(rebal_positions):
            if horizon == "period":
                pos_hist = cal_index.get(p)
                if pos_hist is None:
                    continue
            else:
                pos_hist = p
            # 只用"严格早于本次成交时点"已经实现的调仓期（weight_lag=1），避免用当天开盘价信息定权重
            pos_hist = pos_hist - cfg.weight_lag
            if pos_hist <= 0:
                continue
            res = compute_weights_at(ic_hist, ret_hist, pos_hist, cfg, prev_sign)
            dt = panel.dates[p]
            if res is None:
                weights_df.loc[dt] = 0.0
                diag_rows.append({"date": dt, "status": "no_significant_factor"})
                continue
            signed, stats = res
            for f in signed.index:
                if signed[f] != 0:
                    prev_sign[f] = np.sign(signed[f])
            weights_df.loc[dt, signed.index] = signed.values
            expected = float((signed * stats["ic_mean"][signed.index]).sum())
            diag_rows.append({"date": dt, "status": "ok",
                              "n_factors": int((signed != 0).sum()),
                              "max_weight": float(signed.abs().max()),
                              "expected": expected})
            if verbose:
                unit = "组合多空预期" if cfg.stat_source == "spread" else "组合 IC 预期"
                print(f"  [组合] {dt.date()} 入选 {int((signed != 0).sum())} 个因子，"
                      f"{unit} {expected:+.4f}")
        diag_df = pd.DataFrame(diag_rows)

    # ---- 打分：每个调仓日的权重作用到"该日到下一调仓日"的所有交易日 ----
    rank_z = {k: (cs_rank_pct(v) - 0.5) for k, v in factor_mats.items()}
    comp_daily = pd.DataFrame(np.nan, index=panel.dates, columns=panel.codes)
    wd = weights_df.fillna(0.0)
    for i, p in enumerate(rebal_positions):
        dt = panel.dates[p]
        p_next = rebal_positions[i + 1] if i + 1 < len(rebal_positions) else len(panel.dates)
        w = wd.loc[dt]
        w = w[w != 0]
        if len(w) == 0:
            continue
        # 注意：w 是“带方向”的权重，归一化必须用绝对值之和（不能用来和，否则正负抵消会翻转分数）
        wn = w / w.abs().sum()
        # 正交化（用当期权重排序）
        if cfg.orthogonalize and len(w) > 1:
            z = pd.DataFrame({f: rank_z[f].iloc[p] for f in w.index})
            z_orth = _gram_schmidt_orthogonalize(z, wn)
            comp = sum(wn[f] * z_orth[f].fillna(0.0) for f in z_orth.columns)
        else:
            comp = sum(wn[f] * rank_z[f].iloc[p].fillna(0.0) for f in w.index)

        # 按股票可用因子覆盖率加权，避免缺失因子把分数拉向 0
        cover = sum(abs(wn[f]) * rank_z[f].iloc[p].notna().astype(float) for f in w.index)
        comp = comp / cover.clip(lower=0.3)
        comp_daily.iloc[p:p_next] = np.repeat(comp.values[None, :], p_next - p, axis=0)

    return comp_daily, weights_df, diag_df
