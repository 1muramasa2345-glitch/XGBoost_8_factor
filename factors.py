# -*- coding: utf-8 -*-
"""
factors.py —— 自建因子库（约 150 个因子，8 大族）

为什么重新设计因子库：原项目的 44 个因子大多是"教科书常见因子"，其中相当一部分
（换手率、规模、波动率的水平值）互相高度共线，对 2021-2026 这段 A 股真实强势的风格
（小市值/微盘、低流动性、短期反转、低波、红利/价值、盈利质量、量价形态）刻画不足。
本库按"这几年在 A 股实际有效的方向"做了扩展。数据只有行情 + PE/PB，因此：

  * 价值：EP/BP/SP/CFP、隐含 ROE（pb/pe = E/B）、估值历史分位、估值变化（重估）、
          估值结构（PE/PB 背离）、估值-规模交互。
  * 规模/流动性：市值、成交额、换手率的水平/比值/波动/偏度、Amihud 非流动性及其期限结构。
  * 动量：20~250 日、skip-recent、动量加速度、趋势 R²/斜率/效率、距 60/250 日高低点距离、
          残差（beta 调整）动量、特质动量、量价加权动量。
  * 反转：1/2/5/10/20/60 日、隔夜/日内、skip 1 日、过度反应（5 日 vs 20 日）。
  * 波动/风险：多周期波动、上下行半方差、偏度/峰度、Parkinson/Garman-Klass、市场 beta、
          上下行 beta、特质波动/特质偏度、VaR/CVaR、彩票比率、单日最大/最小收益。
  * 量价/资金流：价量相关、价格-成交量弹性、上涨放量/下跌缩量、OBV 斜率/背离、MFI、
          VWAP 偏离、量能趋势、换手加速度、换手加权收益、量能冲击、CLV、跳空频率。
  * 技术/形态：RSI、MACD、布林位置/带宽、均线距离/交叉/斜率、唐奇安位置、
          上下影线、实体占比、振幅、涨跌停/大涨大跌天数占比、高低点结构、收盘位置。
  * 市场相对：上下行捕获、beta 结构变化、与市场相关性变化、特质收益。

注意：本库刻意**不保留**"截面相对化"类的冗余因子（例如"动量 - 截面中位数"）。
因为组合优化是在截面上做 Rank 加权，任何逐日的单调变换（减中位数、取 log、z-score）
都不改变排序，属于完全重复的因子——这类冗余只会占用组合优化的名额。

每个因子最后统一做**截面缩尾**（1%/99%）。因子方向不在这里假设，由 factor_combine.py
用滚动窗口的因子多空收益来定（见 README 第 3 节）。
"""

import numpy as np
import pandas as pd

# ==================== 面板 ====================

class Panel:
    """把合并长表转成 {date} x {code_6} 的宽表面板。"""

    def __init__(self, merged: pd.DataFrame):
        m = merged.copy()
        m["date"] = pd.to_datetime(m["date"])
        m = m.drop_duplicates(subset=["date", "code_6"], keep="last")
        self.dates = pd.Index(sorted(m["date"].unique()))
        self.codes = pd.Index(sorted(m["code_6"].unique()))

        def piv(col):
            if col not in m.columns:
                return pd.DataFrame(np.nan, index=self.dates, columns=self.codes)
            return (m.pivot(index="date", columns="code_6", values=col)
                    .reindex(index=self.dates, columns=self.codes)
                    .astype(float))

        self.O = piv("open")
        self.H = piv("high")
        self.L = piv("low")
        self.C = piv("close")
        self.V = piv("volume")
        self.A = piv("amount")
        self.turn = piv("turn")
        self.pct = piv("pctChg") / 100.0
        self.pe = piv("pe_ratio")
        self.pb = piv("pb_ratio")
        self.ps = piv("ps_ratio")
        self.pcf = piv("pcf_ratio")
        self.pe_lyr = piv("pe_ratio_lyr")
        self.cap = piv("market_cap")
        self.float_cap = piv("circulating_market_cap")
        self.turnover_ratio = piv("turnover_ratio")
        if "isST" in m.columns:
            self.is_st = piv("isST").fillna(0) > 0
        else:
            self.is_st = pd.DataFrame(False, index=self.dates, columns=self.codes)

        self.r = self.C / self.C.shift(1) - 1.0
        self.r_pct = self.pct.fillna(self.r)
        self.tradable = (self.V.fillna(0) > 0) & (~self.is_st)
        self.lncap = np.log(self.cap.clip(lower=1))
        self.lnfloatcap = np.log(self.float_cap.clip(lower=1))

    @property
    def shape(self):
        return (len(self.dates), len(self.codes))

    def fwd_return(self, horizon: int = 1) -> pd.DataFrame:
        """T+1 开盘买入、持有 horizon 个交易日、T+1+horizon 开盘卖出的收益。"""
        return self.O.shift(-1 - horizon) / self.O.shift(-1) - 1.0


# ==================== 截面工具 ====================

def cs_winsorize(df: pd.DataFrame, lo: float = 0.01, hi: float = 0.99) -> pd.DataFrame:
    """
    逐行（逐日截面）缩尾。用"排序 + 取分位位置"实现，比 np.nanquantile 快两个数量级
    （nanquantile 的 axis=1 内部是 apply_along_axis，155 个因子要跑几分钟）。
    """
    if df.empty:
        return df
    x = df.values.astype(float)
    n = np.isfinite(x).sum(axis=1)
    order = np.sort(x, axis=1)                      # NaN 排在最后
    rows = np.arange(x.shape[0])
    lo_i = np.floor((n - 1) * lo).astype(int)
    hi_i = np.ceil((n - 1) * hi).astype(int)
    ok = n > 0
    ql = np.full(x.shape[0], np.nan)
    qh = np.full(x.shape[0], np.nan)
    ql[ok] = order[rows[ok], np.clip(lo_i[ok], 0, x.shape[1] - 1)]
    qh[ok] = order[rows[ok], np.clip(hi_i[ok], 0, x.shape[1] - 1)]
    out = np.clip(x, ql[:, None], qh[:, None])
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def cs_rank_pct(df: pd.DataFrame) -> pd.DataFrame:
    """每日截面百分位排名，取值 (0, 1]；NaN 保留。"""
    return df.rank(axis=1, pct=True, na_option="keep")


def cs_zscore(df: pd.DataFrame, winsor: bool = True) -> pd.DataFrame:
    x = cs_winsorize(df) if winsor else df
    mu = x.mean(axis=1)
    sd = x.std(axis=1).replace(0, np.nan)
    return x.sub(mu, axis=0).div(sd, axis=0)


def cs_median(df: pd.DataFrame) -> pd.Series:
    return df.median(axis=1)


# ==================== 滚动工具 ====================

def _ema(df: pd.DataFrame, span: int) -> pd.DataFrame:
    return df.ewm(span=span, adjust=False, min_periods=max(span // 2, 2)).mean()


def _rsi(r: pd.DataFrame, n: int) -> pd.DataFrame:
    up = r.clip(lower=0).ewm(alpha=1.0 / n, adjust=False).mean()
    dn = (-r.clip(upper=0)).ewm(alpha=1.0 / n, adjust=False).mean()
    return 100.0 - 100.0 / (1.0 + up / dn.replace(0, np.nan))


def _broadcast(series: pd.Series, like: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(np.repeat(series.values[:, None], like.shape[1], axis=1),
                        index=like.index, columns=like.columns)


def _roll_corr(a: pd.DataFrame, b: pd.DataFrame, window: int,
               min_periods: int = None) -> pd.DataFrame:
    """逐列滚动相关（手动实现，避免 rolling.corr 对第二个 DataFrame 的对齐歧义）。"""
    mp = min_periods or max(window // 2, 5)
    ma = a.rolling(window, min_periods=mp).mean()
    mb = b.rolling(window, min_periods=mp).mean()
    mab = (a * b).rolling(window, min_periods=mp).mean()
    va = (a * a).rolling(window, min_periods=mp).mean() - ma ** 2
    vb = (b * b).rolling(window, min_periods=mp).mean() - mb ** 2
    cov = mab - ma * mb
    return cov / np.sqrt(va.clip(lower=0) * vb.clip(lower=0)).replace(0, np.nan)


def rolling_beta(y: pd.DataFrame, x: pd.Series, window: int, min_periods: int = None):
    """y 对市场序列 x 的滚动 beta（逐列）。"""
    mp = min_periods or max(window // 2, 10)
    xm = x.rolling(window, min_periods=mp).mean()
    ym = y.rolling(window, min_periods=mp).mean()
    xy = y.mul(x, axis=0).rolling(window, min_periods=mp).mean()
    xx = (x * x).rolling(window, min_periods=mp).mean()
    cov = xy.sub(ym.mul(xm, axis=0), axis=0)
    var = xx - xm ** 2
    return cov.div(var.replace(0, np.nan), axis=0)


def rolling_trend(price: pd.DataFrame, window: int):
    """返回 (趋势 R², 趋势斜率/均价)，窗口内价格对时间做线性回归（全向量化）。"""
    n = window
    idx = pd.Series(np.arange(len(price), dtype=float), index=price.index)
    start = idx - (n - 1)
    sx = price.rolling(n, min_periods=n).sum()
    sxx = (price * price).rolling(n, min_periods=n).sum()
    sjx = price.mul(idx, axis=0).rolling(n, min_periods=n).sum()
    sxy = sjx.sub(sx.mul(start, axis=0))
    syy = sxx - sx * sx / n
    sxx_t = n * (n * n - 1) / 12.0
    r2 = (sxy * sxy) / (sxx_t * syy.replace(0, np.nan))
    slope = (sxy / sxx_t) / (sx / n).replace(0, np.nan)
    return r2, slope


# ==================== 因子计算 ====================

def compute_factors(panel: Panel) -> dict:
    """返回 {因子名: 宽表 DataFrame}，原始值（未假设方向），已做截面缩尾。"""
    C, O, H, L, V, A = panel.C, panel.O, panel.H, panel.L, panel.V, panel.A
    r = panel.r_pct
    turn = panel.turnover_ratio
    F = {}
    mkt = r.mean(axis=1)                      # 等权市场日收益
    ret_abs_sum20 = r.abs().rolling(20, min_periods=10).sum()
    ret_abs_sum60 = r.abs().rolling(60, min_periods=30).sum()

    # ================= A. 价值/估值（18） =================
    pe = panel.pe.where(panel.pe > 0)
    pb = panel.pb.where(panel.pb > 0)
    ps = panel.ps.where(panel.ps > 0)
    pcf = panel.pcf.where(panel.pcf > 0)
    ep, bp, sp, cfp = 1.0 / pe, 1.0 / pb, 1.0 / ps, 1.0 / pcf
    F["VAL_EP"] = ep
    F["VAL_BP"] = bp
    F["VAL_SP"] = sp
    F["VAL_CFP"] = cfp
    F["VAL_ROE_PROXY"] = pb / pe                       # (P/B)/(P/E) = E/B
    F["VAL_EP_CHG20"] = ep / ep.shift(20).replace(0, np.nan) - 1
    F["VAL_EP_CHG60"] = ep / ep.shift(60).replace(0, np.nan) - 1
    F["VAL_BP_CHG20"] = bp / bp.shift(20).replace(0, np.nan) - 1
    F["VAL_BP_CHG60"] = bp / bp.shift(60).replace(0, np.nan) - 1
    F["VAL_ROE_CHG60"] = (F["VAL_ROE_PROXY"]
                          / F["VAL_ROE_PROXY"].shift(60).replace(0, np.nan) - 1)
    F["VAL_PE_PB_SPREAD"] = cs_zscore(np.log(pe)) - cs_zscore(np.log(pb))
    F["VAL_PE_VS_3Y"] = -(pe / pe.rolling(750, min_periods=250).mean() - 1)
    F["VAL_PB_VS_3Y"] = -(pb / pb.rolling(750, min_periods=250).mean() - 1)
    F["VAL_PEG"] = panel.pe_lyr / pe - 1
    F["VAL_CFP_EP"] = pcf / pe
    F["VAL_EP_STAB"] = -(ep.rolling(60, min_periods=30).std()
                         / ep.rolling(60, min_periods=30).mean().abs().replace(0, np.nan))
    F["VAL_EP_SIZE"] = cs_zscore(ep) * cs_zscore(panel.lncap)
    F["VAL_BP_SIZE"] = cs_zscore(bp) * cs_zscore(panel.lncap)

    # ================= B. 规模/流动性（19） =================
    amt20 = A.rolling(20, min_periods=10).mean()
    amt60 = A.rolling(60, min_periods=30).mean()
    t20 = turn.rolling(20, min_periods=10).mean()
    t60 = turn.rolling(60, min_periods=30).mean()
    amihud20 = ((r.abs() / A.replace(0, np.nan)) * 1e9).rolling(20, min_periods=10).mean()
    amihud60 = ((r.abs() / A.replace(0, np.nan)) * 1e9).rolling(60, min_periods=30).mean()
    F["SZ_LN_CAP"] = panel.lncap
    F["SZ_LN_FLOAT_CAP"] = panel.lnfloatcap
    F["LIQ_LN_AMT20"] = np.log(amt20.clip(lower=1))
    F["LIQ_LN_AMT60"] = np.log(amt60.clip(lower=1))
    F["LIQ_AMT_R5_20"] = A.rolling(5, min_periods=3).mean() / amt20.replace(0, np.nan)
    F["LIQ_AMT_R20_60"] = amt20 / amt60.replace(0, np.nan)
    F["LIQ_AMT_SHOCK"] = A.rolling(5, min_periods=3).mean() / amt60.replace(0, np.nan)
    F["LIQ_TURN20"] = t20
    F["LIQ_TURN60"] = t60
    F["LIQ_TURN_R5_20"] = turn.rolling(5, min_periods=3).mean() / t20.replace(0, np.nan)
    F["LIQ_TURN_R20_60"] = t20 / t60.replace(0, np.nan)
    F["LIQ_TURN_STD20"] = turn.rolling(20, min_periods=10).std()
    F["LIQ_TURN_CV20"] = F["LIQ_TURN_STD20"] / t20.replace(0, np.nan)
    F["LIQ_TURN_SKEW20"] = turn.rolling(20, min_periods=10).skew()
    F["LIQ_TURN_KURT20"] = turn.rolling(20, min_periods=10).kurt()
    F["LIQ_AMIHUD20"] = amihud20
    F["LIQ_AMIHUD60"] = amihud60
    F["LIQ_AMIHUD_RATIO"] = amihud20 / amihud60.replace(0, np.nan)
    F["LIQ_AMT_STAB"] = -(amt20.rolling(20, min_periods=10).std() / amt20.replace(0, np.nan))

    # ================= C. 动量（24） =================
    def mom(n):
        return C / C.shift(n) - 1.0

    F["MOM_20"] = mom(20)
    F["MOM_60"] = mom(60)
    F["MOM_120"] = mom(120)
    F["MOM_250"] = mom(250)
    F["MOM_60_SKIP5"] = C.shift(5) / C.shift(60) - 1
    F["MOM_120_SKIP20"] = C.shift(20) / C.shift(120) - 1
    F["MOM_ACCEL_20_60"] = F["MOM_20"] - F["MOM_60"]
    F["MOM_ACCEL_60_120"] = F["MOM_60"] - F["MOM_120"]
    F["MOM_STAB"] = F["MOM_20"].rolling(20, min_periods=10).std()
    F["MOM_POS20"] = (r > 0).astype(float).rolling(20, min_periods=10).mean()
    F["MOM_POS60"] = (r > 0).astype(float).rolling(60, min_periods=30).mean()
    r2_20, sl_20 = rolling_trend(C, 20)
    r2_60, sl_60 = rolling_trend(C, 60)
    F["MOM_TREND_R2_20"] = r2_20
    F["MOM_TREND_R2_60"] = r2_60
    F["MOM_TREND_SLOPE_20"] = sl_20
    F["MOM_TREND_SLOPE_60"] = sl_60
    F["MOM_EFFICIENCY_20"] = F["MOM_20"].abs() / ret_abs_sum20.replace(0, np.nan)
    F["MOM_EFFICIENCY_60"] = F["MOM_60"].abs() / ret_abs_sum60.replace(0, np.nan)
    F["MOM_HIGH_60"] = C / C.rolling(60, min_periods=30).max() - 1
    F["MOM_HIGH_250"] = C / C.rolling(250, min_periods=120).max() - 1
    F["MOM_LOW_60"] = C / C.rolling(60, min_periods=30).min() - 1
    F["MOM_LOW_250"] = C / C.rolling(250, min_periods=120).min() - 1
    beta60 = rolling_beta(r, mkt, 60)
    resid = r - beta60.mul(mkt, axis=0)
    F["MOM_RESID_60"] = resid.rolling(60, min_periods=30).sum() / 60.0
    F["MOM_RESID_120"] = resid.rolling(120, min_periods=60).sum() / 120.0
    F["MOM_IDIO_SKEW_60"] = resid.rolling(60, min_periods=30).skew()

    # ================= D. 反转（8） =================
    F["REV_1"] = -r
    F["REV_2"] = -(C / C.shift(2) - 1)
    F["REV_5"] = -mom(5)
    F["REV_10"] = -mom(10)
    F["REV_OVN_5"] = -(O / C.shift(1) - 1).rolling(5, min_periods=3).mean()
    F["REV_INTRADAY_5"] = -(C / O - 1).rolling(5, min_periods=3).mean()
    F["REV_SKIP1_5"] = -(C.shift(1) / C.shift(6) - 1)
    F["REV_OVERREACT"] = F["REV_5"] + F["MOM_20"]       # 5 日反转 与 20 日反转 的差

    # ================= E. 波动/风险（25） =================
    F["VOL_20"] = r.rolling(20, min_periods=10).std()
    F["VOL_60"] = r.rolling(60, min_periods=30).std()
    F["VOL_120"] = r.rolling(120, min_periods=60).std()
    F["VOL_RATIO_20_60"] = F["VOL_20"] / F["VOL_60"].replace(0, np.nan)
    F["VOL_RATIO_60_120"] = F["VOL_60"] / F["VOL_120"].replace(0, np.nan)
    up = r.clip(lower=0.0)
    dn_ = r.clip(upper=0.0)
    F["VOL_UPSIDE_20"] = np.sqrt((up ** 2).rolling(20, min_periods=10).mean())
    F["VOL_DOWNSIDE_20"] = np.sqrt((dn_ ** 2).rolling(20, min_periods=10).mean())
    F["VOL_DN_UP_RATIO"] = F["VOL_DOWNSIDE_20"] / F["VOL_UPSIDE_20"].replace(0, np.nan)
    F["VOL_SKEW_20"] = r.rolling(20, min_periods=10).skew()
    F["VOL_KURT_20"] = r.rolling(20, min_periods=10).kurt()
    F["VOL_SKEW_60"] = r.rolling(60, min_periods=30).skew()
    F["VOL_PARKINSON_20"] = np.sqrt(
        (np.log(H / L) ** 2).rolling(20, min_periods=10).mean() / (4 * np.log(2)))
    F["VOL_GK_20"] = np.sqrt(
        (0.5 * np.log(H / L) ** 2 - (2 * np.log(2) - 1) * np.log(C / O) ** 2)
        .rolling(20, min_periods=10).mean().clip(lower=0))
    F["VOL_BETA_60"] = beta60
    F["VOL_BETA_250"] = rolling_beta(r, mkt, 250, 120)
    F["VOL_BETA_SPREAD"] = F["VOL_BETA_60"] - F["VOL_BETA_250"]
    F["VOL_IDIO_60"] = resid.rolling(60, min_periods=30).std()
    F["VOL_CORR_MKT_60"] = r.rolling(60, min_periods=30).corr(mkt)
    F["VOL_CORR_MKT_250"] = r.rolling(250, min_periods=120).corr(mkt)
    F["VOL_CORR_CHG"] = F["VOL_CORR_MKT_60"] - F["VOL_CORR_MKT_250"]
    F["VOL_DOWN_BETA_60"] = rolling_beta(r.where(_broadcast(mkt < 0, r)), mkt, 60, 15)
    F["VOL_UP_BETA_60"] = rolling_beta(r.where(_broadcast(mkt > 0, r)), mkt, 60, 15)
    q05 = r.rolling(60, min_periods=30).quantile(0.05)
    F["VOL_VAR95_20"] = q05
    F["VOL_CVAR95_20"] = -r.where(r <= q05).rolling(60, min_periods=3).mean()
    F["VOL_MAXRET_20"] = r.rolling(20, min_periods=10).max()
    F["VOL_MINRET_20"] = r.rolling(20, min_periods=10).min()
    F["VOL_LOTTERY_20"] = F["VOL_MAXRET_20"] / F["VOL_20"].replace(0, np.nan)
    F["VOL_RANGE_POS_250"] = ((C - C.rolling(250, min_periods=120).min())
                              / (C.rolling(250, min_periods=120).max()
                                 - C.rolling(250, min_periods=120).min()).replace(0, np.nan))

    # ================= F. 量价/资金流（22） =================
    F["PV_CORR_TURN_20"] = C.rolling(20, min_periods=10).corr(turn)
    F["PV_CORR_TURN_60"] = C.rolling(60, min_periods=30).corr(turn)
    F["VP_CORR_VOL_20"] = C.rolling(20, min_periods=10).corr(V)
    dV = V.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    F["VP_ELAS_20"] = (r.rolling(20, min_periods=10).cov(dV)
                       / dV.rolling(20, min_periods=10).var().replace(0, np.nan))
    F["VP_ELAS_60"] = (r.rolling(60, min_periods=30).cov(dV)
                       / dV.rolling(60, min_periods=30).var().replace(0, np.nan))
    F["VP_UPVOL_RATIO"] = ((r > 0) & (V > V.shift(1))).astype(float) \
        .rolling(20, min_periods=10).mean()
    F["VP_DOWNSHRINK_RATIO"] = ((r < 0) & (V < V.shift(1))).astype(float) \
        .rolling(20, min_periods=10).mean()
    F["VP_UP_TURN_RATIO"] = (turn.where(r > 0).rolling(20, min_periods=5).mean()
                             / t20.replace(0, np.nan))
    obv = (np.sign(r).fillna(0) * V).cumsum()
    F["VP_OBV_SLOPE20"] = ((obv - obv.shift(20))
                           / (20 * V.rolling(20, min_periods=10).mean().replace(0, np.nan)))
    F["VP_OBV_DIVERGENCE"] = _roll_corr(obv, C, 60)
    tp = (H + L + C) / 3.0
    mf = tp * V
    pos_mf = mf.where(tp > tp.shift(1)).rolling(20, min_periods=5).sum()
    neg_mf = mf.where(tp <= tp.shift(1)).rolling(20, min_periods=5).sum()
    F["VP_MFI_20"] = 100.0 * pos_mf / (pos_mf + neg_mf).replace(0, np.nan)
    vwap20 = A.rolling(20, min_periods=10).sum() / V.rolling(20, min_periods=10).sum()
    F["VP_VWAP_DEV20"] = C / vwap20.replace(0, np.nan) - 1
    F["VP_VOL_TREND20"] = V / V.rolling(20, min_periods=10).mean().replace(0, np.nan) - 1
    F["VP_VOL_TREND60"] = V / V.rolling(60, min_periods=30).mean().replace(0, np.nan) - 1
    F["VP_RET_TURN_CORR20"] = r.rolling(20, min_periods=10).corr(turn.diff())
    F["VP_TURN_WEIGHTED_RET20"] = ((r * turn).rolling(20, min_periods=10).sum()
                                   / turn.rolling(20, min_periods=10).sum().replace(0, np.nan))
    F["VP_CLV_20"] = (((2 * C - H - L) / (H - L).replace(0, np.nan))
                      .rolling(20, min_periods=10).mean())
    F["VP_GAP_FREQ"] = ((O / C.shift(1) - 1).abs() > 0.01).astype(float) \
        .rolling(20, min_periods=10).mean()
    F["VP_HIGHVOL_DAYS"] = (V > 1.5 * V.rolling(20, min_periods=10).mean()).astype(float) \
        .rolling(20, min_periods=10).mean()
    F["VP_VOL_SKEW_60"] = V.pct_change(fill_method=None).rolling(60, min_periods=30).skew()
    F["VP_VOL_AUTOCORR20"] = _roll_corr(V, V.shift(1), 20)
    F["VP_RET_AUTOCORR20"] = _roll_corr(r, r.shift(1), 20)

    # ================= G. 技术/形态（26） =================
    F["TEC_RSI_14"] = _rsi(r, 14)
    F["TEC_RSI_28"] = _rsi(r, 28)
    dif = _ema(C, 12) - _ema(C, 26)
    dea = _ema(dif, 9)
    F["TEC_MACD_DIF"] = dif / C
    F["TEC_MACD_HIST"] = (dif - dea) / C
    ma20 = C.rolling(20, min_periods=10).mean()
    sd20 = C.rolling(20, min_periods=10).std()
    F["TEC_BOLL_POS_20"] = (C - ma20) / (2 * sd20).replace(0, np.nan)
    F["TEC_MA_DIST_20"] = C / ma20 - 1
    F["TEC_MA_DIST_60"] = C / C.rolling(60, min_periods=30).mean() - 1
    F["TEC_MA_SLOPE_20"] = ma20 / ma20.shift(5) - 1
    F["TEC_MA_CROSS_5_20"] = (C.rolling(5, min_periods=3).mean()
                              / ma20.replace(0, np.nan) - 1)
    F["TEC_MA_CROSS_20_60"] = (ma20
                               / C.rolling(60, min_periods=30).mean().replace(0, np.nan) - 1)
    lo20 = C.rolling(20, min_periods=10).min()
    hi20 = C.rolling(20, min_periods=10).max()
    lo60 = C.rolling(60, min_periods=30).min()
    hi60 = C.rolling(60, min_periods=30).max()
    F["TEC_DONCHIAN_20"] = (C - lo20) / (hi20 - lo20).replace(0, np.nan)
    F["TEC_DONCHIAN_60"] = (C - lo60) / (hi60 - lo60).replace(0, np.nan)
    F["TEC_UPPER_SHADOW"] = ((H - np.maximum(O, C)) / C).rolling(20, min_periods=10).mean()
    F["TEC_LOWER_SHADOW"] = ((np.minimum(O, C) - L) / C).rolling(20, min_periods=10).mean()
    F["TEC_BODY_RATIO"] = ((C - O).abs() / (H - L).replace(0, np.nan)) \
        .rolling(20, min_periods=10).mean()
    F["TEC_AMPLITUDE_20"] = ((H - L) / C.shift(1)).rolling(20, min_periods=10).mean()
    F["TEC_AMPLITUDE_60"] = ((H - L) / C.shift(1)).rolling(60, min_periods=30).mean()
    F["TEC_LIMIT_UP_60"] = (r > 0.095).astype(float).rolling(60, min_periods=30).mean()
    F["TEC_LIMIT_DN_60"] = (r < -0.095).astype(float).rolling(60, min_periods=30).mean()
    F["TEC_BIGUP_20"] = (r > 0.05).astype(float).rolling(20, min_periods=10).mean()
    F["TEC_BIGDN_20"] = (r < -0.05).astype(float).rolling(20, min_periods=10).mean()
    F["TEC_HH_20"] = H.rolling(20, min_periods=10).max() / hi60.replace(0, np.nan) - 1
    F["TEC_LL_20"] = L.rolling(20, min_periods=10).min() / lo60.replace(0, np.nan) - 1
    F["TEC_GAP_ABS_20"] = (O / C.shift(1) - 1).abs().rolling(20, min_periods=10).mean()

    # ================= H. 市场相对（4） =================
    F["MKT_DOWN_CAPTURE_60"] = r.where(_broadcast(mkt < 0, r)) \
        .rolling(60, min_periods=10).mean()
    F["MKT_UP_CAPTURE_60"] = r.where(_broadcast(mkt > 0, r)) \
        .rolling(60, min_periods=10).mean()
    F["MKT_DOWN_UP_CAPTURE"] = (F["MKT_DOWN_CAPTURE_60"]
                                / F["MKT_UP_CAPTURE_60"].abs().replace(0, np.nan))
    F["MKT_IDIO_CUM_20"] = resid.rolling(20, min_periods=10).sum() / 20.0

    # -= 统一截面缩尾 =-
    out = {}
    for k, v in F.items():
        v = v.replace([np.inf, -np.inf], np.nan)
        out[k] = cs_winsorize(v)
    return out
