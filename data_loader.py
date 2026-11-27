# -*- coding: utf-8 -*-
"""
data_loader.py —— 数据读取与合并（与原项目完全一致的读取方式）

原项目读取方式（保持不变）：
  1) 估值数据：./hs300_valuation_parquet/*.parquet，字段含 code / trade_date /
     pe_ratio / pb_ratio / ps_ratio / pcf_ratio / pe_ratio_lyr / market_cap /
     circulating_market_cap / turnover_ratio
  2) 行情数据：./cleaned_parquet/*.parquet，字段含 code / date / open / high /
     low / close / volume / amount / turn / pctChg
  3) 用 code 里的 6 位数字对齐两个文件夹（extract_6digit）
  4) price 与 val 在内层连接（how="inner"），键为 (date, code_6)

额外提供的兼容路径（只在估值目录缺失时自动启用，并打印警告）：
  如果本地没有 hs300_valuation_parquet（例如只提供了清洗后的行情数据），
  则从 cleaned_parquet 的 peTTM / pbMRQ / turn / amount 反推同名字段，
  这样下游因子代码与合并后的表结构完全不变：
      pe_ratio              <- peTTM
      pb_ratio              <- pbMRQ
      turnover_ratio        <- turn
      circulating_market_cap<- amount / (turn/100)   （流通市值代理）
      market_cap            <- 同上                  （总市值代理）
      ps_ratio / pcf_ratio / pe_ratio_lyr <- NaN（无法反推，相关因子自动跳过）
"""

import os
import re

import numpy as np
import pandas as pd

# ==================== 路径配置（与原项目一致） ====================
VAL_DIR = "hs300_valuation_parquet"
PRICE_DIR = "cleaned_parquet"

# 脚本位于 项目/项目_v2/ 下时，数据在上一级目录（项目/）
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resolve_dir(path: str) -> str:
    """相对路径优先按当前工作目录找，其次按项目根目录（脚本上一级）找。"""
    if os.path.isabs(path):
        return path
    if os.path.isdir(path):
        return os.path.abspath(path)
    alt = os.path.join(_BASE_DIR, path)
    if os.path.isdir(alt):
        return alt
    return os.path.abspath(path)


def extract_6digit(code_str) -> str:
    m = re.search(r"(\d{6})", str(code_str))
    return m.group(1) if m else None


def normalize_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.strftime("%Y-%m-%d")


def _read_dir(path: str, desc: str) -> pd.DataFrame:
    files = [f for f in sorted(os.listdir(path)) if f.endswith(".parquet")]
    if not files:
        raise RuntimeError(f"{path} 中没有找到 parquet 文件")
    frames = []
    for f in files:
        frames.append(pd.read_parquet(os.path.join(path, f)))
    df = pd.concat(frames, ignore_index=True)
    print(f"  读取{desc}: {len(files)} 个文件, {len(df)} 行")
    return df


def _valuation_from_price(price: pd.DataFrame) -> pd.DataFrame:
    """
    估值目录缺失时的兼容构造：用行情表反推同名的估值字段。
    仅用于本地缺数据时能跑通，字段含义见模块 docstring。
    """
    val = price[["code_6"]].copy()
    val["trade_date"] = price["date"]
    val["pe_ratio"] = price["peTTM"].astype(float)
    val["pb_ratio"] = price["pbMRQ"].astype(float)
    val["pe_ratio_lyr"] = np.nan
    val["ps_ratio"] = np.nan
    val["pcf_ratio"] = np.nan
    val["turnover_ratio"] = price["turn"].astype(float)
    # 流通市值代理：成交额 / 换手率(小数)
    cap_proxy = price["amount"].astype(float) / (price["turn"].astype(float) / 100.0)
    val["circulating_market_cap"] = cap_proxy.replace([np.inf, -np.inf], np.nan)
    val["market_cap"] = val["circulating_market_cap"]
    return val


def load_and_merge_data(val_dir: str = VAL_DIR, price_dir: str = PRICE_DIR,
                        verbose: bool = True) -> pd.DataFrame:
    """
    返回合并后的长表（与项目原实现一致）：
      date, code, code_6, open, high, low, close, volume, amount, turn, pctChg,
      pe_ratio, pb_ratio, ps_ratio, pcf_ratio, pe_ratio_lyr,
      market_cap, circulating_market_cap, turnover_ratio
    """
    val_path = resolve_dir(val_dir)
    price_path = resolve_dir(price_dir)
    if verbose:
        print(f"[数据] 估值目录: {val_path}")
        print(f"[数据] 行情目录: {price_path}")

    price = _read_dir(price_path, "行情数据")
    price["date"] = normalize_date(price["date"])
    price["code_6"] = price["code"].apply(extract_6digit)

    if os.path.isdir(val_path) and any(f.endswith(".parquet") for f in os.listdir(val_path)):
        val = _read_dir(val_path, "估值数据")
        val["trade_date"] = normalize_date(val["trade_date"])
        val["code_6"] = val["code"].apply(extract_6digit)
        source = "估值 parquet + 清洗行情 parquet"
    else:
        print(f"[警告] 未找到估值目录 {val_path}，改用 cleaned_parquet 反推估值字段。")
        print("       相关因子（SP_TTM / CFP_TTM / PEG_proxy / CFP_EP_Ratio）将因缺字段自动跳过。")
        val = _valuation_from_price(price)
        source = "仅清洗行情 parquet（估值字段反推）"

    val_codes = set(val["code_6"].dropna())
    price_codes = set(price["code_6"].dropna())
    common_codes = val_codes & price_codes
    if verbose:
        print(f"[对齐] 估值 {len(val_codes)} 只，行情 {len(price_codes)} 只，"
              f"共同 {len(common_codes)} 只（数据来源: {source}）")
    if len(common_codes) == 0:
        raise RuntimeError("两个数据源没有共同股票，请检查代码格式")

    val = val[val["code_6"].isin(common_codes)].copy()
    price = price[price["code_6"].isin(common_codes)].copy()

    merge_cols = ["date", "code_6", "open", "high", "low", "close",
                  "volume", "amount", "turn", "pctChg"]
    if "isST" in price.columns:
        merge_cols.append("isST")

    merged = pd.merge(
        price[merge_cols],
        val.drop(columns=["code"], errors="ignore"),
        left_on=["date", "code_6"],
        right_on=["trade_date", "code_6"],
        how="inner",
    )
    if "trade_date" in merged.columns:
        merged = merged.drop(columns=["trade_date"])

    merged = merged.sort_values(["code_6", "date"]).reset_index(drop=True)
    if verbose:
        print(f"[合并] {len(merged)} 行，{merged['code_6'].nunique()} 只股票，"
              f"{merged['date'].nunique()} 个交易日")
        print(f"[合并] 区间 {merged['date'].min()} ~ {merged['date'].max()}")
    return merged
