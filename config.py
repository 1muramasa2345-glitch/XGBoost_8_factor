# -*- coding: utf-8 -*-
"""
config.py —— 全部参数集中在这里。

本版（v3）的样本外原则：
  * 需要"拟合"的东西 —— 因子方向、因子权重、组合优化候选配置、ML 残差权重 λ —— 
    全部只用**此刻之前**的数据做滚动估计/滚动验证（窗口见下），不使用全样本；
  * 组合构建里的宽度、成本、截断、空头风控等是**事前设定的设计约定**，不参与拟合。
"""

# ==================== 数据 ====================
VAL_DIR = "hs300_valuation_parquet"      # 估值数据目录（与原项目一致）
PRICE_DIR = "cleaned_parquet"            # 清洗后的行情数据目录（与原项目一致）

# ==================== 输出目录 ====================
FACTOR_OUT_DIR = "factor_backtest_results"   # 01 的输出（文件名与原项目一致）
MODEL_OUT_DIR = "backtest_output"            # 02 的输出（文件名与原项目一致）

# ==================== 回测设定 ====================
INITIAL_TRAIN_MONTHS = 12     # 首次训练窗口（纯事前设定）
RETRAIN_MONTHS = 1            # 月度调仓 / 重训
LABEL_HORIZON = 20            # 标签前瞻交易日数（与月度持仓 ~21 天匹配）
MIN_HISTORY = 130             # 因子至少需要的历史长度（MOM_120 等）

# ==================== 因子组合优化（factor_combine.py） ====================
# 注意：这里的 max_factors / cov_shrink / weight_shrink 只是"默认参考配置"，
# 02 会在 CANDIDATE_GRID 里按滚动验证逐期择优；01 的因子层面回测用这个默认配置。
COMBINE = dict(
    ic_window=36,             # 用过去 36 个月（与持仓周期一致）估计方向/权重/协方差
    ic_min_periods=8,
    method="max_ir",          # 均值-方差因子优化：w ∝ (Σ+λI)^-1 μ，非负 + 上限
    stat_source="spread",     # 方向与权重直接用「因子多空收益」估计（与交易标的一致）
    icir_threshold=0.10,      # 仅 icir_threshold 方法使用
    sign_mode="hysteresis",   # raw / filter / hysteresis
    min_tstat=0.8,            # 方向显著性下限
    strong_tstat=2.0,         # 翻转方向所需的更强证据
    consistency_thr=0.55,     # 方向一致性下限
    max_factors=5,            # 默认参考：最多使用几个因子
    max_weight=0.35,          # 单因子权重上限
    cov_shrink=0.6,           # 因子收益协方差的收缩强度
    weight_shrink=0.4,        # max_ir 权重向 ICIR 权重收缩的比例
    orthogonalize=True,       # 逐日 Gram-Schmidt 正交化，避免共线性因子重复下注
    weight_lag=1,             # 严格滞后一期，避免用到成交当天开盘价
    member_ir_threshold=0.10, # 分层法（method="hierarchical"）参数
    family_ir_threshold=0.15,
    max_families=5,
    family_max_weight=0.35,
)

# ==================== 组合构建（02_model_backtest.py） ====================
# 这些是"事前设定"的设计约定，不参与任何拟合/择优
TOP_FRAC = 0.10               # 多头/空头各取打分最高的 10%（约 30 只）
MIN_NAMES = 10
TRADE_COST = 0.002            # 单边费率 0.2%
CLIP_RET = 0.20               # 组合收益逐股截断（数据质量保护）
SMOOTH = 0.3                  # 与上期打分平滑（降低换手）
NEUTRALIZE_SIZE = False       # 是否剔除规模暴露（本数据规模溢价本身是 alpha）
SHORT_VOL_CUT = 0.75          # 空头腿剔除波动率最高的 25%（风险控制；None 关闭）

# ==================== ★滚动验证（样本外参数选择） ====================
VAL_WINDOW = 12               # 滚动验证窗口（调仓期数，1 期 = 1 个月）
VAL_MIN = 8                   # 至少多少期观测才开始选参数（不足时用最保守的默认值）
VAL_LAG = 1                   # 验证用的收益必须严格早于成交时点：窗口末端再滞后 1 期
LAMBDA_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
LAMBDA_TOL = 0.002            # λ 必须让验证 IC 提升超过该阈值才采用，否则取更小的 λ

# 组合优化候选配置：只在这些"事前给定"的候选里滚动择优，不在全样本上搜参数
CANDIDATE_GRID = [
    dict(max_factors=3, cov_shrink=0.6, weight_shrink=0.4),
    dict(max_factors=5, cov_shrink=0.6, weight_shrink=0.4),
    dict(max_factors=8, cov_shrink=0.6, weight_shrink=0.4),
    dict(max_factors=5, cov_shrink=0.4, weight_shrink=0.2),
    dict(max_factors=5, cov_shrink=0.8, weight_shrink=0.4),
    dict(max_factors=5, cov_shrink=0.6, weight_shrink=0.2),
]

# ==================== ML 残差模型 ====================
USE_ML_RESIDUAL = True             # XGB 学「收益分位 − composite 分位」的残差
ML_LABEL_HORIZON = LABEL_HORIZON   # 残差标签的前瞻期与持仓期一致
TRAIN_LOOKBACK_DAYS = 750          # 训练样本回看窗口
TRAIN_SAMPLE_STEP = 5              # 每 5 个交易日取一个截面，降低 20 日标签重叠

XGB_PARAMS = dict(
    objective="reg:squarederror",
    eval_metric="rmse",
    learning_rate=0.04,
    max_depth=4,
    min_child_weight=20,
    gamma=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=2.0,
    n_estimators=250,
    random_state=42,
    n_jobs=-1,
)

# ML 残差模型的特征（跨 9 大族各取代表，避免把 150 个共线因子全塞进树模型）
ANCHOR_FACTORS = [
    "VAL_EP", "VAL_BP", "VAL_ROE_PROXY", "VAL_PE_PB_SPREAD",
    "SZ_LN_FLOAT_CAP", "LIQ_TURN20", "LIQ_AMIHUD20",
    "REV_5", "REV_10", "MOM_60", "MOM_120_SKIP20", "MOM_TREND_R2_20",
    "VOL_20", "VOL_IDIO_60", "VOL_SKEW_20",
    "PV_CORR_TURN_20", "VP_CLV_20", "VP_MFI_20",
    "TEC_AMPLITUDE_20", "TEC_UPPER_SHADOW", "TEC_RSI_14",
]

INITIAL_CAPITAL = 100.0
PERIODS_PER_YEAR = 12
