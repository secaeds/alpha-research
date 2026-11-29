# 项目地图

这份文档回答一个问题：我想做某件事，应该改哪个文件、看哪个目录。更细的开发约定见 [AGENTS.md](../AGENTS.md)，研究结论见 [research.md](../research.md)。

## 位置

项目根目录：`C:\Users\zhenglize\Documents\qlib-research\alpha-research`

与 `C:\Users\zhenglize\Documents\qlib`（Qlib 源码）互不干扰。本项目不是 git 仓库，改动没有版本兜底；动核心文件前先复制一份。

## 一条主线

```
data/raw ──→ data/processed ──→ Alpha158 因子 ──→ 模型训练 ──→ predictions.parquet
                                                              ↓
                                          回测 ledger / holdings / trades
                                                              ↓
                                          portfolio_metrics + docs/results 报告
```

对应五个包：

| 包 | 职责 | 入口 |
| --- | --- | --- |
| `src/data` | 下载、清洗、重建逐日成分、生成收益标签 | `download.py` → `universe_process.py` → `research_panel.py` |
| `src/factors` | Alpha158、Alpha3/13/44、行业市值中性化 | `factor_batches()`、`alpha158_spec()` |
| `src/ml` | 特征与标签对齐、树模型/MLP/滚动训练、调参 | `dataset.py`、`tree_experiment.py`、`models.py` |
| `src/backtest` | Qlib Top-K 回测、IC/分组/回归指标 | `engine.py`、`factor_metrics.py`、`portfolio.py` |
| `src/report` | 生成 Markdown 报告和图表 | `research.py`、`charts.py` |

## 想干什么，去哪里

| 我想…… | 改这里 | 先看这里 |
| --- | --- | --- |
| 换股票池或换指数 | `src/data/download.py` 的下载参数、`src/data/universe_process.py` | `configs/research.json` 的 `data` 段 |
| 调整数据区间 | `configs/research.json` 的 `data.start_date` / `data.end_date` | `src/data/research_panel.py` 的 `prepare_inputs()` |
| 加一个因子 | `src/factors/` 新建模块，在 `src/factors/__init__.py` 注册 | `src/factors/alpha158.py` 的写法 |
| 改收益标签定义 | `src/data/research_panel.py` 的 `execution_labels()` | `configs/research.json` 的 `label_start_days` / `label_end_days` |
| 改行业/市值中性化 | `src/factors/neutralization.py` | `configs/research.json` 的 `alpha158_processing` |
| 换模型结构或损失 | `src/ml/models.py`、`src/ml/mlp.py` | 对应 `src/scripts/train_*.py` |
| 调树模型超参 | `configs/tuning.json`、`src/ml/tuning.py` | `src/ml/tree_experiment.py` |
| 改回测规则（持仓数、换手、费率、涨跌停） | `configs/research.json` 的 `topk` / `n_drop` / `buy_fee_bps` / `sell_fee_bps` / `limit_threshold` | `src/backtest/engine.py` |
| 改组合构建（行业约束、换手缓冲、权重优化） | `src/backtest/portfolio_strategies.py`、`src/scripts/portfolio_compare.py` | `docs/results/portfolio_construction/portfolio_construction_daily.md` |
| 改进场价格（收盘/开盘/VWAP） | `configs/research.json` 的 `buy_price` | `src/backtest/engine.py` 的 `exchange_bars()` |
| 改报告模板或图表 | `src/report/research.py`、`src/report/charts.py` | `src/report/strategy_report.md` |
| 跑某个实验 | `src/scripts/__main__.py` 的任务表 | 对应 `src/scripts/train_*.py` 的 `--help` |
| 看某次实验的结果 | `results/ml_study/<运行目录>/` | 该目录的 `config.json` 和 `manifest.json` |

## 数据目录

| 目录 | 内容 | 是否可重建 |
| --- | --- | --- |
| `data/raw/calender/` | 交易日历 | 可 |
| `data/raw/universe/` | 每月的中证500成分快照 | 可 |
| `data/raw/daily/` | 1419 只股票的日行情和复权因子，一股一文件 | 可 |
| `data/raw/daily_basic/` | 市值原始缓存，按股票分文件 | 可 |
| `data/raw/industry/` | 申万行业历史、新浪补充、缺口审计 | 可 |
| `data/processed/daily/` | 清洗后的统一行情面板 | 由 `research_panel` 生成 |
| `data/processed/universe/` | 逐日成分长表 | 由 `universe_process` 生成 |
| `data/reference/csi500/` | 市值、行业、涨跌停、基准、来源记录 | 需下载 |

正式回测只读 `data/processed/` 和 `data/reference/`；`data/raw/` 是重下载时的原料。

## 一次实验的产物

`results/ml_study/<频率>_<时间戳>/` 下：

| 文件 | 内容 |
| --- | --- |
| `config.json` | 本次实际使用的完整配置，复现先看它 |
| `manifest.json` | 数据版本、代码版本、产物的校验信息 |
| `predictions.parquet` | 每个交易日、每只股票的信号分 |
| `daily_rank_ic.csv` | 逐日 IC 和 Rank IC |
| `rank_ic_summary.csv` | 按策略汇总的 IC、ICIR、分年结果 |
| `ledger.parquet` | 逐日净值、扣费前后收益、换手、现金 |
| `holdings.parquet` | 逐日持仓明细 |
| `trades.parquet` | 逐笔成交 |
| `portfolio_metrics.csv` | 累计收益、年化、Sharpe、最大回撤、超额、IR |
| `execution_audit.json` | 回测口径审计：候选数、成交价、涨跌停处理 |
| `quintile_*.csv` / `regression_*.csv` | 五组收益和横截面回归 |
| `models/`、`lightgbm/`、`xgboost/` | 训练出的模型和各排序器的验证集分数 |

`docs/results/ml_study_daily.md` 是六方法综合报告，`docs/results/lightgbm_study_daily.md` 是单模型报告。

组合构建对照实验写入 `results/portfolio_study/<轮次>/`，每组一个子目录，`summary.csv` 和 `annual_summary.csv` 是汇总。对应报告和图表在 `docs/results/portfolio_construction/`。

## 常用命令

在项目根目录、`qlib` 环境下运行：

```bash
python -B -m src.scripts --help
python -B -m src.scripts study              # 六方法比较
python -B -m src.scripts lightgbm --loss mse
python -B -m src.scripts eight-rankers --validation-mode split
python -B -m src.scripts portfolio-compare  # 组合构建对照实验
python -B -m src.scripts portfolio-report   # 生成组合构建图表与报告
python -B -m tools.build_feature_cache      # 重建 Alpha158 特征缓存
python -B -m unittest discover -s tests -v
```

## 建议的阅读顺序

1. `configs/research.json`：先知道训练/验证/测试区间、持仓规则、费率。
2. `src/scripts/run_all.py` 的 `main()`：看一次实验从数据到报告的全流程。
3. `src/scripts/run_all.py` 的 `evaluate_predictions()`：看分数如何进入 IC、回测和报告。
4. `src/backtest/engine.py`：看 Qlib Top-K 的实际成交约束。
5. 按需再进 `src/factors/` 或 `src/ml/`。

## 本机与上游文档的差异

AGENTS.md 和 README 写的是上游作者的运行环境，本机有几处不同：

- 环境是 `qlib`，不是 `quant`。
- Windows 没有 tmux，训练直接在前台或后台任务里跑。
- `configs/research.json` 的 `mlp.device` 已改为 `cpu`。
- 测试临时目录加了 `ignore_cleanup_errors=True`，避免 Windows 上 optuna sqlite 清理报错。
- 代码里 `fcntl` 改为可选导入，文件写入改为 UTF-8 显式编码。
- 八排序器等入口需要的持久特征缓存由 `tools/build_feature_cache.py` 生成。
