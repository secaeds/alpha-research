"""把 Alpha158 特征构建到独立目录，供多个训练入口共用。

`study` 和 `lightgbm` 训练后会删除本实验目录的特征文件，八排序器等入口需要
一份持久缓存，通过 `--source` 指向本脚本的输出目录。
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_config
from src.data.research_panel import prepare_inputs
from src.ml.dataset import prepare_features

ROOT = Path(__file__).resolve().parents[1]


def prevent_sleep() -> None:
    """Windows 上阻止空闲睡眠，避免长任务被系统挂起。"""
    try:
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    except Exception:
        pass


def main() -> None:
    prevent_sleep()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", default="results/ml_study/alpha158_features_daily",
                        help="特征缓存目录，必须为空或不存在")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--family", default="alpha158", choices=["alpha158", "alpha101"])
    parser.add_argument("--start", default=None, help="只输出该日期之后的特征，历史仍用于预热")
    args = parser.parse_args()

    config = load_config(args.config) if args.config else load_config()
    dates = prepare_inputs(config, need_industry=config.get("alpha158_processing") == "neutral")
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit(f"目录非空，换一个目录: {out}")
    prepare_features(config, dates, out, config.get("feature_workers", 6), family=args.family, start=args.start)
    print(f"FEATURES_DONE {out}", flush=True)


if __name__ == "__main__":
    main()
