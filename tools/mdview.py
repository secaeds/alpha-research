"""把 Markdown 转成带样式的 HTML 并用默认浏览器打开。

用法：
    python -B tools/mdview.py docs/results/ml_study_daily.md

依赖本机的 pandoc 和 docs/md_header.html 样式文件。
"""
from __future__ import annotations

import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STYLE = ROOT / "docs" / "md_header.html"


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("用法: python -B tools/mdview.py <文件.md>")
    md = Path(sys.argv[1]).resolve()
    if not md.is_file():
        raise SystemExit(f"文件不存在: {md}")
    html = md.with_suffix(".html")
    subprocess.run(
        ["pandoc", str(md), "-f", "gfm", "-t", "html5", "-s",
         "-H", str(STYLE), "--metadata", f"title={md.stem}", "-o", str(html)],
        check=True,
    )
    print(f"已生成 {html}")
    webbrowser.open(html.as_uri())


if __name__ == "__main__":
    main()
