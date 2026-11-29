"""给 src 下所有文本读写补上 UTF-8 编码，兼容中文 Windows 的 GBK 默认编码。"""
from __future__ import annotations

from pathlib import Path


ROOTS = [Path(__file__).resolve().parents[1] / name for name in ("src", "tests")]


def patch(text: str) -> str:
    text = text.replace(".read_text()", '.read_text(encoding="utf-8")')
    out: list[str] = []
    i = 0
    needle = ".write_text("
    while True:
        start = text.find(needle, i)
        if start < 0:
            out.append(text[i:])
            break
        out.append(text[i:start + len(needle)])
        depth = 1
        k = start + len(needle)
        quote = None
        while k < len(text) and depth:
            ch = text[k]
            if quote:
                if ch == "\\":
                    k += 2
                    continue
                if ch == quote:
                    quote = None
            elif ch in "\"'":
                quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        args = text[start + len(needle):k]
        if "encoding=" not in args:
            args = args.rstrip()
            args = f'{args}, encoding="utf-8"' if args else 'encoding="utf-8"'
        out.append(args)
        out.append(")")
        i = k + 1
    return "".join(out)


def main() -> None:
    changed = 0
    for root in ROOTS:
        for path in sorted(root.rglob("*.py")):
            source = path.read_text(encoding="utf-8")
            patched = patch(source)
            if patched != source:
                path.write_text(patched, encoding="utf-8")
                changed += 1
    print(f"已更新 {changed} 个文件")


if __name__ == "__main__":
    main()
