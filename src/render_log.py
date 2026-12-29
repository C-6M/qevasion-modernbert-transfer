"""
Render real terminal execution logs into clean, high-resolution dark-theme terminal PNG screenshots
for inclusion in lab reports and presentations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont


def _load_mono_font(size: int = 16) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\CascadiaMono.ttf",
        r"C:\Windows\Fonts\lucon.ttf",
        r"C:\Windows\Fonts\msyh.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_terminal_screenshot(
    title: str,
    command: str,
    log_text: str,
    out_path: Path,
    max_lines: int = 44,
    max_cols: int = 128,
    font_size: int = 15,
) -> Path:
    """Render an authentic dark-mode terminal window containing real stdout."""
    font = _load_mono_font(font_size)
    title_font = _load_mono_font(font_size - 1)

    raw_lines = [f"$ {command}", ""] + log_text.strip().splitlines()
    wrapped: list[str] = []
    for ln in raw_lines:
        ln = ln.replace("\t", "    ")
        if len(ln) <= max_cols:
            wrapped.append(ln)
        else:
            for i in range(0, len(ln), max_cols):
                wrapped.append(ln[i : i + max_cols])
    if len(wrapped) > max_lines:
        wrapped = wrapped[: max_lines - 1] + ["... (truncated for display; full log saved in outputs/)"]

    line_h = int(font_size * 1.42)
    pad_x, pad_y = 22, 18
    header_h = 38

    dummy = Image.new("RGB", (10, 10))
    draw0 = ImageDraw.Draw(dummy)
    max_w = max((int(draw0.textlength(l, font=font)) for l in wrapped), default=600)
    width = max(860, min(1400, max_w + pad_x * 2 + 12))
    height = header_h + pad_y * 2 + line_h * max(len(wrapped), 5)

    img = Image.new("RGB", (width, height), (24, 28, 36))
    draw = ImageDraw.Draw(img)

    # Window title bar
    draw.rectangle([(0, 0), (width, header_h)], fill=(36, 42, 54))
    draw.line([(0, header_h), (width, header_h)], fill=(55, 65, 81), width=1)
    # Window buttons
    for idx, col in enumerate([(239, 68, 68), (245, 158, 11), (34, 197, 94)]):
        cx = 20 + idx * 20
        cy = header_h // 2
        draw.ellipse([(cx - 6, cy - 6), (cx + 6, cy + 6)], fill=col)
    draw.text((88, 10), title, font=title_font, fill=(203, 213, 225))

    y = header_h + pad_y
    for i, line in enumerate(wrapped):
        if i == 0:
            color = (96, 165, 250)  # command line blue
        elif line.startswith("[FINAL]") or line.startswith("===") or "Macro-F1" in line or "BEST" in line:
            color = (74, 222, 128)  # highlight green
        elif line.startswith("[WARN]") or "ERROR" in line or "ValueError" in line:
            color = (251, 191, 36)  # amber
        elif line.startswith("---") or line.startswith("["):
            color = (148, 163, 184)  # muted slate
        else:
            color = (229, 231, 235)  # crisp off-white
        draw.text((pad_x, y), line, font=font, fill=color)
        y += line_h

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, dpi=(220, 220))
    return out_path
