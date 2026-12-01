#!/usr/bin/env python3
"""Render HTI_Final_Presentation.pptx to 1920x1080 PNGs via Keynote -> PDF -> Ghostscript,
and generate a clean 4x3 contact sheet for rapid visual QA."""

import glob
import math
import os
import subprocess
import sys
import time
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
PPTX = os.path.abspath(os.path.join(HERE, "..", "HTI_Final_Presentation.pptx"))
OUT_DIR = os.path.join(HERE, "renders")
PDF_PATH = os.path.join(OUT_DIR, "deck.pdf")


def render_pptx_to_pngs(pptx_path=PPTX, out_dir=OUT_DIR, dpi=144):
    os.makedirs(out_dir, exist_ok=True)
    for old in glob.glob(os.path.join(out_dir, "slide_*.png")):
        os.remove(old)
    if os.path.exists(PDF_PATH):
        os.remove(PDF_PATH)

    subprocess.run(["open", "-g", "-a", "Keynote"], check=False)
    time.sleep(2.5)
    applescript = f'''
tell application "Keynote"
  set doc to open POSIX file "{pptx_path}"
  delay 2
  export doc to POSIX file "{PDF_PATH}" as PDF with properties {{PDF image quality:Best, skipped slides:false}}
  close doc saving no
end tell
'''
    res = subprocess.run(["osascript", "-e", applescript], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Keynote export failed: {res.stderr}\n{res.stdout}")

    gs_cmd = [
        "/opt/homebrew/bin/gs",
        "-dSAFER", "-dBATCH", "-dNOPAUSE", "-q",
        "-sDEVICE=png16m",
        f"-r{dpi}",
        "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4",
        f"-sOutputFile={os.path.join(out_dir, 'slide_%02d.png')}",
        PDF_PATH,
    ]
    res2 = subprocess.run(gs_cmd, capture_output=True, text=True)
    if res2.returncode != 0:
        raise RuntimeError(f"Ghostscript failed: {res2.stderr}\n{res2.stdout}")

    slides = sorted(glob.glob(os.path.join(out_dir, "slide_*.png")))
    print(f"Rendered {len(slides)} slides to {out_dir}")
    for s in slides:
        with Image.open(s) as im:
            print(f"  {os.path.basename(s)}: {im.size}")
    return slides


def make_contact_sheet(slide_paths, out_path, cols=4, thumb_w=480, pad=20):
    if not slide_paths:
        return
    with Image.open(slide_paths[0]) as im0:
        aspect = im0.height / im0.width
    thumb_h = int(round(thumb_w * aspect))
    rows = math.ceil(len(slide_paths) / cols)
    label_h = 28
    sheet_w = cols * thumb_w + (cols + 1) * pad
    sheet_h = rows * (thumb_h + label_h) + (rows + 1) * pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (236, 240, 238))
    draw = ImageDraw.Draw(sheet)

    font = None
    for fpath in [
        "/System/Library/Fonts/Avenir Next.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]:
        if os.path.exists(fpath):
            try:
                font = ImageFont.truetype(fpath, 16)
                break
            except Exception:
                pass
    if font is None:
        font = ImageFont.load_default()

    for idx, sp in enumerate(slide_paths):
        r, c = divmod(idx, cols)
        x = pad + c * (thumb_w + pad)
        y = pad + r * (thumb_h + label_h + pad)
        with Image.open(sp) as im:
            thumb = im.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        # subtle 1px border
        draw.rectangle([x - 1, y - 1, x + thumb_w, y + thumb_h], outline=(180, 192, 188), width=1)
        sheet.paste(thumb, (x, y))
        draw.text((x + 4, y + thumb_h + 6), f"Slide {idx + 1:02d}", fill=(35, 50, 46), font=font)

    sheet.save(out_path, "PNG")
    print(f"Contact sheet saved: {out_path} ({sheet.size})")


if __name__ == "__main__":
    pptx = sys.argv[1] if len(sys.argv) > 1 else PPTX
    slides = render_pptx_to_pngs(pptx)
    make_contact_sheet(slides, os.path.join(OUT_DIR, "contact_sheet.png"))
