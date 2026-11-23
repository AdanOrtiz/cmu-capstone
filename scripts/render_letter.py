"""Render a letter (fixture id or text file) into a JPEG "photo" you can upload in the elder view or via /mail.

Usage:
  python scripts/render_letter.py routine_appt_1 /tmp/appt.jpg
  python scripts/render_letter.py my_letter.txt /tmp/my_letter.jpg --rotate 10 --blur 2
  python scripts/render_letter.py routine_bill_1 /tmp/dark.jpg --brightness 0.2
"""
import argparse
from pathlib import Path

from mailassistant.evalkit import FIXTURES
from mailassistant.imagekit import render_letter


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="fixture id (e.g. routine_appt_1) or path to a .txt file")
    ap.add_argument("out", help="output .jpg path")
    ap.add_argument("--blur", type=float, default=0.0, help="gaussian blur radius, e.g. 6")
    ap.add_argument("--rotate", type=float, default=0.0, help="degrees, e.g. 14")
    ap.add_argument("--brightness", type=float, default=1.0, help="below 1 simulates low light, e.g. 0.2")
    ap.add_argument("--crop-bottom", type=float, default=None, help="fraction cut off the bottom, e.g. 0.6")
    args = ap.parse_args()
    src = Path(args.source)
    if not src.is_file():
        src = FIXTURES / f"{args.source}.txt"
    out = render_letter(src.read_text(), args.out, blur=args.blur, rotate=args.rotate, brightness=args.brightness,
                        crop_bottom=args.crop_bottom)
    print(out)


if __name__ == "__main__":
    main()
