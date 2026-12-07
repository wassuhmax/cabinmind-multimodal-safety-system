"""Build a visual sheet for manual review of evaluation errors."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "errors",
        type=Path,
        nargs="?",
        default=ROOT / "outputs" / "errors_test.jsonl",
    )
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=ROOT / "outputs" / "errors_test_contact_sheet.jpg",
    )
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.errors.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cell_width, image_height, label_height = 320, 260, 70
    columns = 2
    lines = (len(rows) + columns - 1) // columns
    sheet = Image.new("RGB", (cell_width * columns, (image_height + label_height) * lines), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for index, row in enumerate(rows):
        x = (index % columns) * cell_width
        y = (index // columns) * (image_height + label_height)
        with Image.open(row["image"]) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            image.thumbnail((cell_width, image_height))
            canvas = Image.new("RGB", (cell_width, image_height), "#222222")
            canvas.paste(image, ((cell_width - image.width) // 2, (image_height - image.height) // 2))
            sheet.paste(canvas, (x, y))
        text = (
            f"{row['id']}\n"
            f"true={row['true_state']}  pred={row['pred_state']}\n"
            f"risk: {row['true_risk']} -> {row['pred_risk']}"
        )
        draw.multiline_text((x + 6, y + image_height + 5), text, fill="black", font=font, spacing=3)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, quality=92)
    print(args.output)
