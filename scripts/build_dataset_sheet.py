"""Build a contact sheet to manually inspect a JSONL image dataset."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=40)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: args.limit]

    cell_width, image_height, label_height = 360, 210, 50
    columns = 4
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
        label = (
            f"{row.get('source_behavior', row['answer']['driver_state'])} | "
            f"{row.get('camera_view', '-') }\n{Path(row['image']).name}"
        )
        draw.multiline_text((x + 5, y + image_height + 4), label, fill="black", font=font)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, quality=90)
    print(args.output)


if __name__ == "__main__":
    main()
