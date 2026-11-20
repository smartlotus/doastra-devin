"""Build the original C2C bridge icon without changing the GUI executable."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
SCALE = 4
SIZE = 256
image = Image.new("RGBA", (SIZE * SCALE, SIZE * SCALE), (0, 0, 0, 0))
draw = ImageDraw.Draw(image)


def box(values):
    return tuple(value * SCALE for value in values)


draw.rounded_rectangle(box((12, 12, 244, 244)), radius=58 * SCALE, fill="#11243A")
draw.rounded_rectangle(
    box((18, 18, 238, 238)), radius=53 * SCALE, outline="#27445F", width=3 * SCALE
)

# Two local endpoints connected through a brighter central bridge.
draw.line(box((65, 135, 126, 96, 191, 135)), fill="#31D5C0", width=17 * SCALE, joint="curve")
for x, y in ((65, 135), (191, 135)):
    draw.ellipse(box((x - 26, y - 26, x + 26, y + 26)), fill="#EAF7F9")
    draw.ellipse(box((x - 12, y - 12, x + 12, y + 12)), fill="#11243A")

draw.rounded_rectangle(box((111, 75, 141, 105)), radius=8 * SCALE, fill="#31D5C0")
font_path = Path("C:/Windows/Fonts/seguisb.ttf")
if font_path.exists():
    font = ImageFont.truetype(str(font_path), 32 * SCALE)
    draw.text((128 * SCALE, 205 * SCALE), "C2C", fill="#EAF7F9", font=font, anchor="mm")

image = image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
image.save(ROOT / "C2CControl.png")
image.save(ROOT / "C2CControl.ico", format="ICO", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
