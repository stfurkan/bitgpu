"""The test pictures of the vision gates (scripts/verify-vision-live.mjs), drawn with
Pillow so they carry no licence and anyone can regenerate them. The PNGs are committed
(test-fixtures/vision/): the gate must see the same pixels everywhere.

  shapes-640x480   two flat shapes; both sides already multiples of 32 (no resize), 300 tokens
  shapes-256x192   the same drawing, 48 tokens (scripts/verify-t2.mjs, hosted CI)
  scene-768x768    a small landscape with texture, at the tower's native size, 576 tokens
  chart-500x333    a bar chart at an odd size: the tower resizes it to 512x320, 160 tokens
"""
import os

import numpy as np
from PIL import Image, ImageDraw

out = os.path.join(os.path.dirname(__file__), "..", "test-fixtures", "vision")
os.makedirs(out, exist_ok=True)

im = Image.new("RGB", (640, 480), (255, 255, 255))
d = ImageDraw.Draw(im)
d.rectangle([60, 80, 300, 400], fill=(220, 30, 30))
d.ellipse([360, 120, 600, 360], fill=(30, 60, 220))
im.save(os.path.join(out, "shapes-640x480.png"))
# the same drawing at 256x192 (48 tokens): the picture of the hosted model gate, whose fixture
# (test-fixtures/forward-t2-2b-gguf/vision*) has to stay small
im = Image.new("RGB", (256, 192), (255, 255, 255))
d = ImageDraw.Draw(im)
d.rectangle([24, 32, 120, 160], fill=(220, 30, 30))
d.ellipse([144, 48, 240, 144], fill=(30, 60, 220))
im.save(os.path.join(out, "shapes-256x192.png"))

rs = np.random.RandomState(7)
y = np.linspace(0, 1, 768)[:, None]
sky = np.stack([120 + 80 * y, 170 + 50 * y, 235 - 20 * y], -1) * np.ones((1, 768, 1))
im = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8))
d = ImageDraw.Draw(im)
d.ellipse([560, 70, 680, 190], fill=(250, 215, 60))                         # sun
d.rectangle([0, 520, 768, 768], fill=(70, 150, 70))                         # grass
d.rectangle([220, 380, 460, 560], fill=(150, 100, 60))                      # house
d.polygon([(200, 380), (340, 260), (480, 380)], fill=(170, 40, 40))         # roof
d.rectangle([310, 460, 370, 560], fill=(60, 40, 30))                        # door
d.rectangle([250, 410, 300, 450], fill=(200, 230, 250))                     # window
d.rectangle([90, 420, 110, 540], fill=(90, 60, 30))                         # tree trunk
d.ellipse([40, 320, 160, 440], fill=(30, 110, 40))                          # tree crown
a = np.asarray(im, np.float64)
a[520:] += np.repeat(np.repeat(rs.randn(31, 96, 1) * 14, 8, 0), 8, 1)             # grass texture, 8-pixel blocks
Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(os.path.join(out, "scene-768x768.png"))

im = Image.new("RGB", (500, 333), (245, 245, 245))
d = ImageDraw.Draw(im)
d.line([(50, 20), (50, 290), (470, 290)], fill=(40, 40, 40), width=3)
for i, (hgt, col) in enumerate([(120, (220, 60, 50)), (220, (60, 160, 80)), (170, (60, 90, 210)), (60, (240, 180, 40))]):
    d.rectangle([90 + i * 95, 290 - hgt, 150 + i * 95, 288], fill=col)
im.save(os.path.join(out, "chart-500x333.png"))
print("wrote", sorted(os.listdir(out)))
