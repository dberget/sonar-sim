"""Caption layers and the closing card (the simulator's own screen, ../simulated_lvs34.png) for the LVS34 video. Usage: python captions.py <folder>"""
import os, sys
from PIL import Image, ImageDraw, ImageFont
H = os.path.dirname(os.path.abspath(__file__)); O = sys.argv[1]; F = '/System/Library/Fonts/Avenir Next.ttc'; big, small = ImageFont.truetype(F, 46, index=2), ImageFont.truetype(F, 28, index=5)


def words(im, a, b, x=110):
    d = ImageDraw.Draw(im); d.text((x, 76), a, font=big, fill=(240, 244, 248, 255)); d.text((x, 140), b, font=small, fill=(160, 178, 194, 255))


T = [('LiveScope Plus LVS34', 'Our model, worked out from published specs and drawings. Not a Garmin image'),
     ('Three strips, crossed at 22.5 degrees', '146 mm long each, side by side in the shell'),
     ('156 elements in each strip', '0.94 mm apart, 468 in all'),
     ('Each strip covers two slices', 'Likely wiring, not proven. Beam length and order are for show'),
     ('Six slices make the 135 degree fan', 'Colors show which strip covers which slice')]
for i, (a, b) in enumerate(T): im = Image.new('RGBA', (1920, 1080)); words(im, a, b, 1240 if i == 2 else 110); im.save(f'{O}/cap{i}.png')
s = Image.open(f'{H}/../simulated_lvs34.png').convert('RGB'); s = s.crop((85, 43, 1405, 374)); w = 1700; s = s.resize((w, round(s.height * w / s.width)), Image.LANCZOS)
c = Image.new('RGB', (1920, 1080), (8, 16, 24)); c.paste(s, (110, 300)); words(c, 'What it would see, simulated', 'One ping: bait school, two stumps, mud bottom. 88 feet across'); c.save(f'{O}/card.png')
