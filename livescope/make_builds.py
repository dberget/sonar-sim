"""Writes one JSON per unit: every element's place, size, facing and wiring, plus the shell it must fit in. The simulator (elements.py) reads only these files.
Housing frame, mm: x = across the fan (housing width), y = along the length, toward the end without the cable, z = down. Origin: middle of the length and width, at the bottom face."""
import json, math, os

PX = 161.7 / 675                                       # mm per pixel: Garmin's down-view drawing (LVS34 ice manual, page 3, 300 dpi) is 675 px long. Height check: 77.5 / 324 = 0.2392, against 0.2396 here
OUT = [(265, 382), (868, 384), (897, 435), (868, 452), (883, 605), (897, 706), (222, 706), (250, 450), (250, 392)]   # the housing's outline on that drawing
mm = lambda p: [round((p[0] - 559.5) * PX, 2), round((p[1] - 706) * PX, 2)]
WALL, WINDOW = 2.5, 1.5                                # guess: plastic wall, and window in front of the elements


def strip(name, n, pitch, tilt, x, face_mid, wide, deep, fill=.9):
    """One straight strip. tilt (degrees) turns its straight-ahead from straight down toward +y. face_mid: (y, z) of the middle of its window on the shell."""
    t = math.radians(tilt); ahead = (0., math.sin(t), math.cos(t)); along = (0., math.cos(t), -math.sin(t)); E = []
    for i in range(n):
        s = (i - (n - 1) / 2) * pitch; E.append(dict(array=name, index=i, wire=f'{name}-phase{i % 4 * 90}', pos=[x, round(face_mid[0] + along[1] * s - ahead[1] * WINDOW, 4), round(face_mid[1] + along[2] * s - ahead[2] * WINDOW, 4)], ahead=[0., round(ahead[1], 6), round(ahead[2], 6)], along=[0., round(along[1], 6), round(along[2], 6)], size_along=round(pitch * fill, 4), size_across=wide, depth=deep))
    return E


def lvs(name, n, pitch, shell, outline, rib, wide, faces, labels):
    T = [(-22.5, -rib, faces[0]), (0., 0., faces[1]), (22.5, rib, faces[2])]; return dict(name=name, band_Hz=[530e3, 1100e3], shell_mm=shell, outline_yz_mm=outline, wall_mm=WALL, window_mm=WINDOW, sender='same elements', labels=labels, elements=[e for a, (t, x, m) in zip('ABC', T) for e in strip(a, n, pitch, t, x, m, wide, 8.)])


if __name__ == '__main__':
    os.makedirs('builds', exist_ok=True); o = [mm(p) for p in OUT]
    a, b = mm((250, 455)), mm((865, 705)); mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]     # the near strip's window line on the drawing; the far strip is its mirror image
    L = {'shell 161.7 x 77.5 x 47.8 mm (L x H x W)': 'stated, Garmin install manual. The drawing shows it leaves out the cable boot and knob', '3 strips, 156 each, 146 mm, X-configuration': 'stated, Garmin catalogue page 5', 'tilt 22.5 degrees': 'measured on Garmin\'s drawing: 22.51, 22.52, 22.53', 'where each window sits': 'measured on the same drawing, 0.24 mm per pixel', 'strips side by side across the width, 15 mm apart': 'worked out: 47.8 / 3 = 15.9 mm each, less walls', 'element length across the fan 4.7 mm': 'worked out from the 20 degree view at 800 kHz', 'wiring: 4 phases per strip': 'worked out', 'wall 2.5, window 1.5, depth with backing 8 mm, 90% ceramic': 'guess'}
    json.dump(lvs('LVS34', 156, 146 / 156, [161.7, 77.5, 47.8], o, 15., 4.7, [(-mid[0], mid[1]), (0., 0.), (mid[0], mid[1])], L), open('builds/lvs34.json', 'w'), indent=0)
    s = [136.4, 96.5, 44.5]; box = [[-s[0] / 2, -s[1]], [s[0] / 2, -s[1]], [s[0] / 2, 0], [-s[0] / 2, 0]]; h = 45 * math.sin(math.radians(22.5)) + 2
    json.dump(lvs('LVS32', 96, 146 / 156, s, box, 14., 4.7, [(0., -h), (0., 0.), (0., -h)], {'3 arrays of 96': 'published sheet, seen on a reseller page', 'shell': 'manual mirror seen in a search result, not read on a Garmin page', 'pitch': 'worked out: same band and view as the LVS34', 'layout': 'guess: copied from the LVS34. One sheet may say the LVS32 is not an X', 'outline': 'guess: plain box'}), open('builds/lvs32.json', 'w'), indent=0)
    q = math.radians(80.); sq = lambda i, x, z: dict(array='row', index=i, wire=f'ch{i}', pos=[x, 0., z], ahead=[0., 0., 1.], along=[0., 1., 0.], size_along=8., size_across=8., depth=8.)
    json.dump(dict(name='ours: 6 squares in a row', band_Hz=[420e3, 480e3], shell_mm=None, outline_yz_mm=None, wall_mm=0, window_mm=0, sender=dict(sq(0, 0., 0.), array='sender', pos=[0., -10., 0.]), labels={'6 squares, 8 mm, 8.5 mm apart': '../mapping/row.py', 'sender 10 mm above the row': 'guess, so the parts do not overlap'}, elements=[sq(i, (i - 2.5) * 8.5, 0.) for i in range(6)]), open('builds/ours6.json', 'w'), indent=0); print('written', os.listdir('builds'))
