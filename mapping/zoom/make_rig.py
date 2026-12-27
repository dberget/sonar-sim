"""Writes rig.npz, the hardware constants zoom.py and zoom12.py load: receiver positions, sender drive, noise and absorption, all taken from ../../arrays.
Rebuilt from the array study's own code, because the original file was not kept. Usage: python make_rig.py"""
import os, sys
import numpy as np
os.environ['SONAR_FORWARD'] = '1'; os.environ['SONAR_VIEW'] = 'A'   # the forward-weighted 1,040 kHz sender
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', '..', 'arrays'))
import transmit468 as t
from sunflower468 import geometry

if __name__ == '__main__':
    rx = geometry('180x32@256')
    np.savez(os.path.join(H, 'rig.npz'), rx=rx, F=t.F, U=t.U, drive=t.DRIVE, alpha=t.ALPHA, sigma=t.SIGMA, DIlin=t.directivity())
    print(len(rx), 'receivers,', len(t.U), 'senders,', round(t.F / 1e3), 'kHz, noise', t.SIGMA)
