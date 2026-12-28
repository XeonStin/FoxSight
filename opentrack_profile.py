"""Build a separate opentrack profile. Never overwrite a selected or existing profile."""
import struct
from pathlib import Path

from flight import DEFAULT_PORT

CURVES = {
    'yaw': [(2, 1), (6, 8), (15, 39), (25, 88), (35, 140), (45, 180)],
    'pitch': [(2, 1), (6, 8), (15, 36), (25, 70), (30, 90)],
}


def points(values):
    # Qt QSettings stores a custom QList<QPointF> in a big-endian QVariant.
    data = struct.pack('>II', 127, 15) + b'QList<QPointF>\x00' + struct.pack('>I', len(values))
    data += b''.join(struct.pack('>dd', x, y) for x, y in values)
    return '@Variant(' + ''.join(f'\\x{b:02x}' for b in data) + ')'


def profile(port=DEFAULT_PORT, loopback=None):
    text = f'''[migrations]
last-migration-at=20220126_00~

[modules]
tracker-dll=udp
filter-dll=
protocol-dll={'udp' if loopback else 'freetrack'}

[udp-tracker]
port={port}
add-yaw=0
add-pitch=0
add-roll=0

[opentrack-ui]
x-source-index=6
y-source-index=6
z-source-index=6
yaw-source-index=3
pitch-source-index=4
roll-source-index=6
neck-enable=false
center-at-startup=false
keycode-center=
keycode-toggle=

[opentrack-mappings]
yaw-max-value=45
pitch-max-value=30
'''
    for axis, curve in CURVES.items():
        text += f'\n[spline-{axis}]\npoints={points(curve)}\n'
    if loopback:
        text += f'\n[udp-proto]\nip1=127\nip2=0\nip3=0\nip4=1\nport={loopback}\n'
    return text


def install(directory):
    dest = Path(directory) / 'DCS-FoxSight.ini'
    with dest.open('x', encoding='ascii') as f:
        f.write(profile())
    return dest
