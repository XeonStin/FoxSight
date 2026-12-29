"""Perspective view from a fixed seat, with positive yaw right and pitch down."""
from math import copysign
from pathlib import Path

import cv2 as cv
import numpy as np

from opentrack_profile import CURVES


# The preview shares the example profile's endpoints, not its intermediate knots.
VIEW_LIMITS = (CURVES['yaw'][-1], CURVES['pitch'][-1])


def map_angles(yaw, pitch):
    return tuple(copysign(min(abs(angle) / head_max, 1.) * view_max, angle)
                 for angle, (head_max, view_max) in zip((yaw, pitch), VIEW_LIMITS))


class Scene:
    def __init__(self):
        path = Path(__file__).with_name('assets') / 'valley.jpg'
        image = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)
        if image is None or image.shape[1] != 2 * image.shape[0]:
            raise ValueError('座舱全景资源损坏，请重新解压完整便携包。')
        self.image = cv.cvtColor(image, cv.COLOR_BGR2RGB, dst=image)
        self.size = None

    def _grid(self, width, height, fov):
        self.size = (width, height, fov)
        # Rotate a pinhole ray grid, not a rectangular crop of the panorama.
        # Sample the smooth angle field at a lower resolution than the texture.
        w, h = max(16, (width+5)//6), max(16, (height+5)//6)
        half = np.tan(np.deg2rad(fov * .5))
        x = (2 * (np.arange(w, dtype=np.float32) + .5) / w - 1) * half
        y = (2 * (np.arange(h, dtype=np.float32) + .5) / h - 1) * half * height / width
        self.x, self.y = np.meshgrid(x, y)
        self.last_pitch = None

    def render_bounded(self, yaw, pitch, fov, width, height):
        # Native presentation scales this frame without a full-screen Python buffer.
        scale = min(1., (720_000 / (width * height)) ** .5)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        return self._project(yaw, pitch, fov, w, h)

    def render(self, yaw, pitch, fov, width, height):
        frame = self.render_bounded(yaw, pitch, fov, width, height)
        if frame.shape[:2] != (height, width):
            return cv.resize(frame, (width, height))
        return frame

    def _project(self, yaw, pitch, fov, width, height):
        if self.size != (width, height, fov):
            self._grid(width, height, fov)
        h, w = self.image.shape[:2]
        if self.last_pitch != pitch:
            rad = np.deg2rad(pitch)
            c, s = float(np.cos(rad)), float(np.sin(rad))
            y, z = s + self.y*c, c - self.y*s
            lon = np.arctan2(self.x, z) * (w / (2*np.pi))
            lat = np.arctan2(y, np.hypot(self.x, z)) * (h / np.pi) + h/2
            self.u = cv.resize(lon, (width, height))
            self.v = cv.resize(lat, (width, height))
            # At a pole, longitude jumps between +/-180 in the centre column.
            # Recompute the narrow singular strip instead of smearing across it.
            if z.min() <= .03:
                left, right = max(0, width//2-12), min(width, width//2+12)
                scale = 2*np.tan(np.deg2rad(fov*.5)) / width
                xx = (np.arange(left, right)+.5-width/2)*scale
                yy = (np.arange(height)[:, None]+.5-height/2)*scale
                zz = c - yy*s
                self.u[:, left:right] = np.arctan2(xx, zz) * (w/(2*np.pi))
                self.v[:, left:right] = np.arctan2(s+yy*c, np.hypot(xx, zz)) * (h/np.pi) + h/2
            np.clip(self.v, 0, h-1, out=self.v)
            self.last_pitch = pitch
        offset = ((yaw + 180) % 360) * (w / 360)
        return cv.remap(self.image, self.u + offset, self.v, cv.INTER_LINEAR,
                        borderMode=cv.BORDER_WRAP)
