"""Offline integration check using a single public test picture, never the webcam."""
import argparse
import json
from pathlib import Path
import tempfile
import threading
from unittest.mock import patch

import cv2 as cv
import numpy as np

import recording
from benchmark import benchmark


class Console:
    def event(self, name, value):
        if name == 'report':
            self.report = value
        elif '1 / ' in value and ' 1 / ' in value:
            print(value, flush=True)


def run(path):
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    frame = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
    if frame is None:
        raise ValueError('Invalid image')
    frame = cv.resize(frame, (480,480), interpolation=cv.INTER_AREA)
    frame = cv.copyMakeBorder(frame, 0, 0, 80, 80, cv.BORDER_REPLICATE)
    with tempfile.TemporaryDirectory() as temp, patch.object(recording, 'DATA', Path(temp)):
        rec = recording.Recording({'source': 'synthetic'}, {}, np.eye(3))
        for i in range(720):
            rot = 0 if i < 600 else np.sin((i - 600)/19) * 12
            mat = cv.getRotationMatrix2D((320, 240), rot, 1.)
            rec.append(i/60, cv.warpAffine(frame, mat, (640, 480), borderMode=cv.BORDER_REPLICATE))
        rec.close(False)
        console = Console()
        benchmark(console, rec.folder, threading.Event())
        print((console.report / 'report.txt').read_text(encoding='utf-8-sig'))
        runs = json.loads((console.report / 'report.json').read_text(encoding='utf8'))['runs']
        assert len(runs) == 4
        for name, report in runs.items():
            assert 'error' not in report and report['lost_pct'] < 10, name
            csv = np.genfromtxt(console.report / name / 'angles.csv', delimiter=',', names=True)
            assert len(csv) == 720 and np.nanmax(np.abs(csv['raw_roll'])) > 5, name
            expected = -12*np.sin(np.arange(120)/19)
            valid = np.isfinite(csv['raw_roll'][600:])
            corr = np.corrcoef(expected[valid], csv['raw_roll'][600:][valid])[0, 1]
            print(f'{name} roll correlation: {corr:.3f}')
            assert corr > .90, name
            assert (console.report / name / 'angles.png').is_file()
            video = cv.VideoCapture(str(console.report / name / 'overlay.avi'))
            assert int(video.get(cv.CAP_PROP_FRAME_COUNT)) == 720
            video.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('image', type=Path)
    run(parser.parse_args().image)
