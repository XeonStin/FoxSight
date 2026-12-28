"""Windows flight entry point; --self-test never opens a camera or UDP socket."""
from pathlib import Path
import sys

import cockpit


def self_test():
    import tkinter as tk
    import numpy as np
    from PIL import Image, ImageTk
    import cameras
    import cv2_enumerate_cameras.windows_backend  # Verify the bundled native extension.
    from flight import FlightPose
    from tracking import Tracker

    directory = Path(sys.executable).parent
    for filename in ('Flight.txt', 'DCS-FoxSight.ini'):
        if not (directory / filename).is_file():
            raise FileNotFoundError(filename)
    if not cameras.devices():
        raise RuntimeError('Camera selector unavailable')
    tracker = Tracker()
    tracker.update(np.zeros((480, 640), np.uint8), 0.)
    control = FlightPose()
    control.calibrate(0.)
    for frame in range(61):
        control.update(frame / 30., np.eye(3))
    if control.center is None:
        raise RuntimeError('Offline calibration failed')
    control.toggle()
    control.toggle()
    window = tk.Tk()
    window.withdraw()
    try:
        ui = cockpit.Cockpit(window)
        preview = ImageTk.PhotoImage(Image.new('RGB', (480, 360)))
        ui.screen.itemconfig(ui.photo_id, image=preview)
        window.update_idletasks()
    finally:
        window.destroy()


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    else:
        cockpit.main()
