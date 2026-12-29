"""Windows flight entry point; --self-test creates no windows, camera streams or sockets."""
from pathlib import Path
import sys

import cockpit


def self_test():
    import tkinter as tk
    import numpy as np
    import cameras
    import cv2_enumerate_cameras.windows_backend  # Verify the bundled native extension.
    from tempfile import TemporaryDirectory
    from flight import FlightPose
    from tracking import Tracker
    from presets import Profile, save_profile, load_profile
    from smoothing import Tuning
    import calibration

    with TemporaryDirectory() as folder:
        path = Path(folder) / '测试 预设.foxsight.json'
        profile = Profile(Tuning(.65, .115, .9), 30.)
        save_profile(path, profile)
        if load_profile(path) != profile or not calibration.CANDIDATES:
            raise RuntimeError('Calibration preset self-test failed')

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
    # Exercise the bundled panorama, Tcl and image bridge without mapping a window.
    from scene import Scene, map_angles
    from tracking import Pose
    from wizard import PreviewFeed, chart_half_range
    import winpanorama, windib  # Check native module packaging, never create a window/DC.
    import PIL._imagingtk
    feed = PreviewFeed()
    feed.offer(*calibration._preview_frame(np.zeros((480, 640), np.uint8), Pose(), calibration.Guide()))
    sample = feed.take()
    if (sample.rgb.shape != (240, 320, 3) or sample.angles is not None
            or chart_half_range(calibration.DIAG_CENTER_RADIUS) < 5.):
        raise RuntimeError('Calibration preview self-test failed')
    tk.Tcl().eval('info patchlevel')
    scene = Scene()
    front = scene.render(0, 0, 90, 640, 360)
    rear = scene.render(*map_angles(45, 0), 90, 640, 360)
    if (front.shape != (360, 640, 3) or front.dtype != np.uint8
            or not front.any() or np.array_equal(front, rear)):
        raise RuntimeError('Head view self-test failed')


def gui_test():
    """Visible widget checks only for an explicitly requested desktop run."""
    import tkinter as tk
    from tempfile import TemporaryDirectory
    from PIL import Image, ImageTk
    import wizard

    window = tk.Tk()
    window.withdraw()
    try:
        with TemporaryDirectory() as folder:
            cockpit.PREFS = Path(folder) / 'flight-settings.json'
            ui = cockpit.Cockpit(window)
            manager = wizard.PresetWindow(window, camera_id='offline', camera_label='离线自检',
                                          prefs=cockpit.PREFS)
            manager.show_prepare()
            manager.close()
            view = ui.open_headview()
            if view is None:
                raise RuntimeError(ui.note['text'])
            try:
                view.withdraw()
                snapshot = ui.view_snapshot()
                if (view.transient() or snapshot['running'] or snapshot['pose'] is not None
                        or ui.start_btn['state'] == 'disabled' or ui.combo['state'] == 'disabled'):
                    raise RuntimeError('Head view must not acquire or lock tracking')
                view.set_readouts(False)
            finally:
                view.close()
            if ui.headview_window is not None or not view.closed or ui.running:
                raise RuntimeError('Head view cleanup failed')
        preview = ImageTk.PhotoImage(Image.new('RGB', (480, 360)))
        ui.screen.itemconfig(ui.photo_id, image=preview)
        window.update_idletasks()
    finally:
        window.destroy()


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        try:
            self_test()
        except Exception:
            # PyInstaller's windowed bootloader otherwise shows a modal traceback.
            if sys.stderr is not None:
                import traceback
                traceback.print_exc()
            sys.exit(1)
    elif sys.argv[1:] == ['--gui-test']:
        gui_test()
    else:
        cockpit.main()
