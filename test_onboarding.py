"""Windowless tests for first-run onboarding; no Tk root is ever created."""
from __future__ import annotations

import json
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import MagicMock, patch

import cockpit
import presets

CONFIG = {"port": 4242, "signs": [-1, 1, 1], "name": "one_euro", "camera_id": "usb:1"}


def marker_for(prefs):
    return Path(prefs).with_name("onboarding.json")


def run_main(prefs):
    window, ui = MagicMock(name="window"), MagicMock(name="ui")
    fake_tk, fake_ctypes = MagicMock(name="tk"), MagicMock(name="ctypes")
    fake_tk.Tk.return_value = window
    cockpit_cls = MagicMock(name="Cockpit", return_value=ui)
    with patch.object(cockpit, "PREFS", prefs), \
            patch.object(cockpit, "tk", fake_tk), \
            patch.object(cockpit, "ctypes", fake_ctypes), \
            patch.object(cockpit, "Cockpit", cockpit_cls):
        cockpit.main()
    return window, ui, fake_tk, fake_ctypes, cockpit_cls


class FakeWidget:
    def __init__(self):
        self.options = {}
        self.master = MagicMock()
        self.pack_calls = []
        self.pack_forget_calls = 0

    def config(self, **options):
        self.options.update(options)

    configure = config

    def cget(self, key):
        return self.options.get(key, "")

    def pack(self, **options):
        self.pack_calls.append(dict(options))

    def pack_forget(self):
        self.pack_forget_calls += 1


def make_window():
    """A display-less Cockpit carrying only what poll/open_headview need."""
    window = object.__new__(cockpit.Cockpit)
    window.root = MagicMock()
    window.running = window.closing = window.destroyed = False
    window.headview_active = window.recenter_prompt = False
    window.headview_window = window.keys = window.active_camera = None
    window.cancel, window.preview, window.events = Event(), Event(), Queue()
    window.onboarding_step = 0
    window.onboarding_targets = ()
    window.onboarding_visible = window.camera_ready = window.has_center = False
    for name in ("state", "rate", "angles", "note", "picker", "start_btn", "help",
                 "center_btn", "pause_btn", "headview_btn", "onboarding",
                 "onboarding_progress", "onboarding_title", "onboarding_body",
                 "onboarding_prev", "onboarding_next_btn"):
        setattr(window, name, FakeWidget())
    return window


class OnboardingTests(unittest.TestCase):
    def setUp(self):
        for patcher in (
                patch("_tkinter.create", side_effect=AssertionError("No Tk")),
                patch.object(cockpit.messagebox, "showerror"),
                patch.object(cockpit, "fly",
                             side_effect=AssertionError("No camera session")),
                patch.object(cockpit.headview, "HeadView",
                             side_effect=AssertionError("No headview window"))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def poll_event(self, ui, name, payload):
        ui.event(name, payload)
        ui.poll()

    def emit_state(self, ui, *, center=True, notice="", paused=False,
                   value=(2.5, -1.5), state="跟踪中", fps=60.0, packets=1):
        payload = (state, (bool(center), bool(paused), notice), float(fps), packets,
                   value if center else None)
        self.poll_event(ui, "state", payload)

    def reach_headview_step(self, ui):
        ui.show_onboarding()
        ui.running = True
        self.poll_event(ui, "ready", "640×480 · 60 FPS")
        self.emit_state(ui, center=True, notice="")
        self.assertEqual(ui.onboarding_step, 2)

    def test_inline_navigation_skip_replay_and_finish_do_not_touch_tracking(self):
        ui = make_window()
        ui.running = ui.camera_ready = ui.has_center = True
        ui.start = MagicMock()
        ui.visibility = MagicMock()
        with patch.object(cockpit, 'mark_onboarding_seen') as mark:
            ui.show_onboarding()
            self.assertEqual(ui.onboarding_step, 0)
            self.assertEqual(ui.onboarding_title.cget('text'),
                             ui.ONBOARDING_STEPS[0][0])
            ui.onboarding_forward()
            ui.onboarding_forward()
            self.assertEqual(ui.onboarding_step, 2)
            self.assertEqual(ui.onboarding_title.cget('text'),
                             ui.ONBOARDING_STEPS[2][0])
            self.assertEqual(ui.onboarding_next_btn.cget('text'), '下一步')
            ui.onboarding_forward()
            self.assertEqual(ui.onboarding_step, 3)
            self.assertEqual(ui.onboarding_next_btn.cget('text'), '完成')
            ui.onboarding_previous()
            self.assertEqual(ui.onboarding_step, 2)
            ui.show_onboarding()
            self.assertEqual(ui.onboarding_step, 0)
            ui.finish_onboarding()
            mark.assert_called_once_with()
            ui.start.assert_not_called()
            ui.visibility.assert_not_called()
            self.assertEqual(ui.onboarding.pack_forget_calls, 1)

    def test_highlight_moves_between_frames_and_never_boxes_stop(self):
        ui = make_window()
        ui.show_onboarding()
        ui.picker.master.configure.assert_called_with(bg=cockpit.GUIDE)
        ui.start_btn.master.configure.assert_called_with(bg=cockpit.GUIDE)
        ui.running = True
        ui._render_onboarding()
        ui.start_btn.master.configure.assert_called_with(bg=cockpit.BG)
        self.assertEqual(ui.onboarding_targets, (ui.picker,))
        previous = ui.picker
        for target in (ui.center_btn, ui.headview_btn, ui.help):
            ui.onboarding_forward()
            previous.master.configure.assert_called_with(bg=cockpit.BG)
            target.master.configure.assert_called_with(bg=cockpit.GUIDE)
            self.assertEqual(ui.onboarding_targets, (target,))
            previous = target
        with patch.object(cockpit, 'mark_onboarding_seen'):
            ui.finish_onboarding()
        ui.help.master.configure.assert_called_with(bg=cockpit.BG)
        self.assertFalse(ui.onboarding_targets)
        ui.pause_btn.master.configure.assert_not_called()

    def test_cancelled_session_does_not_advance(self):
        ui = make_window()
        ui.show_onboarding()
        ui.running = True
        ui.cancel.set()
        self.poll_event(ui, 'ready', '')
        self.assertEqual(ui.onboarding_step, 0)
        ui.onboarding_forward()
        self.emit_state(ui)
        self.assertEqual(ui.onboarding_step, 1)

    def test_opentrack_guide_is_opened_on_demand_and_reused(self):
        ui = make_window()
        ui.closing = False
        ui.root = MagicMock(name='root')
        ui.guide_window = None
        created = MagicMock(name='guide')
        created.closed = False
        created.winfo_exists.return_value = True
        with patch.object(cockpit, 'GuideWindow', return_value=created) as cls:
            self.assertIs(ui.open_opentrack_guide(), created)
            cls.assert_called_once_with(
                ui.root, cockpit.ROOT / 'assets' / 'opentrack', cockpit.help_path())
            self.assertIs(ui.open_opentrack_guide(), created)
        created.lift.assert_called_once_with()

    def test_opentrack_guide_closed_or_unavailable_reopens_or_reports(self):
        ui = make_window()
        ui.closing = False
        ui.root = MagicMock(name='root')
        ui.guide_window = MagicMock(name='closed-guide')
        ui.guide_window.closed = True
        created = MagicMock(name='new-guide')
        created.closed = False
        with patch.object(cockpit, 'GuideWindow', return_value=created) as cls:
            self.assertIs(ui.open_opentrack_guide(), created)
            cls.assert_called_once()
        created.closed = True
        with patch.object(cockpit, 'GuideWindow', side_effect=RuntimeError('bad image path')):
            self.assertIsNone(ui.open_opentrack_guide())
        self.assertEqual(ui.note.cget('text'), '无法打开 opentrack 图解：bad image path')

    def test_optional_personal_calibration_is_explained_before_capture(self):
        step = cockpit.Cockpit.ONBOARDING_STEPS[0][1]
        self.assertIn('个性化校准 / 预设…', step)
        self.assertIn('完全可选', step)

    def test_poll_ready_advances_to_calibration_step(self):
        ui = make_window()
        ui.show_onboarding()
        ui.running = True
        self.poll_event(ui, "stream", "640×480 · 60 FPS")
        self.assertEqual(ui.onboarding_step, 0)
        self.poll_event(ui, "ready", "640×480 · 60 FPS")
        self.assertEqual(ui.onboarding_step, 1)
        self.assertEqual(ui.onboarding_title.cget("text"), ui.ONBOARDING_STEPS[1][0])
        self.assertEqual(ui.onboarding_next_btn.cget("text"), "下一步")
        self.poll_event(ui, "ready", "640×480 · 60 FPS")
        self.assertEqual(ui.onboarding_step, 1)

    def test_poll_error_does_not_advance_onboarding(self):
        ui = make_window()
        ui.show_onboarding()
        ui.running = True
        self.poll_event(ui, "stream", "640×480 · 60 FPS")
        self.poll_event(ui, "error", "无法打开相机")
        self.assertEqual(ui.onboarding_step, 0)
        self.poll_event(ui, "ready", "640×480 · 60 FPS")
        self.assertEqual(ui.onboarding_step, 1)
        self.poll_event(ui, "error", "相机已断开")
        self.assertEqual(ui.onboarding_step, 1)

    def test_poll_state_advances_after_first_clean_center_only(self):
        ui = make_window()
        ui.show_onboarding()
        ui.running = True
        self.poll_event(ui, "ready", "640×480 · 60 FPS")
        self.emit_state(ui, center=False, notice="", state="未检测到人脸")
        self.assertEqual(ui.onboarding_step, 1)
        self.emit_state(ui, center=True, notice="校准失败：请保持静止",
                        state="等待校准")
        self.assertEqual(ui.onboarding_step, 1)
        self.emit_state(ui, center=True, notice="", state="跟踪中")
        self.assertEqual(ui.onboarding_step, 2)
        self.assertEqual(ui.onboarding_title.cget("text"), ui.ONBOARDING_STEPS[2][0])
        self.assertEqual(ui.onboarding_next_btn.cget("text"), "下一步")
        self.emit_state(ui, center=True, notice="", state="跟踪中")
        self.assertEqual(ui.onboarding_step, 2)

    def test_headview_open_reaches_final_step_and_manual_finish(self):
        ui = make_window()
        self.reach_headview_step(ui)
        view = MagicMock(name="headview")
        view.winfo_exists.return_value = True
        with patch.object(cockpit, "mark_onboarding_seen") as mark, \
                patch.object(cockpit.headview, "HeadView", return_value=view) as cls:
            self.assertIs(ui.open_headview(), view)
            cls.assert_called_once()
            self.assertTrue(ui.headview_active)
            self.assertEqual(ui.onboarding_step, 3)
            self.assertEqual(ui.onboarding_title.cget("text"), ui.ONBOARDING_STEPS[3][0])
            self.assertEqual(ui.onboarding_next_btn.cget("text"), "完成")
            self.poll_event(ui, "ready", "640×480 · 60 FPS")
            self.emit_state(ui, center=True, notice="", state="跟踪中")
            self.assertEqual(ui.onboarding_step, 3)
            self.assertEqual(ui.onboarding.pack_forget_calls, 0)
            mark.assert_not_called()
            ui.onboarding_forward()
            mark.assert_called_once_with()
            self.assertEqual(ui.onboarding.pack_forget_calls, 1)
            self.assertEqual(len(ui.onboarding.pack_calls), 1)

    def test_raising_existing_headview_reaches_final_step(self):
        ui = make_window()
        self.reach_headview_step(ui)
        existing = MagicMock(name="existing-headview")
        existing.winfo_exists.return_value = True
        ui.headview_window = existing
        with patch.object(cockpit.headview, "HeadView") as cls:
            self.assertIs(ui.open_headview(), existing)
            cls.assert_not_called()
        existing.deiconify.assert_called_once_with()
        existing.lift.assert_called_once_with()
        self.assertEqual(ui.onboarding_step, 3)
        self.assertEqual(ui.onboarding_title.cget("text"), ui.ONBOARDING_STEPS[3][0])

    def test_failed_headview_open_stays_then_retry_advances(self):
        ui = make_window()
        self.reach_headview_step(ui)
        with patch.object(cockpit.headview, "HeadView",
                          side_effect=RuntimeError("missing component")):
            self.assertIsNone(ui.open_headview())
        self.assertIsNone(ui.headview_window)
        self.assertFalse(ui.headview_active)
        self.assertEqual(ui.onboarding_step, 2)
        self.assertEqual(ui.onboarding_title.cget("text"), ui.ONBOARDING_STEPS[2][0])
        view = MagicMock(name="retry-headview")
        with patch.object(cockpit.headview, "HeadView", return_value=view):
            self.assertIs(ui.open_headview(), view)
        self.assertEqual(ui.onboarding_step, 3)

    def test_previous_repeated_center_replay_and_repeat_ready_do_not_advance(self):
        ui = make_window()
        ui.show_onboarding()
        ui.running = True
        self.poll_event(ui, "ready", "640×480 · 60 FPS")
        self.emit_state(ui, center=True, notice="", state="跟踪中")
        self.assertEqual(ui.onboarding_step, 2)
        ui.onboarding_previous()
        self.assertEqual(ui.onboarding_step, 1)
        self.emit_state(ui, center=True, notice="", state="跟踪中")
        self.assertEqual(ui.onboarding_step, 1)
        ui.show_onboarding()
        self.assertEqual(ui.onboarding_step, 0)
        self.assertEqual(ui.onboarding_title.cget("text"), ui.ONBOARDING_STEPS[0][0])
        self.poll_event(ui, "ready", "640×480 · 60 FPS")
        self.assertEqual(ui.onboarding_step, 0)
        self.emit_state(ui, center=True, notice="", state="跟踪中")
        self.assertEqual(ui.onboarding_step, 0)

    def test_skip_blocks_later_ready_center_and_headview_auto_advance(self):
        with patch.object(cockpit, "mark_onboarding_seen") as mark:
            ui = make_window()
            ui.show_onboarding()
            ui.finish_onboarding()
            ui.running = True
            self.poll_event(ui, "ready", "640×480 · 60 FPS")
            self.assertEqual(ui.onboarding_step, 0)
            self.assertEqual(ui.onboarding.pack_forget_calls, 1)
            self.assertEqual(len(ui.onboarding.pack_calls), 1)

            ui = make_window()
            ui.show_onboarding()
            ui.running = True
            self.poll_event(ui, "ready", "640×480 · 60 FPS")
            self.assertEqual(ui.onboarding_step, 1)
            ui.finish_onboarding()
            self.emit_state(ui, center=True, notice="", state="跟踪中")
            self.assertEqual(ui.onboarding_step, 1)

            ui = make_window()
            self.reach_headview_step(ui)
            ui.finish_onboarding()
            view = MagicMock(name="headview-after-skip")
            with patch.object(cockpit.headview, "HeadView", return_value=view):
                self.assertIs(ui.open_headview(), view)
            self.assertEqual(ui.onboarding_step, 2)
            self.assertEqual(ui.onboarding.pack_forget_calls, 1)
            self.assertEqual(len(ui.onboarding.pack_calls), 1)
            self.assertEqual(mark.call_count, 3)

    def test_first_run_shows_when_prefs_and_marker_are_absent(self):
        with TemporaryDirectory() as folder:
            prefs = Path(folder) / "FoxSight" / "flight-settings.json"
            with patch.object(cockpit, "PREFS", prefs):
                self.assertTrue(cockpit.should_show_onboarding())
            self.assertFalse(prefs.exists())
            self.assertFalse(marker_for(prefs).exists())

    def test_existing_prefs_suppresses_onboarding_even_if_corrupt(self):
        cases = (
            ("valid", json.dumps(CONFIG).encode("utf8")),
            ("empty", b""),
            ("corrupt", b"\xff\xfe{not json"),
        )
        with TemporaryDirectory() as folder:
            for name, content in cases:
                with self.subTest(prefs=name):
                    prefs = Path(folder) / name / "flight-settings.json"
                    prefs.parent.mkdir()
                    prefs.write_bytes(content)
                    with patch.object(cockpit, "PREFS", prefs):
                        self.assertFalse(cockpit.should_show_onboarding())

    def test_existing_marker_suppresses_onboarding_even_if_corrupt(self):
        cases = (("valid", b"{}"), ("empty", b""), ("corrupt", b"\xff\xfe{not json"))
        with TemporaryDirectory() as folder:
            for name, content in cases:
                with self.subTest(marker=name):
                    prefs = Path(folder) / name / "flight-settings.json"
                    marker = marker_for(prefs)
                    marker.parent.mkdir()
                    marker.write_bytes(content)
                    with patch.object(cockpit, "PREFS", prefs):
                        self.assertFalse(cockpit.should_show_onboarding())

    def test_mark_writes_marker_next_to_prefs_via_atomic_json(self):
        with TemporaryDirectory() as folder:
            prefs = Path(folder) / "profile" / "flight-settings.json"
            prefs.parent.mkdir()
            original = json.dumps(CONFIG).encode("utf8")
            prefs.write_bytes(original)
            marker = marker_for(prefs)
            with patch.object(cockpit, "PREFS", prefs), \
                    patch.object(cockpit, "atomic_json", wraps=presets.atomic_json) as atomic:
                cockpit.mark_onboarding_seen()
            atomic.assert_called_once()
            args, kwargs = atomic.call_args
            target = args[0] if args else kwargs["path"]
            self.assertEqual(Path(target), marker)
            self.assertTrue(marker.is_file())
            json.loads(marker.read_text(encoding="utf8"))
            self.assertEqual(prefs.read_bytes(), original)
            with patch.object(cockpit, "PREFS", prefs):
                self.assertFalse(cockpit.should_show_onboarding())

    def test_mark_swallows_read_only_oserror_and_preserves_prefs(self):
        with TemporaryDirectory() as folder:
            prefs = Path(folder) / "flight-settings.json"
            original = json.dumps(CONFIG).encode("utf8")
            prefs.write_bytes(original)
            marker = marker_for(prefs)
            with patch.object(cockpit, "PREFS", prefs):
                for error in (PermissionError("read-only"), OSError("disk full")):
                    with self.subTest(error=type(error).__name__):
                        with patch.object(cockpit, "atomic_json", side_effect=error) as atomic:
                            cockpit.mark_onboarding_seen()
                        atomic.assert_called_once()
                        self.assertEqual(prefs.read_bytes(), original)
                        self.assertFalse(marker.exists())

    def test_marker_location_follows_current_prefs_when_path_changes(self):
        with TemporaryDirectory() as folder:
            first = Path(folder) / "first" / "flight-settings.json"
            second = Path(folder) / "second" / "custom-prefs.json"
            with patch.object(cockpit, "PREFS", first):
                self.assertTrue(cockpit.should_show_onboarding())
                cockpit.mark_onboarding_seen()
                self.assertTrue((first.parent / "onboarding.json").is_file())
                self.assertFalse(first.exists())
                self.assertFalse(cockpit.should_show_onboarding())
            with patch.object(cockpit, "PREFS", second):
                self.assertTrue(cockpit.should_show_onboarding())
                cockpit.mark_onboarding_seen()
                self.assertTrue((second.parent / "onboarding.json").is_file())
                self.assertFalse(cockpit.should_show_onboarding())
            with patch.object(cockpit, "PREFS", first):
                self.assertFalse(cockpit.should_show_onboarding())

    def test_main_shows_onboarding_on_first_run_before_mainloop(self):
        with TemporaryDirectory() as folder:
            prefs = Path(folder) / "FoxSight" / "flight-settings.json"
            events = []
            window, ui = MagicMock(name="window"), MagicMock(name="ui")
            fake_tk, fake_ctypes = MagicMock(name="tk"), MagicMock(name="ctypes")
            fake_tk.Tk.side_effect = lambda: (events.append("Tk"), window)[1]
            fake_ctypes.windll.user32.SetProcessDPIAware.side_effect = (
                lambda: events.append("dpi"))
            ui.show_onboarding.side_effect = lambda: events.append("show_onboarding")
            window.mainloop.side_effect = lambda: events.append("mainloop")
            cockpit_cls = MagicMock(name="Cockpit", return_value=ui)
            cockpit_cls.side_effect = lambda root: (events.append("Cockpit"), ui)[1]
            with patch.object(cockpit, "PREFS", prefs), \
                    patch.object(cockpit, "tk", fake_tk), \
                    patch.object(cockpit, "ctypes", fake_ctypes), \
                    patch.object(cockpit, "Cockpit", cockpit_cls):
                cockpit.main()
            self.assertEqual(events, ["dpi", "Tk", "Cockpit",
                                      "show_onboarding", "mainloop"])
            fake_ctypes.windll.user32.SetProcessDPIAware.assert_called_once_with()
            fake_tk.Tk.assert_called_once_with()
            cockpit_cls.assert_called_once_with(window)
            ui.show_onboarding.assert_called_once_with()
            window.mainloop.assert_called_once_with()

    def test_main_does_not_show_onboarding_for_old_user(self):
        with TemporaryDirectory() as folder:
            prefs = Path(folder) / "flight-settings.json"
            prefs.write_text(json.dumps(CONFIG), encoding="utf8")
            window, ui, *_ = run_main(prefs)
            window.mainloop.assert_called_once_with()
            ui.show_onboarding.assert_not_called()
            self.assertFalse(marker_for(prefs).exists())

    def test_main_does_not_show_onboarding_after_skip_or_finish_marker(self):
        # Skipping and finishing both leave the same persistent marker.
        with TemporaryDirectory() as folder:
            prefs = Path(folder) / "flight-settings.json"
            with patch.object(cockpit, "PREFS", prefs):
                cockpit.mark_onboarding_seen()
            self.assertTrue(marker_for(prefs).is_file())
            window, ui, *_ = run_main(prefs)
            window.mainloop.assert_called_once_with()
            ui.show_onboarding.assert_not_called()


if __name__ == '__main__':
    unittest.main()
