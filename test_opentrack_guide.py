"""Windowless tests for the illustrated opentrack guide.

The guide module is loaded against a small fake tkinter module, so no real Tk
interpreter, window, filesystem image, external service or OS launcher is used.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import re
import sys
import types
import unittest
from unittest.mock import Mock, patch


class FakeTclError(Exception):
    pass


class FakeWidget:
    def __init__(self, master=None, **options):
        self.master = master
        self.options = dict(options)
        self.children = []
        self.packed = []
        self.destroyed = False
        if isinstance(master, FakeWidget):
            master.children.append(self)

    def configure(self, **options):
        self.options.update(options)

    config = configure

    def cget(self, key):
        return self.options.get(key, '')

    def __getitem__(self, key):
        return self.cget(key)

    def pack(self, **options):
        self.packed.append(dict(options))

    def pack_propagate(self, flag):
        self.options['pack_propagate'] = flag

    def destroy(self):
        if self.destroyed:
            return
        self.destroyed = True
        for child in list(self.children):
            child.destroy()
        self.children.clear()
        if isinstance(self.master, FakeWidget) and self in self.master.children:
            self.master.children.remove(self)


class FakeToplevel(FakeWidget):
    screen_width = 1440
    screen_height = 900

    def __init__(self, master=None, **options):
        super().__init__(master, **options)
        self._title = ''
        self._geometry = ''
        self._resizable = None
        self.protocols = {}

    def title(self, text=None):
        if text is not None:
            self._title = text
        return self._title

    def resizable(self, width=None, height=None):
        if width is not None:
            self._resizable = (width, height)
        return self._resizable

    def protocol(self, name, command=None):
        if command is not None:
            self.protocols[name] = command

    def geometry(self, value=None):
        if value is not None:
            self._geometry = value
        return self._geometry

    def winfo_screenwidth(self):
        return self.screen_width

    def winfo_screenheight(self):
        return self.screen_height

    def winfo_exists(self):
        return not self.destroyed


class FakeFrame(FakeWidget):
    pass


class FakeLabel(FakeWidget):
    pass


class FakeButton(FakeWidget):
    def __init__(self, master=None, **options):
        options.setdefault('state', 'normal')
        super().__init__(master, **options)


class FakeCanvas(FakeWidget):
    def __init__(self, master=None, **options):
        super().__init__(master, **options)
        self.items = []

    def delete(self, tag):
        if tag == 'all':
            self.items.clear()

    def create_image(self, x, y, **options):
        self.items.append(('image', x, y, options))
        return len(self.items)

    def create_text(self, x, y, **options):
        self.items.append(('text', x, y, options))
        return len(self.items)


def load_guide_module():
    fake_tk = types.ModuleType('tkinter')
    fake_tk.TclError = FakeTclError
    fake_tk.Toplevel = FakeToplevel
    fake_tk.Frame = FakeFrame
    fake_tk.Label = FakeLabel
    fake_tk.Button = FakeButton
    fake_tk.Canvas = FakeCanvas

    path = Path(__file__).with_name('opentrack_guide.py')
    spec = importlib.util.spec_from_file_location('_opentrack_guide_test', path)
    module = importlib.util.module_from_spec(spec)
    missing = object()
    previous = sys.modules.get('tkinter', missing)
    sys.modules['tkinter'] = fake_tk
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is missing:
            sys.modules.pop('tkinter', None)
        else:
            sys.modules['tkinter'] = previous
    return module, fake_tk


guide, FAKE_TK = load_guide_module()
GEOMETRY = re.compile(r'(\d+)x(\d+)\+(-?\d+)\+(-?\d+)')
UNSET = object()


def parse_geometry(window):
    match = GEOMETRY.fullmatch(window.geometry())
    if match is None:
        raise AssertionError(window.geometry())
    return tuple(int(part) for part in match.groups())


class GuideWindowTests(unittest.TestCase):
    def setUp(self):
        self.image_dir = Path('assets') / 'opentrack'
        self.help_path = Path('docs') / 'Flight.txt'
        self.master = Mock(name='root')
        self.master.winfo_viewable.return_value = True
        self.master.winfo_rootx.return_value = 100
        self.master.winfo_rooty.return_value = 50
        self.master.winfo_width.return_value = 900
        self.master.winfo_height.return_value = 700
        self.windows = []

        self.load_patch = patch.object(guide, 'load_photo', side_effect=self.fake_photo)
        self.load_photo = self.load_patch.start()
        self.addCleanup(self.load_patch.stop)

        self.fake_os = types.SimpleNamespace(startfile=Mock(name='startfile'))
        self.os_patch = patch.object(guide, 'os', self.fake_os)
        self.os_patch.start()
        self.addCleanup(self.os_patch.stop)

    def tearDown(self):
        for window in self.windows:
            window.close()

    @staticmethod
    def fake_photo(path, width, height):
        return f'photo:{Path(path).name}'

    def make_window(self, *, image_dir=None, help_path=UNSET):
        if help_path is UNSET:
            help_path = self.help_path
        window = guide.GuideWindow(self.master, image_dir or self.image_dir, help_path)
        self.windows.append(window)
        return window

    def test_steps_are_ordered_triples(self):
        self.assertEqual(
            [step[0] for step in guide.STEPS],
            ['01-folder.png', '02-profile.png', '03-input.png', '04-port.png',
             '05-output.png', '06-start.png', '07-check.png'])
        for step in guide.STEPS:
            self.assertIsInstance(step, tuple)
            self.assertEqual(len(step), 3)
            self.assertTrue(all(isinstance(part, str) and part.strip() for part in step))

    def test_fit_image_size_keeps_ratio_and_never_upscales(self):
        self.assertEqual(guide.fit_image_size(600, 480, 600, 480), (600, 480))
        self.assertEqual(guide.fit_image_size(1200, 960, 600, 480), (600, 480))
        self.assertEqual(guide.fit_image_size(1000, 500, 600, 480), (600, 300))
        self.assertEqual(guide.fit_image_size(300, 200, 600, 480), (300, 200))
        with self.assertRaises(ValueError):
            guide.fit_image_size(0, 100, 600, 480)

    def test_viewport_adapts_to_screen(self):
        self.assertEqual(guide.fit_viewport(1440, 900), (600, 360))
        self.assertEqual(guide.fit_viewport(1366, 768), (600, 360))
        small = guide.fit_viewport(800, 600)
        self.assertLess(small[0], 600)
        self.assertLess(small[1], 360)
        self.assertAlmostEqual(small[0] / small[1], guide.IMAGE_WIDTH / guide.IMAGE_HEIGHT,
                               delta=.01)
        tiny = guide.fit_viewport(640, 480)
        self.assertLess(tiny[0], small[0])
        self.assertEqual(guide.fit_viewport(0, -1), guide.fit_viewport(1280, 720))

    def test_layout_navigation_and_finish(self):
        window = self.make_window()
        self.assertIsInstance(window, FAKE_TK.Toplevel)
        self.assertTrue(window.closed is False and window.finished is False)
        self.assertEqual(window.title(), guide.WINDOW_TITLE)
        self.assertEqual(window.resizable(), (False, False))
        self.assertEqual(window.protocols['WM_DELETE_WINDOW'], window.close)
        self.assertEqual(window.viewport, (600, 360))
        self.assertEqual(len(window.image_canvas.items), 1)
        self.assertEqual(window.title_frame.cget('pack_propagate'), False)
        self.assertEqual(window.body_frame.cget('height'), guide.DESC_HEIGHT)
        self.assertEqual(
            parse_geometry(window),
            (600 + 2 * guide.PAD_X, 360 + guide.CHROME_HEIGHT, 234, 117))
        self.assertEqual(window.step_index, 0)
        self.assertEqual(window.progress_label.cget('text'), '第 1 / 7 步')
        self.assertEqual(window.title_label.cget('text'), guide.STEPS[0][1])
        self.assertEqual(window.body_label.cget('text'), guide.STEPS[0][2])
        self.assertEqual(window.prev_button.cget('state'), 'disabled')
        self.assertEqual(window.next_button.cget('text'), '下一步')
        self.assertEqual(window.next_button.cget('state'), 'normal')
        kind, x, y, options = window.image_canvas.items[0]
        self.assertEqual((kind, x, y), ('image', 300, 180))
        self.assertEqual(options['image'], 'photo:01-folder.png')
        self.assertEqual((options['anchor'], window._photo), ('center', 'photo:01-folder.png'))
        self.assertEqual(self.load_photo.call_args_list[0].args,
                         (self.image_dir / '01-folder.png', 600, 360))
        self.assertFalse(window.prev_step())
        self.assertEqual(window.step_index, 0)
        self.assertFalse(window.show_step(len(guide.STEPS)))
        self.assertFalse(window.show_step(-1))
        self.assertEqual(window.step_index, 0)

        window.next_button.cget('command')()
        self.assertEqual((window.step_index, window.progress_label.cget('text')),
                         (1, '第 2 / 7 步'))
        self.assertEqual(window.title_label.cget('text'), guide.STEPS[1][1])
        self.assertEqual(window.prev_button.cget('state'), 'normal')
        self.assertEqual(window.image_canvas.items[0][3]['image'], 'photo:02-profile.png')
        window.prev_button.cget('command')()
        self.assertEqual(window.step_index, 0)

        while window.step_index < len(guide.STEPS) - 1:
            window.next_button.cget('command')()
        self.assertEqual((window.step_index, window.progress_label.cget('text')),
                         (6, '第 7 / 7 步'))
        self.assertEqual(window.next_button.cget('text'), '完成')
        self.assertEqual(window.image_canvas.items[0][3]['image'], 'photo:07-check.png')
        self.assertTrue(window.next_button.cget('command')())
        self.assertTrue(window.finished)
        self.assertTrue(window.closed)
        self.assertTrue(window.destroyed)
        self.assertFalse(window.next_step())
        self.assertFalse(window.show_step(0))

    def test_small_screen_shrinks_window_and_clamps_position(self):
        with patch.object(FAKE_TK.Toplevel, 'screen_width', 800), \
                patch.object(FAKE_TK.Toplevel, 'screen_height', 600):
            window = self.make_window()
        expected = guide.fit_viewport(800, 600)
        self.assertEqual(window.viewport, expected)
        self.assertLess(expected[0], guide.IMAGE_WIDTH)
        self.assertEqual(self.load_photo.call_args.args[1:], expected)
        width, height, x, y = parse_geometry(window)
        self.assertEqual(width, expected[0] + 2 * guide.PAD_X)
        self.assertEqual(height, expected[1] + guide.CHROME_HEIGHT)
        self.assertLessEqual(width, 800)
        self.assertLessEqual(height, 600)
        self.assertGreaterEqual(x, 0)
        self.assertGreaterEqual(y, 0)
        self.assertLessEqual(x + width, 800)
        self.assertLessEqual(y + height, 600 - guide.SCREEN_MARGIN_Y)

    def test_missing_screenshot_shows_placeholder_and_navigation_continues(self):
        self.load_photo.side_effect = FileNotFoundError('screenshot missing')
        window = self.make_window()
        kind, x, y, options = window.image_canvas.items[0]
        self.assertEqual((kind, x, y), ('text', 300, 180))
        self.assertIn('01-folder.png', options['text'])
        self.assertIsNone(window._photo)
        self.assertEqual(window.title_label.cget('text'), guide.STEPS[0][1])
        self.assertTrue(window.next_step())
        self.assertEqual(window.step_index, 1)
        self.assertIn('02-profile.png', window.image_canvas.items[0][3]['text'])
        self.assertEqual(window.title_label.cget('text'), guide.STEPS[1][1])

        self.load_photo.side_effect = self.fake_photo
        self.assertTrue(window.prev_step())
        self.assertEqual(window.image_canvas.items[0][0], 'image')
        self.assertEqual(window.image_canvas.items[0][3]['image'], 'photo:01-folder.png')

    def test_flight_txt_opens_manually_and_reports_failure(self):
        window = self.make_window()
        self.assertIn('Flight.txt', window.help_button.cget('text'))
        self.assertTrue(window.open_help())
        self.fake_os.startfile.assert_called_once_with(str(self.help_path))
        self.assertEqual(window.status_label.cget('text'), '已打开 Flight.txt')
        self.fake_os.startfile.reset_mock()
        window.help_button.cget('command')()
        self.fake_os.startfile.assert_called_once_with(str(self.help_path))

        self.fake_os.startfile.side_effect = OSError('no shell')
        self.assertFalse(window.open_help())
        self.assertEqual(window.status_label.cget('text'), '无法打开 Flight.txt')
        self.assertFalse(window.closed)
        window.next_step()
        self.assertEqual(window.status_label.cget('text'), '')

        with patch.object(guide, 'os', types.SimpleNamespace()):
            self.assertFalse(window.open_help())
            self.assertEqual(window.status_label.cget('text'), '无法打开 Flight.txt')

    def test_close_is_idempotent_and_blocks_actions(self):
        window = self.make_window()
        window.close()
        self.assertTrue(window.closed)
        self.assertTrue(window.destroyed)
        self.assertFalse(window.finished)
        window.close()
        self.assertFalse(window.show_step(1))
        self.assertFalse(window.prev_step())
        self.assertFalse(window.next_step())
        self.assertFalse(window.open_help())
        self.assertEqual(self.fake_os.startfile.call_count, 0)


if __name__ == '__main__':
    unittest.main()
