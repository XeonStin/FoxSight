import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import ctypes
import json
import tkinter as tk
from tkinter import filedialog, messagebox
from queue import Queue
from threading import Event, Thread
from pathlib import Path

import cv2 as cv
from PIL import Image, ImageTk

from camera_picker import CameraPicker
from recording import DATA, live, replay
from benchmark import benchmark

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
BG, PANEL, FG, MUTED, ACCENT = '#0e151e', '#182534', '#ecf3fc', '#a3b6c9', '#64e2ba'
FONT = 'Microsoft YaHei UI'


class Window:
    def __init__(self, root):
        self.root = root
        self.root.title('FoxSight · 狐瞳   /   头姿实验室')
        self.root.configure(bg=BG)
        self.root.resizable(False, False)
        self.root.protocol('WM_DELETE_WINDOW', self.quit)
        self.events = Queue()
        self.cancel = Event()
        self.latest = None
        self.folder = self.output = self.mode = None
        self.closing = False
        self.streams = {}
        self.draw = Event()
        self.draw.set()
        self.checked = tk.BooleanVar(value=True)
        root.option_add('*Font', (FONT, -15))
        top = tk.Frame(root, bg=BG)
        top.pack(fill='x', padx=22, pady=(15, 10))
        self.label(top, 'FoxSight · 狐瞳   /   头姿实验室', 21, FG, True).pack(side='left')
        self.state = self.label(top, '相机未开启', 14, ACCENT)
        self.state.pack(side='right')
        self.flight_btn = tk.Button(top, text='进入飞行模式  →', command=lambda: os.startfile(Path(__file__).with_name('Flight.cmd')),
                                    bg=PANEL, fg=ACCENT, relief='flat', bd=0, font=(FONT,-14), cursor='hand2')
        self.flight_btn.pack(side='right', padx=20)
        self.stream_label = self.label(top, '', 13, MUTED)
        self.stream_label.pack(side='right')
        toolbar = tk.Frame(root, bg=BG)
        toolbar.pack(fill='x', padx=22, pady=(0,10))
        self.label(toolbar, '摄像头', 14, MUTED).pack(side='left')
        self.picker = CameraPicker(
            toolbar, bg=BG, button_bg=PANEL, fg=FG, active_bg='#a9f4dc', active_fg=BG,
            disabled_fg='#65768a', font=(FONT,-13), width=40, selected=None,
            on_change=self.camera_changed)
        self.picker.pack(side='left', fill='x', expand=True, padx=(8,0))
        self.show_stream(self.picker.selected)
        body = tk.Frame(root, bg=BG)
        body.pack(padx=22)
        left = tk.Frame(body, bg=BG)
        left.pack(side='left')
        self.screen = tk.Canvas(left, width=640, height=480, bg='#090f16', highlightthickness=0)
        self.screen.pack()
        self.picture = self.screen.create_image(0, 0, anchor='nw')
        self.screen.create_oval(240, 90, 400, 310, outline='#2c485d', dash=(5, 5), tags='guide')
        self.screen.create_text(320, 360, text='打开预览，让脸部位于画面中央', font=(FONT, -18), fill=MUTED, tags='guide')
        self.bar = tk.Canvas(left, width=640, height=4, bg='#273746', highlightthickness=0)
        self.bar.pack()
        self.fill = self.bar.create_rectangle(0, 0, 0, 4, fill=ACCENT, width=0)
        bottom = tk.Frame(left, bg=PANEL, width=640, height=60)
        bottom.pack(fill='x')
        bottom.pack_propagate(False)
        self.hint = self.label(bottom, '准备好后，开启预览', 19, FG, True)
        self.hint.pack(side='left', padx=15)
        self.meter = self.label(bottom, '— FPS', 14, MUTED)
        self.meter.pack(side='right', padx=14)
        panel = tk.Frame(body, bg=BG, width=240, height=544)
        panel.pack(side='left', padx=(18, 0))
        panel.pack_propagate(False)
        self.label(panel, '01    采集', 14, MUTED, True).pack(anchor='w')
        self.buttons = {}
        def button(name, title, callback, primary=False):
            btn = tk.Button(panel, text=title, command=callback, relief='flat', bd=0, cursor='hand2',
                            bg=ACCENT if primary else PANEL, fg=BG if primary else FG, disabledforeground='#65768a',
                            font=(FONT, -16, 'bold'), activebackground='#a9f4dc', activeforeground=BG, pady=3)
            btn.pack(fill='x', pady=(6, 0))
            self.buttons[name] = btn
        button('open', '开启预览', self.open, True)
        button('center', '校准   ·   2 秒', self.center)
        button('record', '开始录制   ·   60 秒', self.record)
        button('stop', '停止', self.stop)
        tk.Checkbutton(panel, text='实时关键点与姿态轴', variable=self.checked, bg=BG, fg=MUTED, selectcolor=PANEL,
                       activebackground=BG, activeforeground=FG, command=self.toggle).pack(anchor='w', pady=7)
        self.label(panel, '02    离线验证', 14, MUTED, True).pack(anchor='w', pady=(6, 0))
        button('select', '选择已有录制', self.select)
        button('replay', '按时间戳回放', lambda: self.run('回放中', replay, self.folder))
        button('test', '分析四组配置', lambda: self.run('分析中', benchmark, self.folder))
        button('results', '打开结果目录', lambda: os.startfile(self.output or self.folder))
        button('clean', '清理本次原片…', self.clean)
        self.note = self.label(root, '仅在本机处理。预览不会保存，录制时请按画面下方的提示动作。', 14, MUTED)
        self.note.configure(wraplength=895, justify='left', height=2, anchor='w')
        self.note.pack(fill='x', padx=22, pady=7)
        self.idle()
        root.after(20, self.poll)

    @staticmethod
    def label(parent, text, size, color, bold=False):
        return tk.Label(parent, bg=parent['bg'], text=text, fg=color, font=(FONT, -size, 'bold' if bold else 'normal'))

    def show_stream(self, camera_id, summary=None):
        if summary:
            self.streams[camera_id] = summary
        if camera_id == 'ps3eye':
            summary = '640×480 · 60 FPS'
        else:
            summary = self.streams.get(camera_id, '分辨率与帧率开启后显示')
        self.stream_label.config(text=f'{summary} · 3DOF')

    def camera_changed(self, camera_id):
        if self.mode is None:
            self.show_stream(camera_id)

    def enable(self, *active):
        self.flight_btn.config(state='normal' if 'open' in active else 'disabled')
        for key, button in self.buttons.items():
            on = key in active
            button.config(state='normal' if on else 'disabled', bg=ACCENT if on and key in ('open','record','test') else PANEL)
        self.picker.set_enabled('open' in active)

    def idle(self):
        self.mode = None
        self.state.config(text='相机未开启')
        enabled = ['open', 'select']
        if self.folder:
            enabled.append('results')
            if (self.folder / 'raw.avi').is_file():
                enabled.extend(['replay', 'test', 'clean'])
        self.enable(*enabled)

    def toggle(self):
        self.draw.set() if self.checked.get() else self.draw.clear()

    def open(self):
        self.locked = False
        self.commands = Queue()
        self.active_camera = self.picker.selected or 'ps3eye'
        self.hint.config(text='准备模型与摄像头…')
        self.run('预览中', live, self.commands)

    def center(self):
        self.enable('stop')
        self.commands.put('center')

    def record(self):
        self.enable('stop')
        self.state.config(text='●  录制中', fg='#ff987f')
        self.commands.put('record')

    def select(self):
        path = filedialog.askopenfilename(title='选择录制目录中的 session.json', initialdir=DATA, filetypes=[('录制元数据', 'session.json')])
        if not path:
            return
        folder = Path(path).resolve().parent
        if folder.parent != DATA.resolve() or not (folder / 'frames.csv').exists():
            messagebox.showerror('无法加载', '请选择本项目 sessions 下的录制目录。')
            return
        self.folder, self.output = folder, None
        self.note.config(text=str(folder))
        self.idle()

    def clean(self):
        path = self.folder / 'raw.avi'
        if path.is_symlink() or path.resolve().parent.parent != DATA.resolve() or not path.is_file():
            return
        size = path.stat().st_size / 2**20
        if messagebox.askokcancel('永久删除原片', f'{path}\n{size:.1f} MiB · 删除后将无法重新分析。\n保留报告、CSV、曲线和含面部画面的叠加视频。', default='cancel'):
            path.unlink()
            self.note.config(text='原片已清理。叠加视频中仍有人脸，请妥善保存。')
            self.idle()

    def stop(self):
        self.cancel.set()
        self.enable()
        self.state.config(text='停止中…')

    def quit(self):
        self.closing = True
        if self.mode:
            self.stop()
        else:
            self.root.destroy()

    def event(self, name, payload):
        self.events.put((name, payload))

    def frame(self, image, text, fps, elapsed):
        self.latest = image, text, fps, elapsed

    def run(self, mode, fn, *args):
        self.mode, self.cancel = mode, Event()
        self.state.config(text=mode, fg=ACCENT)
        self.enable('stop')
        self.note.config(text='正在运行：' + (self.folder.name if fn != live else 'OpenSeeFace · CPU'))
        def worker():
            try:
                if fn == live:
                    fn(self, *args, self.cancel, self.draw,
                       camera_id=getattr(self, 'active_camera', None) or 'ps3eye')
                else:
                    fn(self, *args, self.cancel)
            except Exception as exc:
                self.event('error', f'{type(exc).__name__}: {exc}')
            finally:
                self.event('done', None)
        Thread(target=worker, daemon=True).start()

    def poll(self):
        if self.latest is not None:
            image, text, fps, elapsed = self.latest
            self.latest = None
            if image.ndim == 3:
                image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
            self.photo = ImageTk.PhotoImage(Image.fromarray(image))
            self.screen.itemconfig(self.picture, image=self.photo)
            self.screen.itemconfig('guide', state='hidden')
            self.bar.coords(self.fill, 0, 0, min(640, elapsed/60*640), 4)
            self.hint.config(text=text)
            self.meter.config(text=f'{fps:.1f} FPS    {elapsed:04.1f} s')
        while not self.events.empty():
            name, value = self.events.get()
            if name in ('ready', 'retry', 'centered'):
                self.enable('center', 'stop', 'record' if name == 'centered' else '')
                self.note.config(text=value)
            elif name == 'camera':
                camera_id = getattr(self, 'active_camera', None) or self.picker.selected
                self.show_stream(camera_id, value)
            elif name == 'progress':
                self.hint.config(text=value)
            elif name == 'session':
                self.folder, self.output = value, None
                self.note.config(text=f'已保存：{value}    ·    点击「分析四组配置」进行对比。')
            elif name == 'report':
                self.output = value
                results = json.loads((value / 'report.json').read_text(encoding='utf8'))['runs']
                count = sum('error' not in r for r in results.values())
                self.note.config(text=f'成功 {count}/4 组。详情：{value / "report.txt"}')
                self.hint.config(text='分析结束' if count == 4 else '部分或全部配置失败，请查阅报告')
            elif name == 'error':
                self.note.config(text=value)
                self.hint.config(text='操作未完成')
                if not self.closing:
                    messagebox.showerror('操作未完成', value)
            elif name == 'done':
                if self.closing:
                    self.root.destroy()
                    return
                if self.cancel.is_set() and self.mode != '预览中':
                    self.hint.config(text='已停止')
                elif self.mode == '预览中' and self.hint['text'] != '操作未完成':
                    self.hint.config(text='采集已结束')
                self.idle()
        self.root.after(20, self.poll)


if __name__ == '__main__':
    ctypes.windll.user32.SetProcessDPIAware()
    root = tk.Tk()
    Window(root)
    root.mainloop()
