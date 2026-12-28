"""Flight-only control window. Start explicitly; no capture or output at launch."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import ctypes
import json
from queue import Queue, Empty
from threading import Event, Thread
import tkinter as tk
from tkinter import messagebox, ttk

import cv2 as cv
from PIL import Image, ImageTk

from flight import fly, DEFAULT_PORT, DEFAULT_SIGNS, DEFAULT_FILTER, FILTER_LABELS
from hotkeys import Hotkeys
from tracking import ROOT

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
PREFS = ROOT / 'flight-settings.json'
BG, PANEL, TEXT, MUTED, GREEN = '#0e151e', '#192735', '#e8f0fb', '#a1b7ca', '#68e4bf'
FONT = 'Microsoft YaHei UI'


def preferences():
    defaults = dict(port=DEFAULT_PORT, signs=DEFAULT_SIGNS, name=DEFAULT_FILTER)
    try:
        cfg = json.loads(PREFS.read_text(encoding='utf8'))
        if (isinstance(cfg['port'], int) and 1 <= cfg['port'] <= 65535 and cfg['name'] in FILTER_LABELS
                and len(cfg['signs']) == 3 and all(s in (-1,1) for s in cfg['signs'])):
            return cfg
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return defaults


class Cockpit:
    def __init__(self, root):
        self.root = root
        root.title('FoxSight · 狐瞳   /   飞行模式')
        root.configure(bg=BG, padx=20, pady=16)
        root.resizable(False, False)
        root.protocol('WM_DELETE_WINDOW', self.quit)
        root.option_add('*Font', (FONT, -15))
        self.running = self.closing = self.paused = False
        self.latest, self.keys = None, None
        self.events = Queue()
        self.preview = Event()
        cfg = preferences()
        self.port = tk.StringVar(value=str(cfg['port']))
        self.signs = [tk.BooleanVar(value=s == -1) for s in cfg['signs']]
        self.checked = tk.BooleanVar(value=True)
        self.name = tk.StringVar(value=FILTER_LABELS[cfg['name']])
        header = tk.Frame(root, bg=BG)
        header.pack(fill='x', pady=(0,14))
        self.label(header, 'FoxSight · 狐瞳   /   飞行模式', 22, TEXT, True).pack(side='left')
        self.label(header, 'PS3 EYE     /     2 DOF     /     CPU', 13).pack(side='right')
        body = tk.Frame(root, bg=BG)
        body.pack()
        left = tk.Frame(body, bg=PANEL)
        left.pack(side='left')
        self.screen = tk.Canvas(left, bg='#080f16', width=480, height=360, highlightthickness=0)
        self.screen.pack()
        self.photo_id = self.screen.create_image(0,0,anchor='nw')
        self.screen.create_oval(178, 67, 302, 242, outline='#2f5063', dash=(5,5), tags='guide')
        self.guide = self.screen.create_text(240, 274, text='摄像头未开启', fill=MUTED, font=(FONT,-16), tags='guide')
        self.angles = self.label(left, '偏航  —       俯仰  —', 16, TEXT)
        self.angles.pack(pady=10)
        right = tk.Frame(body, bg=BG, width=275, height=405)
        right.pack(side='left', padx=(18,0))
        right.pack_propagate(False)
        self.state = self.label(right, '待机', 19, GREEN, True)
        self.state.pack(anchor='w')
        self.rate = self.label(right, '— FPS    ·    尚未发送', 14)
        self.rate.pack(anchor='w', pady=(0,8))
        self.start_btn = self.button(right, '开启摄像头', self.start, True)
        self.center_btn = self.button(right, '校准  ·  Ctrl+Alt+F8', lambda: self.commands.put('center'))
        self.pause_btn = self.button(right, '暂停  ·  Ctrl+Alt+F9', lambda: self.commands.put('pause'))
        self.combo = ttk.Combobox(right, textvariable=self.name, state='readonly', values=tuple(FILTER_LABELS.values()))
        self.combo.pack(fill='x', pady=(13,6), ipady=3)
        self.combo.bind('<<ComboboxSelected>>', self.change)
        row = tk.Frame(right, bg=BG)
        row.pack(fill='x', pady=4)
        self.label(row, 'UDP   127.0.0.1 :', 14).pack(side='left')
        self.entry = ttk.Entry(row, width=8, textvariable=self.port, justify='center')
        self.entry.pack(side='right')
        row = tk.Frame(right, bg=BG)
        row.pack(fill='x', pady=(3,0))
        self.label(row, '反向', 14).pack(side='left')
        self.checks = []
        for label, var in zip(('偏航', '俯仰'), self.signs):
            check = self.check(row, label, var, self.change)
            check.pack(side='left', padx=(6,0))
            self.checks.append(check)
        self.check(right, '预览画面  ·  最小化自动关闭预览', self.checked, self.visibility).pack(anchor='w', pady=(4,0))
        self.help = self.button(right, '打开 opentrack 设置说明', lambda: os.startfile(ROOT/'Flight.txt'))
        self.note = self.label(root, '请先在 opentrack 选择 UDP 输入并关闭二次滤波。首次校准后才会发送姿态。', 14)
        self.note.configure(wraplength=768, height=2, anchor='w', justify='left')
        self.note.pack(fill='x', pady=(10,0))
        root.bind('<Map>', self.visibility)
        root.bind('<Unmap>', self.visibility)
        self.idle()
        root.after(35, self.poll)

    @staticmethod
    def label(parent, text, size=14, fg=MUTED, bold=False):
        return tk.Label(parent, text=text, background=parent['bg'], foreground=fg,
                        font=(FONT,-size,'bold' if bold else 'normal'))

    @staticmethod
    def button(parent, text, command, primary=False):
        button = tk.Button(parent, text=text, command=command, relief='flat', bd=0, pady=3,
                           bg=GREEN if primary else PANEL, fg=BG if primary else TEXT,
                           disabledforeground='#708497', activebackground='#a9f4dc', cursor='hand2')
        button.pack(fill='x', pady=(5,0))
        return button

    @staticmethod
    def check(parent, text, var, command):
        return tk.Checkbutton(parent, text=text, variable=var, command=command, bg=BG, fg=MUTED,
                              activebackground=BG, activeforeground=TEXT, selectcolor=PANEL, font=(FONT,-14))

    def visibility(self, event=None):
        if event and event.widget is not self.root:
            return
        if self.running and self.checked.get() and self.root.winfo_ismapped():
            self.preview.set()
        else:
            self.preview.clear()
            self.latest = None
            self.screen.itemconfig(self.photo_id, image='')
            self.screen.itemconfig('guide', state='normal')
            self.screen.itemconfig(self.guide, text='预览已关闭' if self.running else '摄像头未开启')

    def config(self):
        port = int(self.port.get())
        if not 1 <= port <= 65535:
            raise ValueError
        name = next(k for k, v in FILTER_LABELS.items() if v == self.name.get())
        return dict(port=port, signs=[-1 if v.get() else 1 for v in self.signs], name=name)

    def change(self, event=None):
        try:
            cfg = self.config()
        except ValueError:
            self.note.config(text='端口应为 1 至 65535 的整数。')
            return
        if self.running:
            self.commands.put(cfg['name'])
        try:
            PREFS.write_text(json.dumps(cfg, indent=2), encoding='utf8')
        except OSError as exc:
            self.note.config(text='本次设置未保存：' + str(exc))

    def idle(self):
        self.running = False
        self.visibility()
        self.start_btn.config(text='开启摄像头', command=self.start, state='normal', bg=GREEN)
        self.center_btn.config(text='校准  ·  Ctrl+Alt+F8', state='disabled')
        self.pause_btn.config(text='暂停  ·  Ctrl+Alt+F9', state='disabled')
        self.entry.config(state='normal')
        for check in self.checks:
            check.config(state='normal')
        self.state.config(text='待机')
        self.rate.config(text='— FPS    ·    未发送')
        self.angles.config(text='偏航  —       俯仰  —')

    def start(self):
        try:
            cfg = self.config()
        except ValueError:
            messagebox.showerror('端口错误', '端口应为 1 至 65535 的整数。')
            return
        self.change()
        self.commands, self.cancel = Queue(), Event()
        self.keys = Hotkeys(self.commands)
        self.running = True
        self.visibility()
        self.entry.config(state='disabled')
        for check in self.checks:
            check.config(state='disabled')
        self.start_btn.config(text='停止并释放相机', command=self.stop, bg='#f5b79d')
        self.state.config(text='相机预热中…')
        self.note.config(text='正在加载 OpenSeeFace · CPU。飞行模式不录制视频。')
        def worker():
            try:
                fly(self, self.commands, self.cancel, self.preview, **cfg)
            except Exception as exc:
                self.event('error', str(exc))
            finally:
                self.event('done', None)
        Thread(target=worker, daemon=True).start()

    def stop(self):
        self.cancel.set()
        for btn in (self.start_btn, self.center_btn, self.pause_btn):
            btn.config(state='disabled')
        self.state.config(text='停止中…')

    def quit(self):
        if self.running:
            self.closing = True
            self.stop()
        else:
            self.root.destroy()

    def event(self, name, payload):
        self.events.put((name,payload))

    def frame(self, image):
        self.latest = image

    def poll(self):
        if self.preview.is_set() and self.latest is not None:
            frame, self.latest = self.latest, None
            small = cv.resize(frame, (480,360), interpolation=cv.INTER_AREA)
            self.photo = ImageTk.PhotoImage(Image.fromarray(cv.cvtColor(small, cv.COLOR_BGR2RGB)))
            self.screen.itemconfig(self.photo_id, image=self.photo)
            self.screen.itemconfig('guide', state='hidden')
        while True:
            try:
                name, payload = self.events.get_nowait()
            except Empty:
                break
            if name == 'ready':
                self.note.config(text='正视屏幕，按 Ctrl+Alt+F8 校准 2 秒。后续回中只需约半秒。')
            elif name == 'state' and not self.cancel.is_set():
                state, (ready, paused, notice), fps, packets, value = payload
                self.state.config(text=state)
                self.rate.config(text=f'{fps:.1f} FPS    ·    UDP 已发 {packets:,} 包')
                self.center_btn.config(state='disabled' if paused or '正视屏幕' in state else 'normal',
                                       text=('回中' if ready else '校准') + '  ·  Ctrl+Alt+F8')
                self.pause_btn.config(state='normal' if ready else 'disabled', text=('恢复' if paused else '暂停')+'  ·  Ctrl+Alt+F9')
                if value is not None:
                    self.angles.config(text='偏航  %+.1f°      俯仰  %+.1f°' % tuple(value[:2]))
                text = '已发送不代表已连接。请确认 opentrack 原始数据随头部变化。' if ready else '正视屏幕，按 Ctrl+Alt+F8 校准 2 秒。'
                if self.keys.failed:
                    text = '快捷键被占用：' + '、'.join(self.keys.failed) + '，请改用窗口按钮。'
                self.note.config(text=notice or text)
            elif name == 'error':
                self.note.config(text=payload)
                if not self.closing:
                    messagebox.showerror('飞行跟踪已停止',payload)
            elif name == 'done':
                self.keys.close()
                self.idle()
                if self.closing:
                    self.root.destroy()
                    return
        self.root.after(40 if self.preview.is_set() else 180, self.poll)


if __name__ == '__main__':
    ctypes.windll.user32.SetProcessDPIAware()
    window = tk.Tk()
    Cockpit(window)
    window.mainloop()
