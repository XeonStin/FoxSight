"""Shared camera picker for the flight and lab windows.

Refreshing only calls ``cameras.devices()``; no camera is opened until the
user starts capture. A saved camera that is currently missing stays selected
and is shown as offline instead of silently switching to another device.
"""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk

PS3EYE_ID = 'ps3eye'
MISSING_SUFFIX = '（未连接）'


def format_number(value):
    """Compact user-facing number, or None for non-positive/missing values."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number <= 0:
        return None
    if abs(number - round(number)) < .005:
        return str(int(round(number)))
    return f'{number:.2f}'.rstrip('0').rstrip('.')


def stream_summary(info):
    """Original resolution and measured frame rate from ``camera.info``."""
    if not isinstance(info, dict):
        return ''
    parts = []
    width = info.get('source_width', info.get('width'))
    height = info.get('source_height', info.get('height'))
    try:
        width, height = int(width), int(height)
    except (TypeError, ValueError):
        width = height = 0
    if width > 0 and height > 0:
        parts.append(f'{width}×{height}')
    fps = format_number(info.get('fps'))
    if fps is not None:
        parts.append(f'{fps} FPS')
    return ' · '.join(parts)


def load_devices(devices_fn=None):
    """Enumerate cameras without opening any of them."""
    if devices_fn is None:
        import cameras
        devices_fn = cameras.devices
    return list(devices_fn())


def default_camera_id(devices=None):
    """First ordinary camera, or PS3 Eye when no ordinary camera exists."""
    if devices is None:
        try:
            devices = load_devices()
        except Exception:
            devices = []
    for device in devices or ():
        device_id = getattr(device, 'id', None)
        if isinstance(device_id, str) and device_id and device_id != PS3EYE_ID:
            return device_id
    return PS3EYE_ID


def device_options(devices, selected=None, known=None):
    """Return (labels, ids), keeping a missing ``selected`` id addressable."""
    labels, ids = [], []
    for device in devices or ():
        device_id = getattr(device, 'id', None)
        if not isinstance(device_id, str) or not device_id or device_id in ids:
            continue
        label = getattr(device, 'label', None)
        ids.append(device_id)
        labels.append(label if isinstance(label, str) and label else device_id)
    if selected and selected not in ids:
        base = (known or {}).get(selected) or selected
        ids.append(selected)
        labels.append(f'{base}{MISSING_SUFFIX}')
    return labels, ids


class CameraPicker(tk.Frame):
    """Combobox plus refresh button; enabled only while capture is stopped."""

    def __init__(self, master, *, bg='#192735', button_bg='#192735', fg='#e8f0fb',
                 active_bg='#a9f4dc', active_fg='#0e151e', disabled_fg='#708497',
                 font=None, width=16, selected=None, on_change=None, devices_fn=None):
        super().__init__(master, bg=bg)
        self.devices_fn = devices_fn
        self.on_change = on_change
        self.devices = []
        self.ids = []
        self.labels = []
        self.known = {}
        self.selected = selected or None
        self.missing = False
        self.error = None
        self.enabled = True

        self.var = tk.StringVar(master=self)
        self.combo = ttk.Combobox(self, textvariable=self.var, state='readonly', values=(), width=width)
        if font is not None:
            try:
                self.combo.configure(font=font)
            except tk.TclError:
                pass
        self.combo.pack(side='left', fill='x', expand=True)
        self.combo.bind('<<ComboboxSelected>>', self._choose)

        self.refresh_button = tk.Button(
            self, text='刷新', command=self.refresh, relief='flat', bd=0, padx=8, pady=1,
            bg=button_bg, fg=fg, activebackground=active_bg, activeforeground=active_fg,
            disabledforeground=disabled_fg, font=font, cursor='hand2')
        self.refresh_button.pack(side='left', padx=(4, 0))
        self.refresh(notify=False)

    def _is_missing(self, camera_id):
        return camera_id not in {getattr(device, 'id', None) for device in self.devices}

    def _display(self, selected):
        self.labels, self.ids = device_options(self.devices, selected, self.known)
        self.missing = self._is_missing(selected)
        self.combo.configure(values=self.labels)
        if selected in self.ids:
            index = self.ids.index(selected)
            self.combo.current(index)
            self.var.set(self.labels[index])
        else:
            self.combo.set('')

    def refresh(self, notify=True):
        """Reload device names without opening a camera; keep the selection."""
        before = self.selected
        try:
            devices = load_devices(self.devices_fn)
            self.error = None
        except Exception as exc:
            # Keep the previous list available when enumeration itself fails.
            self.error = str(exc)
            devices = list(self.devices)
        for device in devices:
            device_id = getattr(device, 'id', None)
            label = getattr(device, 'label', None)
            if isinstance(device_id, str) and device_id and isinstance(label, str) and label:
                self.known[device_id] = label
        devices = list(devices)
        selected = self.selected or default_camera_id(devices)
        self.devices = devices
        self.selected = selected
        self._display(selected)
        if notify and selected != before and self.on_change is not None:
            self.on_change(selected)
        return list(devices)

    def _choose(self, event=None):
        index = self.combo.current()
        if not 0 <= index < len(self.ids):
            return
        chosen = self.ids[index]
        if chosen == self.selected:
            return
        self.selected = chosen
        self.missing = self._is_missing(chosen)
        if self.on_change is not None:
            self.on_change(chosen)

    def set_selected(self, camera_id, notify=False):
        """Select a camera id (including an offline saved device)."""
        before = self.selected
        self.selected = camera_id
        self._display(camera_id)
        if notify and camera_id != before and self.on_change is not None:
            self.on_change(camera_id)

    def set_enabled(self, enabled):
        """Selection and refresh are locked while capture is running."""
        self.enabled = bool(enabled)
        self.combo.configure(state='readonly' if self.enabled else 'disabled')
        self.refresh_button.configure(
            state='normal' if self.enabled else 'disabled',
            cursor='hand2' if self.enabled else 'arrow')
