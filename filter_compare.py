"""Offline replay of one angles.csv through the old and new causal filters.

Run from any directory with explicit input and a new output directory:
    python filter_compare.py --source <angles.csv> --out <new output dir>

The CSV must contain time_s, raw_yaw, raw_pitch and raw_roll. The legacy
filter columns (ema_*, one_euro_*, kalman_*) are optional; when complete
columns are present, the replay is checked against them by default.

The script only reads the chosen angles.csv and writes comparison files into
the chosen output directory. It never opens a camera, never uploads anything
and never touches UDP. Existing non-empty output directories are refused
unless --force is given.

Reproducibility notes:
* the old raw / ema / one_euro / kalman outputs are replayed through the
  existing smoothing.Filters on the same timestamps and raw three axes, then
  compared with the legacy columns when they are present;
* each new filter from alternatives.EXTRA_NAMES is stepped one frame at a
  time on the same timestamps and raw three axes;
* no future frame is used: self-checks include a prefix-causality test and
  each filter's reset rules (gap > 0.15 s or non-increasing timestamp).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

import alternatives
import smoothing

ROOT = Path(__file__).resolve().parent

AXES = ('yaw', 'pitch', 'roll')
OLD_NAMES = tuple(smoothing.NAMES)  # ('raw', 'ema', 'one_euro', 'kalman')
EXTRA_NAMES = tuple(alternatives.EXTRA_NAMES)
ALL_NAMES = OLD_NAMES + EXTRA_NAMES

STATIC_SEGMENTS = (
    ('still_start', 2.0, 9.5),
    ('still_end', 56.0, 60.0),
)
ACTIVE_SEGMENTS = (
    ('slow_turn', 11.0, 23.0, 0),
    ('fast_turn', 24.0, 28.0, 0),
    ('nod', 31.0, 40.0, 1),
    ('roll', 41.0, 47.0, 2),
)
MAX_GAP_S = 0.15
LAG_MAX_MS = 300
REPRODUCTION_TOL = 1e-8


# --------------------------------------------------------------------------
# Input and replay
# --------------------------------------------------------------------------

def parse_static_segment(text):
    """Parse NAME:START:END into a (name, start_s, end_s) tuple."""
    parts = text.split(':')
    if len(parts) != 3:
        raise argparse.ArgumentTypeError('静态段格式应为 NAME:START:END')
    name, start_text, end_text = parts
    if not name:
        raise argparse.ArgumentTypeError('静态段名称不能为空')
    try:
        start, end = float(start_text), float(end_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f'静态段起止时间不是数字: {text!r}') from exc
    if not (math.isfinite(start) and math.isfinite(end)) or start < 0 or end <= start:
        raise argparse.ArgumentTypeError(f'静态段需满足 0 <= START < END: {text!r}')
    return (name, start, end)


def parse_active_segment(text):
    """Parse NAME:START:END:AXIS into a (name, start_s, end_s, axis) tuple."""
    parts = text.split(':')
    if len(parts) != 4:
        raise argparse.ArgumentTypeError('运动段格式应为 NAME:START:END:AXIS（AXIS 为 yaw/pitch/roll）')
    name, start_text, end_text, axis_text = parts
    if not name:
        raise argparse.ArgumentTypeError('运动段名称不能为空')
    try:
        start, end = float(start_text), float(end_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f'运动段起止时间不是数字: {text!r}') from exc
    if not (math.isfinite(start) and math.isfinite(end)) or start < 0 or end <= start:
        raise argparse.ArgumentTypeError(f'运动段需满足 0 <= START < END: {text!r}')
    if axis_text in AXES:
        axis = AXES.index(axis_text)
    elif axis_text in ('0', '1', '2'):
        axis = int(axis_text)
    else:
        raise argparse.ArgumentTypeError(f'运动段主轴必须是 {"/".join(AXES)} 之一: {text!r}')
    return (name, start, end, axis)

def _float_or_nan(value):
    if value is None or value == '':
        return math.nan
    return float(value)


def load_angles(path):
    """Return (t, raw, recorded) from an angles.csv.

    time_s and raw_{yaw,pitch,roll} are required. The legacy filter columns
    ema_*, one_euro_* and kalman_* are optional; recorded[name] is None when
    any of that filter's three columns is absent.
    """
    t, raw = [], []
    recorded = {}
    with path.open('r', newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        required = ['time_s', 'raw_yaw', 'raw_pitch', 'raw_roll']
        missing = [column for column in required if column not in fields]
        if missing:
            raise ValueError(f'{path} 缺少列: {", ".join(missing)}')
        present = [
            name for name in OLD_NAMES[1:]
            if all(f'{name}_{axis}' in fields for axis in AXES)
        ]
        recorded = {
            name: ([] if name in present else None)
            for name in OLD_NAMES[1:]
        }
        for row in reader:
            t.append(float(row['time_s']))
            raw.append([_float_or_nan(row[f'raw_{axis}']) for axis in AXES])
            for name in present:
                recorded[name].append([_float_or_nan(row[f'{name}_{axis}']) for axis in AXES])
    t = np.asarray(t, dtype=float)
    raw = np.asarray(raw, dtype=float)
    recorded = {
        name: (None if values is None else np.asarray(values, dtype=float))
        for name, values in recorded.items()
    }
    if len(t) < 10:
        raise ValueError(f'{path} 样本太少 ({len(t)})，无法比较')
    return t, raw, recorded


def replay_old(t, raw, valid):
    """Replay the four existing outputs with the same instance as benchmark.py."""
    bank = smoothing.Filters()
    out = {name: np.full((len(t), 3), np.nan) for name in OLD_NAMES}
    for i in np.flatnonzero(valid):
        values = bank.step(t[i], raw[i])
        for k, name in enumerate(OLD_NAMES):
            out[name][i] = values[k]
    return out


def replay_extra(t, raw, valid):
    """Step every new filter on the same input; each gets its own instance."""
    out = {}
    for name in EXTRA_NAMES:
        filt = alternatives.make_filter(name)
        values = np.full((len(t), 3), np.nan)
        for i in np.flatnonzero(valid):
            values[i] = filt.step(t[i], raw[i])
        out[name] = values
    return out


def reproduction_diff(recorded, outputs, valid):
    """Max abs difference between replayed old filters and available CSV columns."""
    result = {'raw': 0.0}
    for name in OLD_NAMES[1:]:
        values = recorded.get(name)
        if values is None:
            result[name] = None
            continue
        mask = valid & np.isfinite(values).all(axis=1)
        if not mask.any():
            result[name] = None
            continue
        result[name] = float(np.max(np.abs(values[mask] - outputs[name][mask])))
    return result


# --------------------------------------------------------------------------
# API / causality / reset self-checks
# --------------------------------------------------------------------------

def run_checks():
    """Small synthetic checks for alternatives' public contract."""
    names = alternatives.EXTRA_NAMES
    if not isinstance(names, tuple) or not (2 <= len(names) <= 4):
        raise AssertionError('EXTRA_NAMES 必须是含 2–4 个名称的 tuple')
    for name in names:
        if not (
            isinstance(name, str)
            and 0 < len(name) <= 24
            and name.isascii()
            and all(ch.isalnum() or ch == '_' for ch in name)
        ):
            raise AssertionError(f'非法滤波器名: {name!r}')
    if len(set(names)) != len(names):
        raise AssertionError('EXTRA_NAMES 含重复名称')
    try:
        alternatives.make_filter('__unknown_filter__')
    except ValueError:
        pass
    else:
        raise AssertionError('未知滤波器名称应抛出 ValueError')

    rng = np.random.default_rng(20240101)
    sequence = [(i / 60.0, rng.normal(0.0, 4.0, 3)) for i in range(80)]
    per_filter = {}
    for name in names:
        a = alternatives.make_filter(name)
        b = alternatives.make_filter(name)
        if a is b:
            raise AssertionError(f'{name}: make_filter 返回共享实例')

        x0 = np.array([1.25, -2.5, 3.75])
        y0 = np.asarray(a.step(10.0, x0), dtype=float)
        if y0.shape != (3,) or not np.array_equal(y0, x0):
            raise AssertionError(f'{name}: 首帧未原样返回长 3 向量')

        full_filter = alternatives.make_filter(name)
        full = np.asarray(
            [np.asarray(full_filter.step(tt, xx), dtype=float) for tt, xx in sequence],
            dtype=float,
        )
        if full.shape != (len(sequence), 3) or not np.isfinite(full).all():
            raise AssertionError(f'{name}: 输出形状或有限性异常')
        causal_diff = 0.0
        for k in (1, 2, 5, 17, 50, len(sequence)):
            fresh = alternatives.make_filter(name)
            prefix = np.asarray(
                [np.asarray(fresh.step(tt, xx), dtype=float) for tt, xx in sequence[:k]],
                dtype=float,
            )
            causal_diff = max(causal_diff, float(np.max(np.abs(prefix - full[:k]))))
        if causal_diff != 0.0:
            raise AssertionError(f'{name}: 前缀输出受未来帧影响 ({causal_diff})')

        alone = alternatives.make_filter(name)
        interleaved = alternatives.make_filter(name)
        other = alternatives.make_filter(name)
        independent_diff = 0.0
        for tt, xx in sequence:
            expected = np.asarray(alone.step(tt, xx), dtype=float)
            other.step(tt + 0.001, xx[::-1] * 5.0 + 10.0)
            got = np.asarray(interleaved.step(tt, xx), dtype=float)
            independent_diff = max(independent_diff, float(np.max(np.abs(expected - got))))
        if independent_diff != 0.0:
            raise AssertionError(f'{name}: 实例之间共享状态 ({independent_diff})')

        hold = np.array([5.0, -5.0, 5.0])
        fresh_x = np.array([0.0, 2.0, -3.0])
        f = alternatives.make_filter(name)
        f.step(1.0, hold)
        y_continue = np.asarray(f.step(1.0 + MAX_GAP_S, fresh_x), dtype=float)
        moved = float(np.max(np.abs(y_continue - fresh_x)))
        if not (0.0 < moved < 5.0):
            raise AssertionError(f'{name}: dt=0.15 s 不应被当作断流重置 ({moved})')
        y_gap = np.asarray(f.step(1.0 + MAX_GAP_S + 0.1501, hold), dtype=float)
        if not np.array_equal(y_gap, hold):
            raise AssertionError(f'{name}: dt>0.15 s 未重置到当前样本')

        f2 = alternatives.make_filter(name)
        f2.step(2.0, hold)
        f2.step(2.016, hold)
        y_same = np.asarray(f2.step(2.016, fresh_x), dtype=float)
        if not np.array_equal(y_same, fresh_x):
            raise AssertionError(f'{name}: 时间戳非递增未重置到当前样本')
        y_back = np.asarray(f2.step(2.0, hold), dtype=float)
        if not np.array_equal(y_back, hold):
            raise AssertionError(f'{name}: 时间戳回退未重置到当前样本')

        per_filter[name] = {
            'first_frame_passthrough': True,
            'prefix_causality_max_abs_diff': causal_diff,
            'independent_instances_max_abs_diff': independent_diff,
            'gap_reset_ok': True,
            'non_increasing_reset_ok': True,
            'dt_0.15_continues': True,
            'output_shape': [3],
        }
    return {'names': list(names), 'filters': per_filter}


def actual_prefix_causality(t, raw, valid, outputs):
    """Compare real-data prefixes with the corresponding full-run outputs."""
    indices = np.flatnonzero(valid)
    windows = [('head_300', indices[:300]), ('head_900', indices[:900])]
    result = {}
    for name in EXTRA_NAMES:
        worst = 0.0
        for _, idx in windows:
            if len(idx) == 0:
                continue
            filt = alternatives.make_filter(name)
            head = np.asarray(
                [np.asarray(filt.step(t[i], raw[i]), dtype=float) for i in idx],
                dtype=float,
            )
            worst = max(worst, float(np.max(np.abs(head - outputs[name][idx]))))
        if worst != 0.0:
            raise AssertionError(f'{name}: 实际数据前缀与全量输出不一致 ({worst})')
        result[name] = worst
    return result


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def estimate_lag_ms(t, raw_axis, filt_axis, max_ms=LAG_MAX_MS):
    """Main-axis relative lag: shift raw back in 1 ms steps, minimise MSE.

    Only causal non-negative shifts are searched.  The overlap loses one
    sample per shifted millisecond, so window edges never compare against
    clamped raw values.
    """
    if len(t) < 20 or float(np.ptp(raw_axis)) < 5.0:
        return None
    t0 = float(t[0])
    best_mse = math.inf
    best_ms = 0
    for ms in range(0, max_ms + 1):
        lag_s = ms / 1000.0
        valid = (t - lag_s) >= (t0 - 1e-12)
        if int(valid.sum()) < 20:
            continue
        shifted = np.interp(t[valid] - lag_s, t, raw_axis)
        mse = float(np.mean((shifted - filt_axis[valid]) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_ms = ms
    return int(best_ms)


def static_metrics(t, series, start, end):
    finite = np.isfinite(series).all(axis=1)
    mask = (t >= start) & (t <= end) & finite
    seg = series[mask]
    ts = t[mask]
    if len(seg) < 10:
        return None
    diff = np.diff(seg, axis=0)
    consecutive = np.diff(ts) <= MAX_GAP_S
    diff = diff[consecutive]
    if len(diff) == 0:
        return None
    return {
        'n_frames': int(len(seg)),
        'std_deg': [float(v) for v in np.std(seg, axis=0)],
        'mean_abs_diff_deg': [float(v) for v in np.mean(np.abs(diff), axis=0)],
        'rms_diff_deg': [float(v) for v in np.sqrt(np.mean(diff * diff, axis=0))],
    }


def active_metrics(t, raw, series, start, end, axis):
    mask = (
        (t >= start)
        & (t <= end)
        & np.isfinite(raw[:, axis])
        & np.isfinite(series[:, axis])
    )
    tt = t[mask]
    reference = raw[mask, axis]
    filtered = series[mask, axis]
    if len(tt) < 20 or float(np.ptp(reference)) < 5.0:
        return None
    lag = estimate_lag_ms(tt, reference, filtered)
    r_lo, r_hi = float(reference.min()), float(reference.max())
    f_lo, f_hi = float(filtered.min()), float(filtered.max())
    raw_amp = max(abs(r_lo), abs(r_hi))
    filt_amp = max(abs(f_lo), abs(f_hi))
    overshoot = max(0.0, f_hi - r_hi) + max(0.0, r_lo - f_lo)
    return {
        'axis': AXES[axis],
        'axis_index': int(axis),
        'n_frames': int(len(tt)),
        'lag_ms': lag,
        'peak_keep_pct': float(100.0 * filt_amp / raw_amp) if raw_amp > 0 else None,
        'overshoot_deg': float(overshoot),
        'rmse_deg': float(np.sqrt(np.mean((filtered - reference) ** 2))),
        'raw_ptp_deg': float(r_hi - r_lo),
        'raw_min_deg': r_lo,
        'raw_max_deg': r_hi,
        'filt_min_deg': f_lo,
        'filt_max_deg': f_hi,
    }


def collect_metrics(t, raw, outputs, static_segments=None, active_segments=None):
    if static_segments is None:
        static_segments = STATIC_SEGMENTS
    if active_segments is None:
        active_segments = ACTIVE_SEGMENTS
    metrics = {}
    for name in ALL_NAMES:
        series = outputs[name]
        static = {
            seg_name: static_metrics(t, series, start, end)
            for seg_name, start, end in static_segments
        }
        active = {
            seg_name: active_metrics(t, raw, series, start, end, axis)
            for seg_name, start, end, axis in active_segments
        }
        metrics[name] = {'static': static, 'active': active}
    return metrics


def time_steps_us(t, raw, valid, repeat=3):
    """Mean per-frame step cost in microseconds (minimum of several passes)."""
    indices = np.flatnonzero(valid)
    count = max(1, len(indices))
    timing = {}
    for name in EXTRA_NAMES:
        samples = []
        for _ in range(repeat):
            filt = alternatives.make_filter(name)
            begin = time.perf_counter()
            for i in indices:
                filt.step(t[i], raw[i])
            samples.append((time.perf_counter() - begin) * 1e6 / count)
        timing[name] = float(min(samples))
    samples = []
    for _ in range(repeat):
        bank = smoothing.Filters()
        begin = time.perf_counter()
        for i in indices:
            bank.step(t[i], raw[i])
        samples.append((time.perf_counter() - begin) * 1e6 / count)
    timing['old_bank_4_filters'] = float(min(samples))
    return timing


# --------------------------------------------------------------------------
# Output files
# --------------------------------------------------------------------------

def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _display_path(path):
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def write_metrics_csv(path, metrics, static_segments=None, active_segments=None):
    if static_segments is None:
        static_segments = STATIC_SEGMENTS
    if active_segments is None:
        active_segments = ACTIVE_SEGMENTS
    header = [
        'filter', 'kind', 'segment', 'start_s', 'end_s', 'axis',
        'std_deg', 'mean_abs_diff_deg', 'rms_diff_deg',
        'lag_ms', 'peak_keep_pct', 'overshoot_deg', 'rmse_deg', 'n_frames',
    ]
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for name in ALL_NAMES:
            for seg_name, start, end in static_segments:
                item = metrics[name]['static'][seg_name]
                if item is None:
                    continue
                for k, axis in enumerate(AXES):
                    writer.writerow([
                        name, 'static', seg_name, f'{start:g}', f'{end:g}', axis,
                        f'{item["std_deg"][k]:.6f}',
                        f'{item["mean_abs_diff_deg"][k]:.6f}',
                        f'{item["rms_diff_deg"][k]:.6f}',
                        '', '', '', '', item['n_frames'],
                    ])
            for seg_name, start, end, axis in active_segments:
                item = metrics[name]['active'][seg_name]
                if item is None:
                    continue
                writer.writerow([
                    name, 'active', seg_name, f'{start:g}', f'{end:g}', AXES[axis],
                    '', '', '',
                    item['lag_ms'],
                    f'{item["peak_keep_pct"]:.4f}' if item['peak_keep_pct'] is not None else '',
                    f'{item["overshoot_deg"]:.6f}',
                    f'{item["rmse_deg"]:.6f}',
                    item['n_frames'],
                ])


def write_series_csv(path, t, outputs):
    header = ['time_s'] + [f'{name}_{axis}' for name in ALL_NAMES for axis in AXES]
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for i in range(len(t)):
            row = [f'{t[i]:.9f}']
            for name in ALL_NAMES:
                for value in outputs[name][i]:
                    row.append(f'{value:.6f}' if np.isfinite(value) else '')
            writer.writerow(row)


# --------------------------------------------------------------------------
# Chinese summary
# --------------------------------------------------------------------------

def _text_width(text):
    return sum(2 if unicodedata.east_asian_width(ch) in ('W', 'F') else 1 for ch in text)


def _lpad(text, width):
    return text + ' ' * max(0, width - _text_width(text))


def _rpad(text, width):
    return ' ' * max(0, width - _text_width(text)) + text


def _triplet(values, pattern):
    return '/'.join(pattern.format(v) for v in values)


EXTRA_DESCRIPTIONS = {
    'dual_lp': '自适应双低通',
    'adapt_ab': '速度自适应 alpha-beta',
    'band_innov': '带限创新',
    'flight_lp': '双低通门控飞行版',
}

SEGMENT_TITLES = {
    'slow_turn': (11.0, 23.0, '慢转'),
    'fast_turn': (24.0, 28.0, '快转'),
    'nod': (31.0, 40.0, '点头'),
    'roll': (41.0, 47.0, '侧倾'),
}


def _active_title(name, start, end):
    default = SEGMENT_TITLES.get(name)
    if default is not None and (start, end) == (default[0], default[1]):
        return f'{default[2]}{start:g}–{end:g}s'
    return f'{name}{start:g}–{end:g}s'


def format_summary(report):
    metrics = report['metrics']
    filter_names = list(report.get('old_names', OLD_NAMES)) + list(report.get('extra_names', EXTRA_NAMES))
    extra_names = list(report.get('extra_names', EXTRA_NAMES))
    static_segments = [
        (item['name'], item['start_s'], item['end_s'])
        for item in report.get('static_segments', (
            {'name': name, 'start_s': start, 'end_s': end}
            for name, start, end in STATIC_SEGMENTS
        ))
    ]
    active_segments = [
        (item['name'], item['start_s'], item['end_s'], item['axis_index'])
        for item in report.get('active_segments', (
            {'name': name, 'start_s': start, 'end_s': end, 'axis_index': axis}
            for name, start, end, axis in ACTIVE_SEGMENTS
        ))
    ]
    descriptions = '；'.join(
        f'{name}={EXTRA_DESCRIPTIONS.get(name, "自定义滤波器")}' for name in extra_names
    )
    reproduction = report['reproduction_max_abs_diff']
    checked = [name for name in OLD_NAMES[1:] if reproduction.get(name) is not None]
    unchecked = [name for name in OLD_NAMES[1:] if reproduction.get(name) is None]
    if checked:
        reproduction_line = '旧算法重放与 CSV 既有列最大绝对差: ' + ', '.join(
            f'{name}={_fmt_diff(reproduction[name])}' for name in checked
        )
        if unchecked:
            reproduction_line += '；未校验: ' + ', '.join(unchecked)
    else:
        reproduction_line = '旧算法重放校验: CSV 未提供完整的 ema/one_euro/kalman 列，已跳过'
    lines = [
        '角度重放对比 — 仅历史帧因果滤波（无摄像头/上传/UDP）',
        f'源文件: {report["source"]}',
        f'{report["frames"]} 帧 | 0.00–{report["end_time_s"]:.2f} s | 实收 {report["capture_fps"]:.2f} FPS | '
        f'无效帧 {report["missing_rows"]} | dt>0.15 s {report["gaps_over_0.15s"]} 次 | 非正 dt {report["nonpositive_dt"]} 次',
        reproduction_line,
        '新滤波器: ' + ', '.join(extra_names) + (f'（{descriptions}）' if descriptions else ''),
        '',
        '一、静态段波动与逐帧差（°；三轴顺序 偏航/俯仰/翻滚）',
    ]
    name_width = max([12] + [_text_width(name) + 1 for name in filter_names])
    headers = ['滤波器']
    for _, start, end in static_segments:
        headers += [
            f'{start:g}–{end:g} s 波动 std',
            f'{start:g}–{end:g} s 逐帧差 |Δ|',
        ]
    widths = [name_width] + [max(25, _text_width(cell) + 1) for cell in headers[1:]]
    lines.append(
        _lpad(headers[0], widths[0])
        + ''.join(_rpad(cell, width) for cell, width in zip(headers[1:], widths[1:]))
    )
    for name in filter_names:
        cells = [name]
        for seg_name, _, _ in static_segments:
            item = metrics[name]['static'].get(seg_name)
            if item is None:
                cells += ['—', '—']
            else:
                cells += [
                    _triplet(item['std_deg'], '{:.2f}'),
                    _triplet(item['mean_abs_diff_deg'], '{:.3f}'),
                ]
        lines.append(
            _lpad(cells[0], widths[0])
            + ''.join(_rpad(cell, width) for cell, width in zip(cells[1:], widths[1:]))
        )
    lines += [
        '  波动=段内标准差；逐帧差=相邻连续样本绝对差均值（RMS 逐帧差见 metrics.csv）。',
        '',
        '二、运动段主轴（每格：延迟ms / 峰值保留% / 过冲° / 相对 raw RMSE°）',
    ]
    active_headers = ['滤波器'] + [
        f'{_active_title(seg_name, start, end)} {AXES[axis]}'
        for seg_name, start, end, axis in active_segments
    ]
    active_widths = [name_width] + [
        max(25, _text_width(cell) + 1) for cell in active_headers[1:]
    ]
    lines.append(
        _lpad(active_headers[0], active_widths[0])
        + ''.join(_rpad(cell, width) for cell, width in zip(active_headers[1:], active_widths[1:]))
    )
    for name in filter_names:
        cells = [name]
        for seg_name, _, _, _ in active_segments:
            item = metrics[name]['active'].get(seg_name)
            if item is None:
                cells.append('—')
                continue
            lag = '—' if item['lag_ms'] is None else f'{item["lag_ms"]:3d}'
            peak = '—' if item['peak_keep_pct'] is None else f'{item["peak_keep_pct"]:5.1f}'
            cells.append(
                f'{lag} / {peak} / {item["overshoot_deg"]:4.2f} / {item["rmse_deg"]:4.2f}'
            )
        lines.append(
            _lpad(cells[0], active_widths[0])
            + ''.join(_rpad(cell, width) for cell, width in zip(cells[1:], active_widths[1:]))
        )
    timing = report['step_timing_us_per_frame_min_of_3']
    lines += [
        '  延迟=0–300 ms 内 1 ms 步长平移 raw 使与滤波输出 MSE 最小（仅重叠样本）；',
        '  峰值保留=段内 max|角度| 与 raw 之比；过冲=超出 raw 段内上/下极值的度数和；RMSE=主轴相对 raw。',
        '',
        '单帧步进耗时（µs/帧，3 次取最小）: '
        + ' | '.join(f'{name}={timing[name]:.1f}' for name in extra_names)
        + f' | 旧四滤波合并={timing["old_bank_4_filters"]:.1f}',
        '',
        '说明与限制',
        '1. 无真值：raw 是未做时间滤波的几何角，含噪声和采集纹波；',
        '   波动、逐帧差、延迟、峰值、过冲、RMSE 全部只相对 raw，不代表真实头姿误差。',
        '2. 延迟是滤波器相对 raw 的波形平移估计，不是传感器或游戏端到端延迟；峰值与过冲还受',
        '   段边界截断和 raw 噪声极值影响。各段只评估主轴，不等同于三轴综合精度。',
        '3. 因果性：新滤波器只用当前与历史输入。自检覆盖首帧直通、实例独立、dt>0.15 s 或',
        '   时间非递增重置（dt=0.15 s 不重置）、合成前缀一致；实际数据前缀与全量输出逐位一致',
        '   （' + ', '.join(f'{k}={v:g}' for k, v in report['actual_prefix_causality_max_abs_diff'].items()) + '）。',
        '4. 无真值/同段调参限制：滤波器参数为固定设计常数，未按段分别整定；若同一录制既用于',
        '   设计观察又用于评估，存在过拟合风险，不能视为独立验证。旧滤波器由 smoothing.Filters',
        '   在同一输入上重放；angles.csv 含旧列时校验一致性。',
        '5. 仅读取给定 angles.csv 并本地写文件；不打开摄像头、不上传、不使用 UDP；',
        '   需要 numpy 及项目内 smoothing/alternatives 模块。',
        '6. 复现: python filter_compare.py --source <angles.csv> --out <新目录>',
    ]
    return '\n'.join(lines)


def _fmt_diff(value):
    if value is None:
        return '—'
    return '0' if value == 0 else f'{value:.3g}'


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(
        description='离线重放 angles.csv，对比旧/新因果旋转滤波器',
        epilog='示例: python filter_compare.py --source angles.csv --out compare-01',
    )
    parser.add_argument(
        '--source', type=Path, required=True,
        help='angles.csv 路径（至少含 time_s 与 raw_yaw/raw_pitch/raw_roll）',
    )
    parser.add_argument(
        '--out', type=Path, required=True,
        help='新的输出目录（已存在且非空时默认拒绝写入）',
    )
    parser.add_argument(
        '--force', action='store_true',
        help='允许写入已存在且非空的输出目录，并覆盖同名结果文件',
    )
    parser.add_argument(
        '--static-segment', action='append', type=parse_static_segment,
        metavar='NAME:START:END',
        help='静态评估段（秒），可重复；给出时替换默认 2–9.5 s 与 56–60 s 两段',
    )
    parser.add_argument(
        '--active-segment', action='append', type=parse_active_segment,
        metavar='NAME:START:END:AXIS',
        help='运动评估段（秒，AXIS 为 yaw/pitch/roll），可重复；给出时替换默认四段',
    )
    parser.add_argument(
        '--allow-recorded-mismatch', action='store_true',
        help='angles.csv 含旧滤波列但重放结果不一致时继续（默认报错）',
    )
    args = parser.parse_args(argv)

    source = args.source.resolve()
    out = args.out.resolve()
    if not source.is_file():
        raise SystemExit(f'找不到源文件: {source}')
    if out.exists():
        if not out.is_dir():
            raise SystemExit(f'输出路径不是目录: {out}')
        if any(out.iterdir()) and not args.force:
            raise SystemExit(
                f'输出目录已存在且非空: {out}\n'
                '请指定新目录，或加 --force 覆盖同名结果文件。'
            )
    if not alternatives.EXTRA_NAMES:
        raise SystemExit('alternatives.EXTRA_NAMES 为空')

    static_segments = tuple(args.static_segment) if args.static_segment else STATIC_SEGMENTS
    active_segments = tuple(args.active_segment) if args.active_segment else ACTIVE_SEGMENTS
    if len({item[0] for item in static_segments}) != len(static_segments):
        raise SystemExit('存在重复的静态段名称')
    if len({item[0] for item in active_segments}) != len(active_segments):
        raise SystemExit('存在重复的运动段名称')

    t, raw, recorded = load_angles(source)
    valid = np.isfinite(t) & np.isfinite(raw).all(axis=1)
    if int(valid.sum()) < 10:
        raise SystemExit('有效样本不足')

    checks = run_checks()
    old_outputs = replay_old(t, raw, valid)
    extra_outputs = replay_extra(t, raw, valid)
    outputs = {}
    outputs.update(old_outputs)
    outputs.update(extra_outputs)

    repro = reproduction_diff(recorded, outputs, valid)
    checked = [name for name in OLD_NAMES[1:] if recorded.get(name) is not None]
    for name in checked:
        diff = repro[name]
        if diff is None or not (diff <= REPRODUCTION_TOL):
            message = f'{name} 重放与 angles.csv 既有列不一致: {diff!r}'
            if args.allow_recorded_mismatch:
                print(f'警告: {message}', file=sys.stderr)
            else:
                raise RuntimeError(message + '；如确需继续请加 --allow-recorded-mismatch')

    prefix_causality = actual_prefix_causality(t, raw, valid, outputs)
    metrics = collect_metrics(t, raw, outputs, static_segments, active_segments)
    timing = time_steps_us(t, raw, valid)

    report = {
        'source': _display_path(source),
        'source_sha256': _sha256(source),
        'frames': int(len(t)),
        'valid_frames': int(valid.sum()),
        'missing_rows': int((~valid).sum()),
        'end_time_s': float(t[-1]),
        'capture_fps': float((len(t) - 1) / t[-1]) if t[-1] > 0 else None,
        'nonpositive_dt': int(np.sum(np.diff(t) <= 0)),
        'gaps_over_0.15s': int(np.sum(np.diff(t) > MAX_GAP_S)),
        'axes': list(AXES),
        'old_names': list(OLD_NAMES),
        'extra_names': list(EXTRA_NAMES),
        'static_segments': [
            {'name': name, 'start_s': start, 'end_s': end}
            for name, start, end in static_segments
        ],
        'active_segments': [
            {
                'name': name, 'start_s': start, 'end_s': end,
                'main_axis': AXES[axis], 'axis_index': axis,
            }
            for name, start, end, axis in active_segments
        ],
        'reproduction_max_abs_diff': repro,
        'reproduction_checked_filters': checked,
        'api_checks': checks,
        'actual_prefix_causality_max_abs_diff': prefix_causality,
        'step_timing_us_per_frame_min_of_3': timing,
        'metrics': metrics,
        'outputs': ['metrics.csv', 'series.csv', 'comparison.json', 'result_zh.txt'],
        'notes': [
            '无真值：raw 为未滤波几何角，所有指标仅相对 raw。',
            '延迟为各运动段主轴相对 raw 的 MSE 最小平移，不是端到端延迟。',
            '滤波器参数为固定设计常数，未按段分别整定；同一录制既用于设计观察又用于评估时存在过拟合风险，不是独立验证集。',
            '仅离线重放 angles.csv；无摄像头、上传或 UDP。',
        ],
    }

    out.mkdir(parents=True, exist_ok=True)
    write_metrics_csv(out / 'metrics.csv', metrics, static_segments, active_segments)
    write_series_csv(out / 'series.csv', t, outputs)
    (out / 'comparison.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding='utf-8',
    )
    summary = format_summary(report)
    (out / 'result_zh.txt').write_text(summary + '\n', encoding='utf-8-sig')

    print(summary)
    print(f'\n输出目录: {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
