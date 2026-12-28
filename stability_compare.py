"""Offline replay of the flight controller on one recording.

The recording directory must contain raw.avi and frames.csv. Frames are
decoded and tracked offline with the same Tracker used for recordings; the
tool never opens a camera, never sends UDP and never uploads anything.

Usage (from any directory):
    python stability_compare.py <recording dir> <new output dir>
    python stability_compare.py --recording <recording dir> --out <new output dir>

Optional arguments:
    --baseline series.csv   Output of filter_compare.py to compare against.
                            If omitted, standalone filter outputs are replayed
                            from the tracked raw angles of this recording.
    --previous flight.csv   Optional older flight.csv on the same timeline.
    --stop-window START END Optional stop-manoeuvre window in seconds; the
                            stop metric is skipped when omitted.
    --static-segment / --active-segment
                            Override the default evaluation windows.
    --force                 Allow writing into an existing non-empty output
                            directory and overwrite same-named result files.

Existing non-empty output directories are refused by default. The tool reads
only the recording and optional CSV files and writes features.npz, flight.csv
and console output.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from time import perf_counter

os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
import cv2 as cv
import numpy as np
import psutil

from filter_compare import (
    ACTIVE_SEGMENTS, AXES, STATIC_SEGMENTS, active_metrics,
    parse_active_segment, parse_static_segment, replay_extra, replay_old,
)
from flight import FILTER_LABELS, FlightPose
from recording import times
from tracking import Tracker, angles, neutral

# Roll remains available in the laboratory, not in the flight output.
FLIGHT_SEGMENTS = tuple(segment for segment in ACTIVE_SEGMENTS if segment[3] < 2)


def extract(folder, path, overwrite=False):
    timestamps = times(folder)
    tracker = Tracker()
    video = folder / 'raw.avi'
    cap = cv.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f'无法打开录像: {video}')
    rotations, motion, costs = [], [], []
    try:
        for t in timestamps:
            ok, frame = cap.read()
            if not ok:
                raise ValueError('录像帧数不足')
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            start = perf_counter()
            pose = tracker.update(gray, t)
            costs.append(1000 * (perf_counter() - start))
            rotations.append(pose.rotation if pose.rotation is not None else np.full((3, 3), np.nan))
            motion.append(pose.motion if pose.motion is not None else np.full(3, np.nan))
    finally:
        cap.release()
    mode = 'wb' if overwrite else 'xb'
    with path.open(mode) as dest:
        np.savez(dest, t=timestamps, rot=rotations, v=motion, costs=costs)


def replay(data, name):
    control = FlightPose(name)
    control.calibrate(data['t'][0])
    series = []
    for t, rotation, motion in zip(data['t'], data['rot'], data['v']):
        value, state = control.update(t, rotation, motion if np.isfinite(motion).all() else None)
        if value is None and t >= data['t'][0] + 2.:
            raise ValueError(control.notice or state)
        series.append(value if value is not None else np.full(3, np.nan))
    return np.array(series)


def derive_baseline(data):
    """Replay standalone filters from the tracked raw angles of this recording."""
    t = data['t']
    rot = data['rot']
    calibration = [r for tt, r in zip(t, rot) if tt < 2 and np.isfinite(r).all()]
    try:
        center = neutral(calibration, int((t < 2).sum()))
    except ValueError as exc:
        raise ValueError(f'首两秒校准失败: {exc}') from exc
    raw = np.full((len(t), 3), np.nan)
    valid = np.isfinite(rot).reshape(len(t), -1).all(axis=1)
    for i in np.flatnonzero(valid):
        raw[i] = angles(rot[i], center)
    outputs = {}
    outputs.update(replay_old(t, raw, valid))
    outputs.update(replay_extra(t, raw, valid))
    return outputs


def load_baseline(path, t):
    baseline = np.genfromtxt(path, delimiter=',', names=True)
    names = baseline.dtype.names or ()
    required = ['time_s'] + [f'{name}_{axis}' for name in ['raw', *FILTER_LABELS] for axis in AXES]
    missing = [column for column in required if column not in names]
    if missing:
        raise ValueError(f'{path} 缺少列: {", ".join(missing)}')
    np.testing.assert_allclose(t, baseline['time_s'], atol=1.e-6, rtol=0.)
    return {
        name: np.column_stack([baseline[name + '_' + axis] for axis in AXES])
        for name in ['raw', *FILTER_LABELS]
    }


def speed_changes(t, outputs, start, end, axis):
    mask = (t > start) & (t < end)
    if int(mask.sum()) < 3:
        return (np.nan, np.nan, np.nan)
    speed = np.diff(outputs[mask, axis]) / np.diff(t[mask])
    delta = np.diff(speed)
    return np.sqrt(np.mean(delta**2)), *np.percentile(abs(delta), [95, 99])


def report(t, raw, series, static_segments=None, active_segments=None, stop_window=None):
    if static_segments is None:
        static_segments = STATIC_SEGMENTS
    if active_segments is None:
        active_segments = FLIGHT_SEGMENTS
    for name, outputs in series.items():
        still = []
        for _, lo, hi in static_segments:
            values = outputs[(t >= lo) & (t <= hi)]
            still.append(values.std(axis=0).round(3) if len(values) else np.full(3, np.nan))
        active = [active_metrics(t, raw, outputs, start, end, axis)
                  for _, start, end, axis in active_segments]
        line = [name, 'std', *still]
        if stop_window is not None:
            lo, hi = stop_window
            stop = outputs[(t >= lo) & (t <= hi), 0]
            if len(stop) >= 2:
                # Half the path length beyond net travel counts motion against
                # the net direction. This includes real head motion, not just noise.
                reverse = (abs(np.diff(stop)).sum() - abs(stop[-1] - stop[0])) / 2.
                line += ['stop yaw ptp / total / reverse', round(float(np.ptp(stop)), 2),
                         round(float(abs(np.diff(stop)).sum()), 2), round(float(reverse), 2)]
            else:
                line += ['stop yaw ptp / total / reverse', None, None, None]
        line += [
            'lag ms', [item['lag_ms'] if item is not None else None for item in active],
            'peak %', [round(item['peak_keep_pct'], 1)
                       if item is not None and item['peak_keep_pct'] is not None else None
                       for item in active],
        ]
        print(*line)


def _resolve_path(value, option, flag, parser):
    if value is not None and option is not None and value.resolve() != option.resolve():
        parser.error(f'同时给出了位置参数与 {flag} 选项且路径不同')
    chosen = option if option is not None else value
    if chosen is None:
        parser.error(f'缺少 {flag} 参数')
    return chosen.resolve()


def build_parser():
    parser = argparse.ArgumentParser(
        description='离线回放录制，对比当前飞行控制器与独立滤波器/旧版飞行输出',
        epilog='示例: python stability_compare.py recordings/sample results/run-01 '
               '--stop-window 30 31',
    )
    parser.add_argument('recording_pos', nargs='?', type=Path, metavar='RECORDING',
                        help='含 raw.avi 与 frames.csv 的录制目录')
    parser.add_argument('out_pos', nargs='?', type=Path, metavar='OUT',
                        help='新的输出目录（已存在且非空时默认拒绝写入）')
    parser.add_argument('--recording', type=Path,
                        help='同 RECORDING（可用命名参数替代位置参数）')
    parser.add_argument('--out', type=Path,
                        help='同 OUT（可用命名参数替代位置参数）')
    parser.add_argument('--baseline', type=Path,
                        help='filter_compare.py 生成的 series.csv；省略时从录像跟踪结果重算独立滤波器基线')
    parser.add_argument('--previous', type=Path,
                        help='可选：旧版 flight.csv，按相同时间轴比较')
    parser.add_argument('--previous-label', default='previous',
                        help='--previous 在报告中的标签（默认 previous）')
    parser.add_argument('--stop-window', nargs=2, type=float, metavar=('START', 'END'),
                        help='可选：急停评估窗口（秒），需 START < END；省略则跳过急停指标')
    parser.add_argument('--static-segment', action='append', type=parse_static_segment,
                        metavar='NAME:START:END',
                        help='静态评估段（秒），可重复；给出时替换默认静止段')
    parser.add_argument('--active-segment', action='append', type=parse_active_segment,
                        metavar='NAME:START:END:AXIS',
                        help='运动评估段（秒，AXIS 为 yaw/pitch/roll），可重复；给出时替换默认运动段')
    parser.add_argument('--force', action='store_true',
                        help='允许写入已存在且非空的输出目录，并覆盖同名结果文件')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    folder = _resolve_path(args.recording_pos, args.recording, '--recording', parser)
    out = _resolve_path(args.out_pos, args.out, '--out', parser)
    if not folder.is_dir():
        parser.error(f'录制目录不存在: {folder}')
    if not (folder / 'raw.avi').is_file():
        parser.error(f'录制目录缺少 raw.avi: {folder}')
    if not (folder / 'frames.csv').is_file():
        parser.error(f'录制目录缺少 frames.csv: {folder}')
    if out.exists():
        if not out.is_dir():
            parser.error(f'输出路径不是目录: {out}')
        if any(out.iterdir()) and not args.force:
            parser.error(f'输出目录已存在且非空: {out}；请指定新目录或加 --force')
    if args.baseline is not None and not args.baseline.is_file():
        parser.error(f'找不到 --baseline 文件: {args.baseline}')
    if args.previous is not None and not args.previous.is_file():
        parser.error(f'找不到 --previous 文件: {args.previous}')
    stop_window = None
    if args.stop_window is not None:
        stop_start, stop_end = args.stop_window
        if not (np.isfinite(stop_start) and np.isfinite(stop_end)) or stop_end <= stop_start:
            parser.error('--stop-window 需满足 START < END')
        stop_window = (stop_start, stop_end)

    static_segments = tuple(args.static_segment) if args.static_segment else STATIC_SEGMENTS
    active_segments = tuple(args.active_segment) if args.active_segment else ACTIVE_SEGMENTS
    if len({item[0] for item in static_segments}) != len(static_segments):
        parser.error('存在重复的静态段名称')
    if len({item[0] for item in active_segments}) != len(active_segments):
        parser.error('存在重复的运动段名称')
    flight_segments = tuple(segment for segment in active_segments if segment[3] < 2)

    process = psutil.Process()
    if hasattr(psutil, 'BELOW_NORMAL_PRIORITY_CLASS'):
        try:
            process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        except (OSError, psutil.Error):
            pass
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)

    out.mkdir(parents=True, exist_ok=True)
    extract(folder, out / 'features.npz', overwrite=args.force)
    with np.load(out / 'features.npz') as archive:
        data = dict(archive)
    t = data['t']
    print('Tracking ms mean/P95:', data['costs'].mean(), np.percentile(data['costs'], 95),
          'lost frames:', (~np.isfinite(data['rot'][:, 0, 0])).sum())
    if args.baseline is not None:
        old = load_baseline(args.baseline, t)
        print(f'Baseline: standalone filters from {args.baseline}')
    else:
        old = derive_baseline(data)
        print('Baseline: standalone filters replayed from tracked raw angles')
    report(t, old['raw'], {name: old[name] for name in FILTER_LABELS},
           static_segments, flight_segments, stop_window)
    print('Flight controller including calibration, hold and recovery')
    start = perf_counter()
    series = {name: replay(data, name) for name in FILTER_LABELS}
    print('Average controller us/frame:', (perf_counter() - start) * 1.e6 / (len(t) * len(series)))
    report(t, old['raw'], series, static_segments, flight_segments, stop_window)
    compare = {'current': series['flight_lp']}
    if args.previous is not None:
        prior = np.genfromtxt(args.previous, delimiter=',', names=True)
        names = prior.dtype.names or ()
        required = ['time_s'] + [f'flight_lp_{axis}' for axis in AXES]
        missing = [column for column in required if column not in names]
        if missing:
            raise ValueError(f'{args.previous} 缺少列: {", ".join(missing)}')
        np.testing.assert_allclose(t, prior['time_s'], atol=1.e-6, rtol=0.)
        label = args.previous_label
        compare[label] = np.column_stack([prior['flight_lp_' + axis] for axis in AXES])
        report(t, old['raw'], {label: compare[label]},
               static_segments, flight_segments, stop_window)
    print('Flight LP | adjacent speed changes (deg/s), RMS/P95/P99')
    for segment, start_s, end_s, axis in flight_segments:
        for label, views in compare.items():
            print(segment, label, np.round(speed_changes(t, views, start_s, end_s, axis), 2))
    header = ['time_s'] + [name + '_' + axis for name in series for axis in AXES]
    np.savetxt(out / 'flight.csv', np.column_stack([t, *series.values()]), delimiter=',',
               header=','.join(header), comments='', fmt='%.8f')
    return 0


if __name__ == '__main__':
    sys.exit(main())
