"""Portable One Euro files contain no camera IDs. Only the local store keys by device."""
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import tempfile

from smoothing import Tuning

PROFILE_VERSION = 1
PROFILES_KEY = 'personal_presets'
MAX_PROFILE_BYTES = 16 * 1024
MAX_SETTINGS_BYTES = 256 * 1024
LIMITS = {'min_cutoff': (.4, .75), 'beta': (.07, .14), 'gate': (.8, 1.25), 'fps': (1., 240.)}


def _number(name, value):
    low, high = LIMITS[name]
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f'{name} 必须是 {low:g}～{high:g} 之间的有限数值')
    return float(value)


@dataclass(frozen=True)
class Profile:
    tuning: Tuning
    fps: float

    def __post_init__(self):
        if not isinstance(self.tuning, Tuning):
            raise ValueError('缺少 One Euro 参数')
        for key in ('min_cutoff', 'beta', 'gate'):
            _number(key, getattr(self.tuning, key, None))
        object.__setattr__(self, 'fps', _number('fps', self.fps))


def _payload(profile):
    # Revalidate at the write boundary; never serialize arbitrary object attributes.
    if not isinstance(profile, Profile):
        raise ValueError('无效的个人预设')
    checked = Profile(getattr(profile, 'tuning', None), getattr(profile, 'fps', None))
    p = checked.tuning
    return dict(version=PROFILE_VERSION, filter='one_euro', min_cutoff=p.min_cutoff,
                beta=p.beta, gate=p.gate, fps=checked.fps)


def _parse(data):
    if not isinstance(data, dict) or data.keys() != {'version', 'filter', *LIMITS}:
        raise ValueError('校准文件字段不完整或包含多余字段')
    if type(data['version']) is not int or data['version'] != PROFILE_VERSION:
        raise ValueError('不支持的校准文件版本')
    if data['filter'] != 'one_euro':
        raise ValueError('仅支持 One Euro 校准文件')
    return Profile(Tuning(data['min_cutoff'], data['beta'], data['gate']), data['fps'])


def _path(path):
    try:
        target = Path(path)
    except TypeError as exc:
        raise ValueError('请选择文件') from exc
    if not target.name or '\x00' in str(target) or target.name == '..' or target.is_dir():
        raise ValueError('请选择有效的文件名')
    return target


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('JSON 包含重复字段')
    return result


def _finite(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError('不允许非有限数值')
    return value


def _read(path, limit):
    with path.open('rb') as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError('JSON 文件过大')
    try:
        return json.loads(raw.decode('utf-8-sig'), object_pairs_hook=_unique_object,
                          parse_float=_finite, parse_constant=_finite)
    except (ValueError, RecursionError) as exc:
        raise ValueError('文件不是有效的 UTF-8 JSON，或包含重复字段、非法数值或过深嵌套') from exc


def atomic_json(path, data):
    target = _path(path)
    try:
        text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError('无法保存无效的 JSON 数据') from exc
    if len(text.encode('utf8')) > MAX_SETTINGS_BYTES:
        raise ValueError('设置文件过大，未写入')
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.foxsight-', suffix='.tmp', dir=target.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf8', newline='\n') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, target)
    finally:
        Path(tmp).unlink(missing_ok=True)


def load_profile(path):
    return _parse(_read(_path(path), MAX_PROFILE_BYTES))


def save_profile(path, profile):
    atomic_json(path, _payload(profile))


def _camera(camera_id):
    if (not isinstance(camera_id, str) or not 0 < len(camera_id) <= 128
            or camera_id.strip() != camera_id or not camera_id.isprintable()):
        raise ValueError('摄像头标识无效')
    return camera_id


def _device(record):
    if (not isinstance(record, dict) or record.keys() != {'profile', 'enabled'}
            or type(record['enabled']) is not bool):
        raise ValueError('设备预设记录无效')
    return _parse(record['profile']), record['enabled']


def _records(data):
    entries = data.get(PROFILES_KEY) if isinstance(data, dict) else None
    return entries if isinstance(entries, dict) else {}


def load_device(path, camera_id):
    target = _path(path)
    _camera(camera_id)
    try:
        return _device(_records(_read(target, MAX_SETTINGS_BYTES)).get(camera_id))
    except (OSError, ValueError):
        return None, False


def save_device(path, camera_id, profile, enabled):
    target = _path(path)
    _camera(camera_id)
    if type(enabled) is not bool:
        raise ValueError('预设启用状态必须为布尔值')
    payload = _payload(profile)
    try:
        data = _read(target, MAX_SETTINGS_BYTES)
    except (FileNotFoundError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    profiles = {}
    for key, record in _records(data).items():
        try:
            _camera(key)
            _device(record)
        except ValueError:
            continue
        profiles[key] = record
    profiles[camera_id] = dict(profile=payload, enabled=enabled)
    data[PROFILES_KEY] = profiles
    atomic_json(target, data)
