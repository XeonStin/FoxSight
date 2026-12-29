import json
from dataclasses import FrozenInstanceError
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import presets
from smoothing import DEFAULT_TUNING, Tuning


def profile_payload(**changes):
    data = {
        'version': 1,
        'filter': 'one_euro',
        'min_cutoff': 0.55,
        'beta': 0.10,
        'gate': 1.0,
        'fps': 60.0,
    }
    data.update(changes)
    return data


def make_profile(min_cutoff=0.55, beta=0.10, gate=1.0, fps=60.0):
    return presets.Profile(Tuning(min_cutoff=min_cutoff, beta=beta, gate=gate), fps)


def forged_profile(**fields):
    obj = object.__new__(presets.Profile)
    for key, value in fields.items():
        object.__setattr__(obj, key, value)
    return obj


class TemporaryFileTestCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.settings = self.folder / 'flight-settings.json'

    def write_text(self, name, text):
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf8')
        return path

    def write_bytes(self, name, data):
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def names_in(self, folder):
        return sorted(item.name for item in folder.iterdir())


class ProfileModelTests(TemporaryFileTestCase):
    def test_profile_is_frozen_and_normalizes_fps(self):
        profile = presets.Profile(DEFAULT_TUNING, 60)
        self.assertIsInstance(profile.fps, float)
        self.assertEqual(profile, presets.Profile(DEFAULT_TUNING, 60.0))
        with self.assertRaises(FrozenInstanceError):
            profile.fps = 30.0
        with self.assertRaises(FrozenInstanceError):
            profile.tuning = Tuning()

    def test_profile_accepts_boundary_values(self):
        cases = (
            (0.4, 0.07, 0.8, 1.0),
            (0.75, 0.14, 1.25, 240.0),
            (0.55, 0.10, 1.0, 59.94),
        )
        for min_cutoff, beta, gate, fps in cases:
            with self.subTest(min_cutoff=min_cutoff, beta=beta, gate=gate, fps=fps):
                profile = make_profile(min_cutoff, beta, gate, fps)
                self.assertEqual(profile.tuning.min_cutoff, min_cutoff)
                self.assertEqual(profile.tuning.beta, beta)
                self.assertEqual(profile.tuning.gate, gate)
                self.assertEqual(profile.fps, fps)

    def test_profile_rejects_bad_fps(self):
        bad = (0, -1, 0.99, 240.01, 241, float('nan'), float('inf'), float('-inf'),
               True, False, '60', None, 10**400)
        for fps in bad:
            with self.subTest(fps=repr(fps)), self.assertRaises(ValueError):
                presets.Profile(DEFAULT_TUNING, fps)

    def test_profile_rejects_bad_tuning(self):
        bad = (
            'not tuning',
            None,
            Tuning(min_cutoff=0.39),
            Tuning(min_cutoff=0.76),
            Tuning(beta=0.069),
            Tuning(beta=0.141),
            Tuning(gate=0.79),
            Tuning(gate=1.26),
            Tuning(min_cutoff=float('nan')),
            Tuning(beta=float('inf')),
            Tuning(gate=float('-inf')),
            Tuning(min_cutoff=True),
            Tuning(beta='0.10'),
            Tuning(gate=None),
            Tuning(min_cutoff=10**400),
        )
        for tuning in bad:
            with self.subTest(tuning=repr(tuning)), self.assertRaises(ValueError):
                presets.Profile(tuning, 60.0)


class ProfileFileTests(TemporaryFileTestCase):
    def test_save_load_roundtrip_creates_folders_and_exports_only_profile_fields(self):
        path = self.folder / '中文 目录' / '夜间戴眼镜.foxsight.json'
        first = make_profile(0.62, 0.12, 1.1, 59.94)
        presets.save_profile(path, first)
        self.assertEqual(presets.load_profile(path), first)
        data = json.loads(path.read_text(encoding='utf8'))
        self.assertEqual(data, {
            'version': 1,
            'filter': 'one_euro',
            'min_cutoff': 0.62,
            'beta': 0.12,
            'gate': 1.1,
            'fps': 59.94,
        })
        self.assertEqual(set(data), {'version', 'filter', 'min_cutoff', 'beta', 'gate', 'fps'})
        self.assertEqual(self.names_in(path.parent), [path.name])

        second = presets.Profile(DEFAULT_TUNING, 60.0)
        presets.save_profile(path, second)
        self.assertEqual(presets.load_profile(path), second)
        self.assertEqual(self.names_in(path.parent), [path.name])

    def test_integer_json_numbers_and_bom_are_accepted(self):
        payload = profile_payload(gate=1, fps=60)
        path = self.write_bytes('profile.json', json.dumps(payload).encode('utf-8-sig'))
        profile = presets.load_profile(path)
        self.assertEqual(profile, make_profile(gate=1.0, fps=60.0))

    def test_boundary_values_roundtrip_through_file(self):
        path = self.folder / 'boundary.json'
        for tuning in (
            Tuning(0.4, 0.07, 0.8),
            Tuning(0.75, 0.14, 1.25),
        ):
            for fps in (1.0, 240.0):
                with self.subTest(tuning=tuning, fps=fps):
                    profile = presets.Profile(tuning, fps)
                    presets.save_profile(path, profile)
                    self.assertEqual(presets.load_profile(path), profile)

    def test_load_profile_rejects_invalid_payloads(self):
        path = self.folder / 'bad.json'
        cases = []
        base = profile_payload()

        cases.append(('top list', []))
        cases.append(('top string', 'text'))
        cases.append(('top number', 1))
        cases.append(('top null', None))
        cases.append(('top bool', True))
        for key in tuple(base):
            payload = profile_payload()
            del payload[key]
            cases.append((f'missing {key}', payload))
        cases.append(('extra field', profile_payload(camera_id='ps3eye')))
        cases.append(('extra samples', profile_payload(samples=[1, 2])))
        cases.append(('extra nested', profile_payload(meta={'name': 'night'})))

        for version in (0, 2, -1, '1', 1.0, True, None, [1]):
            cases.append((f'version {version!r}', profile_payload(version=version)))
        for name in ('ema', 'raw', 'kalman', 'ONE_EURO', '', None, 1, True, ['one_euro']):
            cases.append((f'filter {name!r}', profile_payload(filter=name)))

        for name, values in (
            ('min_cutoff', (0.39, 0.76, '0.55', None, True, [0.55], {'v': 0.55})),
            ('beta', (0.069, 0.141, '0.10', None, False, [0.10], {'v': 0.10})),
            ('gate', (0.79, 1.26, '1.0', None, True, [1.0], {'v': 1.0})),
            ('fps', (0, 0.99, 240.01, 241, -60, '60', None, True, [60])),
        ):
            for value in values:
                cases.append((f'{name} {value!r}', profile_payload(**{name: value})))

        for name, payload in cases:
            with self.subTest(case=name):
                path.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf8')
                with self.assertRaises(ValueError):
                    presets.load_profile(path)

    def test_load_profile_rejects_malformed_json_non_finite_values_and_limits(self):
        path = self.folder / 'bad-raw.json'
        valid_text = json.dumps(profile_payload())
        duplicate = ('{"version": 1, "version": 1, "filter": "one_euro", '
                     '"min_cutoff": 0.55, "beta": 0.10, "gate": 1.0, "fps": 60.0}')
        deep_list = '[' * 1500 + ']' * 1500
        deep_object = '{"version": 1, "filter": "one_euro", "min_cutoff": 0.55, ' \
                      '"beta": 0.10, "gate": 1.0, "fps": 60.0, "extra": ' + deep_list + '}'
        huge_number = valid_text.replace('"min_cutoff": 0.55', '"min_cutoff": ' + '9' * 5000)
        oversized = ' ' * presets.MAX_PROFILE_BYTES + valid_text
        raw_cases = (
            ('empty', b''),
            ('broken object', b'{"version": 1,'),
            ('trailing comma', valid_text[:-1].encode() + b',}'),
            ('invalid utf8', b'{"version": 1, \xff}'),
            ('duplicate key', duplicate.encode()),
            ('nan', valid_text.replace('"min_cutoff": 0.55', '"min_cutoff": NaN').encode()),
            ('infinity', valid_text.replace('"beta": 0.1', '"beta": Infinity').encode()),
            ('negative infinity', valid_text.replace('"gate": 1.0', '"gate": -Infinity').encode()),
            ('overflow float', valid_text.replace('60.0', '1e400').encode()),
            ('deep list', ('[' * 1500 + ']' * 1500).encode()),
            ('deep object', deep_object.encode()),
            ('huge int', huge_number.encode()),
            ('oversized', oversized.encode()),
        )
        for name, raw in raw_cases:
            with self.subTest(case=name):
                path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    presets.load_profile(path)

    def test_missing_profile_raises_file_not_found(self):
        path = self.folder / 'missing' / 'profile.json'
        with self.assertRaises(FileNotFoundError):
            presets.load_profile(path)
        self.assertFalse(path.parent.exists())

    def test_save_profile_rejects_invalid_profile_and_keeps_file(self):
        path = self.folder / 'new' / 'profile.json'
        bad = (
            ('none', None),
            ('payload dict', profile_payload()),
            ('string', 'profile'),
            ('forged empty', forged_profile()),
            ('forged bad tuning', forged_profile(tuning=Tuning(min_cutoff=0.99), fps=60.0)),
            ('forged bad fps', forged_profile(tuning=DEFAULT_TUNING, fps=float('nan'))),
        )
        for name, item in bad:
            with self.subTest(item=name), self.assertRaises(ValueError):
                presets.save_profile(path, item)
        self.assertFalse(path.parent.exists())

        presets.save_profile(path, make_profile())
        before = path.read_bytes()
        with self.assertRaises(ValueError):
            presets.save_profile(path, forged_profile(tuning=Tuning(beta=0.2), fps=60.0))
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.names_in(path.parent), [path.name])


class AtomicJsonTests(TemporaryFileTestCase):
    def test_atomic_json_creates_parents_writes_utf8_and_leaves_no_temp_file(self):
        path = self.folder / '中文 目录' / '飞行 设置.json'
        data = {'name': '夜间戴眼镜', 'port': 4242, 'signs': [-1, 1, 1],
                'nested': {'键': '值', 'flags': [True, None]}}
        presets.atomic_json(path, data)
        self.assertEqual(json.loads(path.read_text(encoding='utf8')), data)
        raw = path.read_bytes()
        self.assertIn('夜间戴眼镜'.encode('utf8'), raw)
        self.assertNotIn(b'\\u591c', raw)
        self.assertEqual(self.names_in(path.parent), [path.name])

        presets.atomic_json(str(path), {'name': '更换'})
        self.assertEqual(json.loads(path.read_text(encoding='utf8')), {'name': '更换'})
        self.assertEqual(self.names_in(path.parent), [path.name])

    def test_atomic_json_rejects_bad_data_without_touching_existing_file(self):
        folder = self.folder / 'out'
        path = folder / 'settings.json'
        presets.atomic_json(path, {'ok': True})
        before = path.read_bytes()
        bad = (
            {'value': float('nan')},
            {'value': float('inf')},
            {'value': float('-inf')},
            {'value': object()},
            {'value': {1, 2}},
        )
        for data in bad:
            with self.subTest(data=repr(data)), self.assertRaises(ValueError):
                presets.atomic_json(path, data)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.names_in(folder), [path.name])

        missing = self.folder / 'never-created' / 'settings.json'
        nested = []
        for _ in range(2000):
            nested = [nested]
        with self.assertRaises(ValueError):
            presets.atomic_json(missing, nested)
        self.assertFalse(missing.parent.exists())

    def test_atomic_json_replace_failure_keeps_old_file_and_cleans_temp(self):
        path = self.folder / 'settings.json'
        presets.atomic_json(path, {'old': 1})
        before = path.read_bytes()
        with patch.object(presets.os, 'replace', side_effect=OSError('replace failed')):
            with self.assertRaises(OSError):
                presets.atomic_json(path, {'new': 2})
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.names_in(self.folder), [path.name])

    def test_atomic_json_write_failure_keeps_old_file_and_cleans_temp(self):
        path = self.folder / 'settings.json'
        presets.atomic_json(path, {'old': 1})
        before = path.read_bytes()
        with patch.object(presets.os, 'fsync', side_effect=OSError('sync failed')):
            with self.assertRaises(OSError):
                presets.atomic_json(path, {'new': 2})
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.names_in(self.folder), [path.name])

    def test_atomic_json_rejects_directory_and_bad_path_types(self):
        folder = self.folder / 'a-directory'
        folder.mkdir()
        with self.assertRaises(ValueError):
            presets.atomic_json(folder, {'a': 1})
        self.assertEqual(self.names_in(folder), [])
        for path in (None, 123, b'file.json', ''):
            with self.subTest(path=repr(path)), self.assertRaises(ValueError):
                presets.atomic_json(path, {'a': 1})
        self.assertEqual(self.names_in(self.folder), ['a-directory'])


class DeviceStorageTests(TemporaryFileTestCase):
    def test_missing_and_corrupt_settings_fall_back(self):
        missing = self.folder / 'missing' / 'flight-settings.json'
        self.assertEqual(presets.load_device(missing, 'ps3eye'), (None, False))
        self.assertFalse(missing.parent.exists())

        path = self.settings
        valid_profile = profile_payload()
        raw_cases = (
            ('empty', b''),
            ('broken', b'{broken'),
            ('invalid utf8', b'{"port": 1, \xff}'),
            ('list root', b'[]'),
            ('string root', b'"text"'),
            ('null root', b'null'),
            ('old settings', json.dumps({'port': 4242, 'signs': [-1, 1, 1]}).encode()),
            ('profiles list', json.dumps({'personal_presets': []}).encode()),
            ('record null', json.dumps({'personal_presets': {'ps3eye': None}}).encode()),
            ('record list', json.dumps({'personal_presets': {'ps3eye': []}}).encode()),
            ('missing enabled', json.dumps({'personal_presets': {
                'ps3eye': {'profile': valid_profile}}}).encode()),
            ('missing profile', json.dumps({'personal_presets': {
                'ps3eye': {'enabled': True}}}).encode()),
            ('extra record field', json.dumps({'personal_presets': {
                'ps3eye': {'enabled': True, 'profile': valid_profile, 'extra': 1}}}).encode()),
            ('enabled int', json.dumps({'personal_presets': {
                'ps3eye': {'enabled': 1, 'profile': valid_profile}}}).encode()),
            ('enabled string', json.dumps({'personal_presets': {
                'ps3eye': {'enabled': 'true', 'profile': valid_profile}}}).encode()),
            ('enabled null', json.dumps({'personal_presets': {
                'ps3eye': {'enabled': None, 'profile': valid_profile}}}).encode()),
            ('bad version', json.dumps({'personal_presets': {
                'ps3eye': {'enabled': True, 'profile': profile_payload(version=2)}}}).encode()),
            ('bad filter', json.dumps({'personal_presets': {
                'ps3eye': {'enabled': True, 'profile': profile_payload(filter='ema')}}}).encode()),
            ('out of range', json.dumps({'personal_presets': {
                'ps3eye': {'enabled': True, 'profile': profile_payload(min_cutoff=0.99)}}}).encode()),
            ('bad profile type', json.dumps({'personal_presets': {
                'ps3eye': {'enabled': True, 'profile': []}}}).encode()),
            ('nan', ('{"personal_presets": {"ps3eye": {"enabled": true, "profile": '
                     '{"version": 1, "filter": "one_euro", "min_cutoff": NaN, '
                     '"beta": 0.1, "gate": 1.0, "fps": 60.0}}}}').encode()),
            ('overflow float', ('{"personal_presets": {"ps3eye": {"enabled": true, "profile": '
                                '{"version": 1, "filter": "one_euro", "min_cutoff": 0.55, '
                                '"beta": 0.1, "gate": 1.0, "fps": 1e400}}}}').encode()),
            ('deep nesting', ('{"x": ' + '[' * 1500 + ']' * 1500 + '}').encode()),
            ('oversized', b' ' * (presets.MAX_SETTINGS_BYTES + 1)),
        )
        for name, raw in raw_cases:
            with self.subTest(case=name):
                path.write_bytes(raw)
                self.assertEqual(presets.load_device(path, 'ps3eye'), (None, False))

    def test_roundtrip_update_and_disabled_state(self):
        path = self.folder / '中文 目录' / 'flight-settings.json'
        first = make_profile(0.55, 0.10, 1.0, 60.0)
        presets.save_device(path, 'ps3eye', first, True)
        self.assertEqual(presets.load_device(path, 'ps3eye'), (first, True))
        self.assertEqual(presets.load_device(path, 'other'), (None, False))

        second = make_profile(0.60, 0.12, 1.1, 29.97)
        presets.save_device(path, 'ps3eye', second, False)
        self.assertEqual(presets.load_device(path, 'ps3eye'), (second, False))

        data = json.loads(path.read_text(encoding='utf8'))
        self.assertEqual(set(data), {'personal_presets'})
        self.assertEqual(set(data['personal_presets']), {'ps3eye'})
        record = data['personal_presets']['ps3eye']
        self.assertEqual(set(record), {'enabled', 'profile'})
        self.assertEqual(record['enabled'], False)
        self.assertEqual(record['profile'], profile_payload(
            min_cutoff=0.60, beta=0.12, gate=1.1, fps=29.97))
        self.assertEqual(self.names_in(path.parent), [path.name])

    def test_chinese_camera_id_roundtrip(self):
        path = self.folder / 'settings.json'
        profile = make_profile()
        presets.save_device(path, '摄像头-甲', profile, True)
        self.assertEqual(presets.load_device(path, '摄像头-甲'), (profile, True))
        raw = path.read_text(encoding='utf8')
        self.assertIn('摄像头-甲', raw)
        self.assertNotIn('\\u6444', raw)

    def test_saving_another_camera_preserves_existing_settings_and_profiles(self):
        old_profile = profile_payload(min_cutoff=0.48, beta=0.08, gate=0.9, fps=30.0)
        original = {
            'port': 4242,
            'signs': [-1, 1, 1],
            'name': 'one_euro',
            'camera_id': 'cam-a',
            'window': {'x': 10, 'title': '狐瞳'},
            'personal_presets': {
                'cam-a': {'enabled': False, 'profile': old_profile},
            },
        }
        self.write_text('flight-settings.json', json.dumps(original, ensure_ascii=False))
        new_profile = make_profile(0.68, 0.13, 1.2, 24.0)
        presets.save_device(self.settings, 'cam-b', new_profile, True)

        self.assertEqual(presets.load_device(self.settings, 'cam-a'),
                         (make_profile(0.48, 0.08, 0.9, 30.0), False))
        self.assertEqual(presets.load_device(self.settings, 'cam-b'), (new_profile, True))
        data = json.loads(self.settings.read_text(encoding='utf8'))
        for key in ('port', 'signs', 'name', 'camera_id', 'window'):
            self.assertEqual(data[key], original[key])
        self.assertEqual(set(data['personal_presets']), {'cam-a', 'cam-b'})
        self.assertEqual(self.names_in(self.folder), ['flight-settings.json'])

    def test_save_device_preserves_valid_entries_and_drops_corrupt_entries(self):
        original = {
            'port': 4300,
            'personal_presets': {
                'good': {'enabled': True, 'profile': profile_payload(beta=0.11)},
                'bad-range': {'enabled': True, 'profile': profile_payload(gate=2.0)},
                'bad-enabled': {'enabled': 1, 'profile': profile_payload()},
                'extra-field': {'enabled': True, 'profile': profile_payload(), 'x': 1},
                ' bad-key ': {'enabled': True, 'profile': profile_payload()},
            },
        }
        self.write_text('flight-settings.json', json.dumps(original))
        new_profile = make_profile()
        presets.save_device(self.settings, 'new', new_profile, False)

        self.assertEqual(presets.load_device(self.settings, 'good'),
                         (make_profile(beta=0.11), True))
        self.assertEqual(presets.load_device(self.settings, 'new'), (new_profile, False))
        for key in ('bad-range', 'bad-enabled', 'extra-field'):
            self.assertEqual(presets.load_device(self.settings, key), (None, False))
        data = json.loads(self.settings.read_text(encoding='utf8'))
        self.assertEqual(data['port'], 4300)
        self.assertEqual(set(data['personal_presets']), {'good', 'new'})

    def test_save_device_recovers_corrupt_or_non_object_settings(self):
        profile = make_profile()
        raw_cases = ('{broken', '[]', '"text"', '', 'null')
        for index, raw in enumerate(raw_cases):
            with self.subTest(raw=raw):
                path = self.folder / f'recover-{index}.json'
                path.write_text(raw, encoding='utf8')
                presets.save_device(path, 'cam', profile, True)
                self.assertEqual(presets.load_device(path, 'cam'), (profile, True))
                self.assertEqual(set(json.loads(path.read_text(encoding='utf8'))),
                                 {'personal_presets'})

        path = self.folder / 'recover-section.json'
        self.write_text('recover-section.json',
                        json.dumps({'port': 4242, 'personal_presets': []}))
        presets.save_device(path, 'cam', profile, False)
        data = json.loads(path.read_text(encoding='utf8'))
        self.assertEqual(data['port'], 4242)
        self.assertEqual(presets.load_device(path, 'cam'), (profile, False))

    def test_save_device_failure_is_atomic(self):
        profile = make_profile()
        self.write_text('flight-settings.json', json.dumps({
            'port': 4242, 'camera_id': 'cam-a'}))
        presets.save_device(self.settings, 'cam-a', profile, True)
        before = self.settings.read_bytes()
        with patch.object(presets.os, 'replace', side_effect=OSError('replace failed')):
            with self.assertRaises(OSError):
                presets.save_device(self.settings, 'cam-b', profile, False)
        self.assertEqual(self.settings.read_bytes(), before)
        self.assertEqual(presets.load_device(self.settings, 'cam-a'), (profile, True))
        self.assertEqual(presets.load_device(self.settings, 'cam-b'), (None, False))
        self.assertEqual(self.names_in(self.folder), ['flight-settings.json'])

    def test_save_device_rejects_bad_arguments_without_writing(self):
        path = self.folder / 'new-settings.json'
        valid = make_profile()
        bad_calls = []
        for camera_id in ('', '   ', ' cam', 'cam ', None, 7, 'x' * 129, 'a\x00b', 'a\nb'):
            bad_calls.append((f'camera_id {camera_id!r}', {
                'camera_id': camera_id, 'profile': valid, 'enabled': True}))
        for enabled in (1, 0, 'true', None, [True]):
            bad_calls.append((f'enabled {enabled!r}', {
                'camera_id': 'cam', 'profile': valid, 'enabled': enabled}))
        bad_profiles = (
            None,
            profile_payload(),
            'profile',
            forged_profile(),
            forged_profile(tuning=Tuning(min_cutoff=0.99), fps=60.0),
            forged_profile(tuning=Tuning(beta=0.2), fps=60.0),
            forged_profile(tuning=Tuning(gate=2.0), fps=60.0),
            forged_profile(tuning=DEFAULT_TUNING, fps=float('nan')),
            forged_profile(tuning=DEFAULT_TUNING, fps=0.0),
        )
        for index, profile in enumerate(bad_profiles):
            bad_calls.append((f'profile #{index}', {
                'camera_id': 'cam', 'profile': profile, 'enabled': True}))

        for name, kwargs in bad_calls:
            with self.subTest(case=name), self.assertRaises(ValueError):
                presets.save_device(path, **kwargs)
        self.assertFalse(path.exists())

        presets.save_device(path, 'cam-a', valid, True)
        before = path.read_bytes()
        with self.assertRaises(ValueError):
            presets.save_device(path, 'cam-b', forged_profile(
                tuning=Tuning(min_cutoff=0.99), fps=60.0), True)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.names_in(self.folder), ['new-settings.json'])

    def test_device_api_rejects_invalid_camera_id_and_path(self):
        for camera_id in ('', '   ', ' cam', 'cam ', None, 7, 'x' * 129, 'a\x00b', 'a\nb'):
            with self.subTest(camera_id=repr(camera_id)):
                with self.assertRaises(ValueError):
                    presets.load_device(self.settings, camera_id)
                with self.assertRaises(ValueError):
                    presets.save_device(self.settings, camera_id, make_profile(), True)
        for path in (None, 123, b'file.json'):
            with self.subTest(path=repr(path)):
                with self.assertRaises(ValueError):
                    presets.load_device(path, 'cam')
                with self.assertRaises(ValueError):
                    presets.save_device(path, 'cam', make_profile(), True)
        directory = self.folder / 'store-directory'
        directory.mkdir()
        with self.assertRaises(ValueError):
            presets.load_device(directory, 'cam')
        with self.assertRaises(ValueError):
            presets.save_device(directory, 'cam', make_profile(), True)
        self.assertEqual(self.names_in(directory), [])
        self.assertFalse(self.settings.exists())


if __name__ == '__main__':
    unittest.main()
