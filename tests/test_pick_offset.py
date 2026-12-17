import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pick_offset import PickOffsets, read_offsets, save_offsets


class OffsetTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'runtime' / 'pick_offset.json'
        config = patch('pick_offset.OFFSET_FILE', self.path)
        config.start()
        self.addCleanup(config.stop)

    def test_missing_file_uses_original_offsets_and_save_round_trips(self):
        self.assertEqual(read_offsets(), PickOffsets(-2, 0, -2, -4))
        custom = PickOffsets(-3.5, .1, 1.2, -4.8)
        save_offsets(custom)
        self.assertEqual(read_offsets(), custom)
        save_offsets(PickOffsets())
        self.assertEqual(read_offsets(), PickOffsets())

    def test_expanded_limits_for_both_modes_and_axes(self):
        for values in ((-20, 20, 19.9, -10.1), (15.7, -11, -20, 20)):
            save_offsets(PickOffsets(*values))
            self.assertEqual(read_offsets(), PickOffsets(*values))
        for axis in range(4):
            for invalid in (-20.1, 20.1):
                values = [0.] * 4
                values[axis] = invalid
                with self.assertRaises(ValueError):
                    PickOffsets(*values)

    def test_invalid_or_incomplete_file_cannot_start_with_defaults(self):
        self.path.parent.mkdir()
        for invalid in ('{', '{}', 'null', '{"rotated_y_mm": -4}'):
            self.path.write_text(invalid, encoding='utf-8')
            with self.assertRaises(ValueError):
                read_offsets()
        for invalid in (float('nan'), float('inf'), 0.01, '2', True):
            with self.assertRaises(ValueError):
                PickOffsets(straight_y_mm=invalid)

    def test_failed_replace_preserves_previous_configuration(self):
        save_offsets(PickOffsets())
        with patch.object(Path, 'replace', side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                save_offsets(PickOffsets(rotated_x_mm=1.))
        self.assertEqual(read_offsets(), PickOffsets())
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
