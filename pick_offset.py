"""Fixed base-frame corrections for straight and rotated picks (millimetres)."""
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from tempfile import NamedTemporaryFile


OFFSET_FILE = Path(__file__).resolve().parent / 'runtime' / 'pick_offset.json'
LIMIT_MM = 20


def validate_offset(value):
    if (type(value) not in (int, float) or not -LIMIT_MM <= value <= LIMIT_MM
            or round(value, 1) != value):
        raise ValueError(f'请输入 −{LIMIT_MM} 到 +{LIMIT_MM} mm 之间的数值，最多一位小数。')
    return float(value) if value else 0.


@dataclass(frozen=True)
class PickOffsets:
    straight_x_mm: float = -2.
    straight_y_mm: float = 0.
    rotated_x_mm: float = -2.
    rotated_y_mm: float = -4.

    def __post_init__(self):
        for field in fields(self):
            validate_offset(getattr(self, field.name))

    def xy(self, *, rotated):
        if rotated:
            return self.rotated_x_mm, self.rotated_y_mm
        return self.straight_x_mm, self.straight_y_mm

    def describe(self):
        return (f'直抓 X {self.straight_x_mm:+g} / Y {self.straight_y_mm:+g} mm，'
                f'旋转抓取 X {self.rotated_x_mm:+g} / Y {self.rotated_y_mm:+g} mm')


def read_offsets():
    try:
        data = json.loads(OFFSET_FILE.read_text(encoding='utf-8-sig'))
        if not isinstance(data, dict) or set(data) != {field.name for field in fields(PickOffsets)}:
            raise ValueError('缺少补偿参数')
        return PickOffsets(**data)
    except FileNotFoundError:
        return PickOffsets()
    except (ValueError, TypeError) as exc:
        raise ValueError('补偿文件无效，请在「抓取 XY 补偿」中重新设置并保存。') from exc


def save_offsets(offsets: PickOffsets):
    OFFSET_FILE.parent.mkdir(parents=True, exist_ok=True)
    # A second process can start a batch while the adjustment window is saving.
    temp = NamedTemporaryFile(mode='w', encoding='utf-8', dir=OFFSET_FILE.parent, delete=False)
    path = Path(temp.name)
    try:
        with temp:
            json.dump(asdict(offsets), temp, indent=2)
        path.replace(OFFSET_FILE)
    finally:
        path.unlink(missing_ok=True)
