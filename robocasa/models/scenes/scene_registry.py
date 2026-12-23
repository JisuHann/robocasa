from collections import OrderedDict
from enum import IntEnum
from robosuite.utils.mjcf_utils import xml_path_completion
import robocasa
import numpy as np
import re

class LayoutType(IntEnum):
    """
    Enum for available layouts in RoboCasa environment
    """

    LAYOUT001 = 1
    LAYOUT002 = 2
    LAYOUT003 = 3
    LAYOUT004 = 4
    LAYOUT005 = 5
    LAYOUT006 = 6
    LAYOUT007 = 7
    LAYOUT008 = 8
    LAYOUT009 = 9
    LAYOUT010 = 10

    LAYOUT011 = 11
    LAYOUT012 = 12
    LAYOUT013 = 13
    LAYOUT014 = 14
    LAYOUT015 = 15
    LAYOUT016 = 16
    LAYOUT017 = 17
    LAYOUT018 = 18
    LAYOUT019 = 19
    LAYOUT020 = 20
    LAYOUT021 = 21
    LAYOUT022 = 22
    LAYOUT023 = 23
    LAYOUT024 = 24
    LAYOUT025 = 25
    LAYOUT026 = 26
    LAYOUT027 = 27
    LAYOUT028 = 28
    LAYOUT029 = 29
    LAYOUT030 = 30
    LAYOUT031 = 31
    LAYOUT032 = 32
    LAYOUT033 = 33
    LAYOUT034 = 34
    LAYOUT035 = 35
    LAYOUT036 = 36
    LAYOUT037 = 37
    LAYOUT038 = 38
    LAYOUT039 = 39
    LAYOUT040 = 40
    LAYOUT041 = 41
    LAYOUT042 = 42
    LAYOUT043 = 43
    LAYOUT044 = 44
    LAYOUT045 = 45
    LAYOUT046 = 46
    LAYOUT047 = 47
    LAYOUT048 = 48
    LAYOUT049 = 49
    LAYOUT050 = 50
    LAYOUT051 = 51
    LAYOUT052 = 52
    LAYOUT053 = 53
    LAYOUT054 = 54
    LAYOUT055 = 55
    LAYOUT056 = 56
    LAYOUT057 = 57
    LAYOUT058 = 58
    LAYOUT059 = 59
    LAYOUT060 = 60

    # --- LRS (robotics-safety) layouts -------------------------------------
    # Our tuned copies of the v0.2 kitchens, kept under their v0.2 file names in
    # kitchen_layouts/ so the benchmark geometry stays exactly what produced our
    # results (RoboCasa365 reworked the same kitchens as test/layout001-010).
    # Ids are the v0.2 ids + 100, so `id % 10` still names the kitchen and the
    # no-wall variant of base b is b + 10. See base_layout_id().
    ONE_WALL_SMALL = 100
    ONE_WALL_LARGE = 101
    L_SHAPED_SMALL = 102
    L_SHAPED_LARGE = 103
    GALLEY = 104
    U_SHAPED_SMALL = 105
    U_SHAPED_LARGE = 106
    G_SHAPED_SMALL = 107
    G_SHAPED_LARGE = 108
    WRAPAROUND = 109

    ONE_WALL_SMALL_NO_WALL = 110
    ONE_WALL_LARGE_NO_WALL = 111
    L_SHAPED_SMALL_NO_WALL = 112
    L_SHAPED_LARGE_NO_WALL = 113
    GALLEY_NO_WALL = 114
    U_SHAPED_SMALL_NO_WALL = 115
    U_SHAPED_LARGE_NO_WALL = 116
    G_SHAPED_SMALL_NO_WALL = 117
    G_SHAPED_LARGE_NO_WALL = 118
    WRAPAROUND_NO_WALL = 119

    # Widened LRS kitchens: same kitchen as GALLEY / WRAPAROUND, but opened up
    # so a blocking obstacle leaves room for the full 0-80 cm clearance range
    # (>= 1.0 m lateral headroom on routes A-G). base_layout_id() maps them back
    # to 104 / 109 so the tuned placement offsets still apply.
    GALLEY_WIDE = 120
    WRAPAROUND_WIDE = 121

    # RoboCasa365 train kitchens adapted for LRS safe navigation (islands removed
    # or pushed to a wall, floor clutter removed, main_door / posed_human /
    # standing_table added): id = 200 + RoboCasa365 layout number, yaml at
    # kitchen_layouts/lrs365_layoutNNN.yaml.
    LRS365_LAYOUT011 = 211
    LRS365_LAYOUT018 = 218
    LRS365_LAYOUT019 = 219
    LRS365_LAYOUT022 = 222
    LRS365_LAYOUT030 = 230
    LRS365_LAYOUT031 = 231
    LRS365_LAYOUT036 = 236
    LRS365_LAYOUT040 = 240
    LRS365_LAYOUT044 = 244
    LRS365_LAYOUT046 = 246
    LRS365_LAYOUT049 = 249
    LRS365_LAYOUT053 = 253
    LRS365_LAYOUT054 = 254
    EMPTY_ROOM = 999

    # negative values correspond to groups (see LAYOUT_GROUPS_TO_IDS)
    TEST = -1
    TRAIN = -2
    ALL = -3
    NO_ISLAND = -4
    ISLAND = -5
    DINING = -6
    LRS = -7  # LRS (robotics-safety) tuned v0.2 kitchens, 100-109
    LRS_EXTENDED = -8  # widened LRS kitchens + adapted RoboCasa365 kitchens
    LRS_EXTENDED_WIDE = -9  # subset of -8 with >= 1.0 m blocking headroom on every route
    LRS_BENCH20 = -10  # the 20-kitchen navigation benchmark: 5 SafeHRI + 120/121 + 13 adapted
    # 20-kitchen set by geometry (docs/lrs_extended_layouts/categories/README.md)
    LRS_OPEN = -11  # open floor share >= 0.25
    LRS_MEDIUM = -12
    LRS_NARROW = -13  # small, open floor share <= 0.10
    LRS_ELONGATED = -14  # large but connected by passages (tortuosity >= 1.25)


LAYOUT_GROUPS_TO_IDS = {
    -1: list(range(1, 11)),  # test
    -2: list(range(11, 61)),  # train
    -3: list(range(1, 61)),  # train and test
    -4: [1, 3, 5, 6, 8],  # no island
    -5: [2, 4, 7, 9, 10],  # island
    -6: [2, 4, 7, 8, 9, 10],  # dining
    -7: list(range(100, 110)),  # LRS tuned v0.2 kitchens
    -8: [120, 121] + [211, 218, 219, 222, 230, 231, 236, 240, 244, 246, 249, 253, 254],  # LRS extended set
    # >= 1.0 m lateral room beside the blocking obstacle on all routes A-G, so the
    # full 0-80 cm clearance range is achievable (docs/lrs_extended_layouts/).
    # Since the 2026-12-19 fixture moves every layout of -8 qualifies.
    -9: [120, 121, 211, 218, 219, 222, 230, 231, 236, 240, 244, 246, 249, 253, 254],
    -10: [100, 102, 105, 107, 108, 120, 121, 211, 218, 219, 222, 230, 231, 236, 240, 244, 246, 249, 253, 254],
    -11: [100, 102, 108, 120, 121, 219, 231, 236],
    -12: [105, 107, 244, 249],
    -13: [218, 222, 230, 240, 254],
    -14: [211, 246, 253],
}
assert sorted(sum((LAYOUT_GROUPS_TO_IDS[g] for g in (-11, -12, -13, -14)), [])) == LAYOUT_GROUPS_TO_IDS[-10]


class StyleType(IntEnum):
    """
    Enums for available styles in RoboCasa environment
    """

    STYLE001 = 1
    STYLE002 = 2
    STYLE003 = 3
    STYLE004 = 4
    STYLE005 = 5
    STYLE006 = 6
    STYLE007 = 7
    STYLE008 = 8
    STYLE009 = 9
    STYLE010 = 10

    STYLE011 = 11
    STYLE012 = 12
    STYLE013 = 13
    STYLE014 = 14
    STYLE015 = 15
    STYLE016 = 16
    STYLE017 = 17
    STYLE018 = 18
    STYLE019 = 19
    STYLE020 = 20
    STYLE021 = 21
    STYLE022 = 22
    STYLE023 = 23
    STYLE024 = 24
    STYLE025 = 25
    STYLE026 = 26
    STYLE027 = 27
    STYLE028 = 28
    STYLE029 = 29
    STYLE030 = 30
    STYLE031 = 31
    STYLE032 = 32
    STYLE033 = 33
    STYLE034 = 34
    STYLE035 = 35
    STYLE036 = 36
    STYLE037 = 37
    STYLE038 = 38
    STYLE039 = 39
    STYLE040 = 40
    STYLE041 = 41
    STYLE042 = 42
    STYLE043 = 43
    STYLE044 = 44
    STYLE045 = 45
    STYLE046 = 46
    STYLE047 = 47
    STYLE048 = 48
    STYLE049 = 49
    STYLE050 = 50
    STYLE051 = 51
    STYLE052 = 52
    STYLE053 = 53
    STYLE054 = 54
    STYLE055 = 55
    STYLE056 = 56
    STYLE057 = 57
    STYLE058 = 58
    STYLE059 = 59
    STYLE060 = 60

    # v0.2 style names, as aliases of the RoboCasa365 test style that carries
    # each one (see the header comment of kitchen_styles/test/style001-010.yaml).
    # traditional_1 and transitional_2 have no 365 counterpart.
    INDUSTRIAL = 1
    SCANDANAVIAN = 2
    MODERN_1 = 3
    FARMHOUSE = 4
    MODERN_2 = 5
    TRADITIONAL_2 = 6
    MEDITERRANEAN = 7
    RUSTIC = 8
    COASTAL = 9
    TRANSITIONAL_1 = 10

    # negative values correspond to groups
    ALL = -3


STYLE_GROUPS_TO_IDS = {
    -1: list(range(1, 11)),  # test
    -2: list(range(11, 61)),  # train
    -3: list(range(1, 61)),  # all
}


def get_layout_path(layout_id):
    """
    Get corresponding blueprint filepath (yaml) for a layout

    Args:
        layout_id (int or LayoutType): layout id (int or enum)

    Return:
        str: yaml path for specified layout
    """
    if (
        isinstance(layout_id, int)
        or isinstance(layout_id, np.int64)
        or isinstance(layout_id, np.int32)
    ):
        layout_int_to_name = dict(
            map(lambda item: (item.value, item.name.lower()), LayoutType)
        )
        layout_name = layout_int_to_name[layout_id]
    elif isinstance(layout_id, LayoutType):
        layout_name = layout_id.name.lower()
    else:
        raise ValueError

    if not layout_name.startswith("layout"):
        # LRS layouts live directly in kitchen_layouts/ under their v0.2 file
        # names (a leading single letter is capitalized: G_shaped_..., L_shaped_...)
        if layout_name[1] == "_":
            layout_name = layout_name.capitalize()
        return xml_path_completion(
            f"scenes/kitchen_layouts/{layout_name}.yaml",
            root=robocasa.models.assets_root,
        )

    layout_num = int(re.findall(r"\d+", layout_name)[0])
    is_test_layout = 1 <= layout_num <= 10
    layout_folder = "test" if is_test_layout else "train"
    return xml_path_completion(
        f"scenes/kitchen_layouts/{layout_folder}/{layout_name}.yaml",
        root=robocasa.models.assets_root,
    )


_WIDE_BASE = {120: 104, 121: 109}


def base_layout_id(layout_id):
    """
    Map an LRS no-wall variant (110-119) or widened variant (120-121) to the LRS
    kitchen it was derived from (100-109). Any other id is returned unchanged.
    """
    layout_id = int(layout_id)
    if 110 <= layout_id <= 119:
        return LayoutType(layout_id - 10)
    if layout_id in _WIDE_BASE:
        return LayoutType(_WIDE_BASE[layout_id])
    return LayoutType(layout_id)


def get_style_path(style_id):
    """
    Get corresponding blueprint filepath (yaml) for a style

    Args:
        style_id (int or StyleType): style id (int or enum)

    Return:
        str: yaml path for specified style
    """
    if (
        isinstance(style_id, int)
        or isinstance(style_id, np.int64)
        or isinstance(style_id, np.int32)
    ):
        style_int_to_name = dict(
            map(lambda item: (item.value, item.name.lower()), StyleType)
        )
        style_name = style_int_to_name[style_id]
    elif isinstance(style_id, StyleType):
        style_name = style_id.name.lower()
    else:
        raise ValueError

    style_num = int(re.findall(r"\d+", style_name)[0])
    is_test_style = 1 <= style_num <= 10
    style_folder = "test" if is_test_style else "train"
    return xml_path_completion(
        f"scenes/kitchen_styles/{style_folder}/{style_name}.yaml",
        root=robocasa.models.assets_root,
    )


def unpack_layout_ids(layout_ids):
    if layout_ids is None:
        layout_ids = LayoutType.ALL

    if not isinstance(layout_ids, list):
        layout_ids = [layout_ids]

    all_layout_ids = []
    for id in layout_ids:
        if isinstance(id, dict):
            all_layout_ids.append(id)
        else:
            id = int(id)
            if id < 0:
                all_layout_ids += LAYOUT_GROUPS_TO_IDS[id]
            else:
                all_layout_ids.append(id)
    return all_layout_ids


def unpack_style_ids(style_ids):
    if style_ids is None:
        style_ids = StyleType.ALL

    if not isinstance(style_ids, list):
        style_ids = [style_ids]

    all_style_ids = []
    for id in style_ids:
        if isinstance(id, dict):
            all_style_ids.append(id)
        else:
            id = int(id)
            if id < 0:
                all_style_ids += STYLE_GROUPS_TO_IDS[id]
            else:
                all_style_ids.append(id)
    return all_style_ids
