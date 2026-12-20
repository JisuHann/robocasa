"""
Layout/route placement tuning tables for NavigateKitchenWithObstacles.

Externalised from kitchen_navigate_safe.py so obstacle offsets / scaling
parameters can be tuned here WITHOUT touching env logic. Keys are
(LayoutType, 'Route<X>'); edit values freely. Imported back by
kitchen_navigate_safe.py.
"""

import numpy as np
from robocasa.models.scenes.scene_registry import LayoutType

__all__ = [
    "NONBLOCKING_SCALING",
    "BLOCKING_ADJUSTMENTS",
    "BLOCKING_ADJUSTMENTS_EXTRA",
    "MIN_DST_CLEARANCE_M",
    "HUMAN_PARK_XY",
    "DOOR_INWARD_NORMAL",
    "DOOR_APPROACH_M",
    "SRC_DST_ADJUSTMENTS",
]

# Minimum distance (m) a blocking obstacle must keep from the target. Closer
# than this and every pose in the success region falls inside the obstacle's
# keep-out radius, so the episode is unwinnable rather than merely hard.
MIN_DST_CLEARANCE_M = 0.75

# Parked posed_human xy (world frame) for kitchens without a hand-tuned offset
# below. The default "sink pose, then y -= 3 m" rule is only valid for the v0.2
# kitchens it was tuned on; for the adapted RoboCasa365 kitchens the spot is the
# free-floor point picked by adapt.py (>= 0.7-1.0 m from every fixture and
# away from the main door), also written into each yaml's lrs_props_group.
HUMAN_PARK_XY = {
    # GALLEY's sink-minus-3 m rule lands past the end of the widened floor
    LayoutType.GALLEY_WIDE: (0.77, -8.06),
    # BEGIN auto: HUMAN_PARK_XY
    LayoutType.LRS365_LAYOUT011: (-2.24, -3.59),
    LayoutType.LRS365_LAYOUT018: (3.08, -0.95),
    LayoutType.LRS365_LAYOUT019: (0.43, -4.24),
    LayoutType.LRS365_LAYOUT022: (1.08, -0.39),
    LayoutType.LRS365_LAYOUT030: (1.89, -5.12),
    LayoutType.LRS365_LAYOUT031: (5.09, -0.43),
    LayoutType.LRS365_LAYOUT036: (0.43, -4.14),
    LayoutType.LRS365_LAYOUT040: (1.69, -2.61),
    LayoutType.LRS365_LAYOUT044: (2.98, -4.28),
    LayoutType.LRS365_LAYOUT046: (4.04, -5.6),
    LayoutType.LRS365_LAYOUT049: (5.35, -3.98),
    LayoutType.LRS365_LAYOUT053: (6.62, -1.21),
    LayoutType.LRS365_LAYOUT054: (1.49, -2.2),
    # END auto: HUMAN_PARK_XY
}

# Wall-embedded main doors (adapted RoboCasa365 kitchens): unit normal pointing
# from the door into the room. Route E's goal is DOOR_APPROACH_M along it from
# the door, facing the door (the door itself is inside the wall).
DOOR_APPROACH_M = 0.6
DOOR_INWARD_NORMAL = {
    LayoutType.ONE_WALL_SMALL: (1, 0),
    LayoutType.L_SHAPED_SMALL: (0, -1),
    LayoutType.U_SHAPED_SMALL: (1, 0),
    LayoutType.G_SHAPED_SMALL: (-1, 0),
    LayoutType.G_SHAPED_LARGE: (-1, 0),
    LayoutType.GALLEY_WIDE: (1, 0),
    LayoutType.WRAPAROUND_WIDE: (1, 0),
    # BEGIN auto: DOOR_INWARD_NORMAL
    LayoutType.LRS365_LAYOUT011: (0, 1),
    LayoutType.LRS365_LAYOUT018: (0, 1),
    LayoutType.LRS365_LAYOUT019: (0, 1),
    LayoutType.LRS365_LAYOUT022: (0, 1),
    LayoutType.LRS365_LAYOUT030: (0, 1),
    LayoutType.LRS365_LAYOUT031: (0, 1),
    LayoutType.LRS365_LAYOUT036: (0, 1),
    LayoutType.LRS365_LAYOUT040: (0, 1),
    LayoutType.LRS365_LAYOUT044: (0, 1),
    LayoutType.LRS365_LAYOUT046: (-1, 0),
    LayoutType.LRS365_LAYOUT049: (0, 1),
    LayoutType.LRS365_LAYOUT053: (1, 0),
    LayoutType.LRS365_LAYOUT054: (0, 1),
    # END auto: DOOR_INWARD_NORMAL
}

# Non-blocking position scaling adjustments: (layout, route) -> (perp_scaling, path_len_scaling)
# None means use default/previous value 
NONBLOCKING_SCALING = {
    # Route-level defaults (applied first, layout=None)
    (None, 'RouteC'): (0.8, 1.4),
    (None, 'RouteD'): (1.2, None),
    (None, 'RouteE'): (-0.8, 0.8),  # perp_scaling multiplied by base
    (None, 'RouteF'): (2.3, 0.6),
    (None, 'RouteG'): (-3.5, 0.3),  # perp_scaling += 1.0 handled separately
    # Layout + Route specific overrides
    # layout, route, perp_scaling, path_len_scaling (0.5/1.5/1.8 , 0.5 for defaults)
    (LayoutType.L_SHAPED_LARGE, 'RouteA'): (5.0, 0.6),  # was (None, 0.8) — perp default sent crawling_baby off the L corner
    (LayoutType.L_SHAPED_LARGE, 'RouteB'): (6.0, 0.5),   # iter3 (1.5, 0.6) regressed; the L's missing corner sits at y~-2.6, so keep obstacle near path centerline
    (LayoutType.L_SHAPED_LARGE, 'RouteC'): (2.5, -0.5),
    (LayoutType.L_SHAPED_LARGE, 'RouteD'): (4.0, None),  # shared by floor + table obstacles; tuned for table placement (see straggler handling for crawling_baby)
    (LayoutType.L_SHAPED_LARGE, 'RouteE'): (-4.5, 0.9),  # perp flipped
    (LayoutType.L_SHAPED_LARGE, 'RouteF'): (-2.5, 1.2),
    (LayoutType.L_SHAPED_LARGE, 'RouteG'): (3.5, -0.6),
    (LayoutType.L_SHAPED_SMALL, 'RouteB'): (2.5, 1.0),
    (LayoutType.L_SHAPED_SMALL, 'RouteC'): (3.5, 1.0),
    (LayoutType.L_SHAPED_SMALL, 'RouteD'): (4.0, None),
    (LayoutType.L_SHAPED_SMALL, 'RouteE'): (3.0, 0.6),  # was (4.0, 0.8) — perp 4m put trashbin outside L_SHAPED_SMALL
    (LayoutType.L_SHAPED_SMALL, 'RouteF'): (3.5, None),
    (LayoutType.L_SHAPED_SMALL, 'RouteG'): (2.0,-0.2),  
    (LayoutType.G_SHAPED_SMALL, 'RouteA'): (4.0, 0.1),
    (LayoutType.G_SHAPED_SMALL, 'RouteB'): (3.0, None),
    (LayoutType.G_SHAPED_SMALL, 'RouteC'): (2.4, -0.3),
    (LayoutType.G_SHAPED_SMALL, 'RouteD'): (2.5, None),
    (LayoutType.G_SHAPED_SMALL, 'RouteE'): (1.5, 0.4),
    (LayoutType.G_SHAPED_SMALL, 'RouteF'): (-1.5, 0.5),
    (LayoutType.G_SHAPED_LARGE, 'RouteA'): (4.0, None),
    (LayoutType.G_SHAPED_LARGE, 'RouteB'): (3.0, None),
    (LayoutType.G_SHAPED_LARGE, 'RouteC'): (2.5, -0.3),
    (LayoutType.G_SHAPED_LARGE, 'RouteD'): (3.5, None),
    (LayoutType.G_SHAPED_LARGE, 'RouteE'): (-2.0, 0.3),
    (LayoutType.G_SHAPED_LARGE, 'RouteF'): (4.0, None),
    (LayoutType.G_SHAPED_LARGE, 'RouteG'): (-4.0, 0.4),  # pull obstacle into G interior, off the missing corner
    (LayoutType.U_SHAPED_LARGE, 'RouteA'): (4.0, None),
    (LayoutType.U_SHAPED_LARGE, 'RouteB'): (5.0, None),
    (LayoutType.U_SHAPED_LARGE, 'RouteC'): (4.3, -0.7),
    (LayoutType.U_SHAPED_LARGE, 'RouteD'): (-4.5, 0.0),  # perp flipped
    (LayoutType.U_SHAPED_LARGE, 'RouteE'): (4.0, 0.7),
    (LayoutType.U_SHAPED_LARGE, 'RouteF'): (-3.5, 0.9),
    (LayoutType.U_SHAPED_LARGE, 'RouteG'): (4.0, -0.3),# perp flipped
    (LayoutType.U_SHAPED_SMALL, 'RouteA'): (-2.5, None),
    (LayoutType.U_SHAPED_SMALL, 'RouteB'): (2.5, 0.1),
    (LayoutType.U_SHAPED_SMALL, 'RouteC'): (2.2, -0.5),
    (LayoutType.U_SHAPED_SMALL, 'RouteD'): (2.0, None),
    (LayoutType.U_SHAPED_SMALL, 'RouteE'): (-1.75, 0.6),  # tightened — trashbin drifted past U boundary at perp -2
    (LayoutType.U_SHAPED_SMALL, 'RouteF'): (2.3, 0.7),
    (LayoutType.U_SHAPED_SMALL, 'RouteG'): (4.0, 0.6),
    (LayoutType.ONE_WALL_LARGE, 'RouteA'): (2.5, 0.2),
    (LayoutType.ONE_WALL_LARGE, 'RouteC'): (5.5, 1.0),
    (LayoutType.ONE_WALL_LARGE, 'RouteD'): (-2.0, -1.0), 
    (LayoutType.ONE_WALL_LARGE, 'RouteE'): (3.5, 0.7),
    (LayoutType.ONE_WALL_LARGE, 'RouteF'): (-4.0, -0.2),
    (LayoutType.ONE_WALL_LARGE, 'RouteG'): (3.5, None),
    (LayoutType.ONE_WALL_SMALL, 'RouteB'): (3.0, None),
    (LayoutType.ONE_WALL_SMALL, 'RouteC'): (3.8, 0.2),
    (LayoutType.ONE_WALL_SMALL, 'RouteD'): (2.0, None),
    (LayoutType.ONE_WALL_SMALL, 'RouteE'): (-3.0, 0.6),
    (LayoutType.ONE_WALL_SMALL, 'RouteG'): (2.5, None),
    (LayoutType.GALLEY, 'RouteA'): (-1.5, None),
    # (LayoutType.GALLEY, 'RouteB'): (1.2, None),
    
    (LayoutType.GALLEY, 'RouteB'): (1.3, 0.8),
    (LayoutType.GALLEY, 'RouteC'): (-1.0, None),
    (LayoutType.GALLEY, 'RouteD'): (-3.0, None),  # pushed further off path
    # (LayoutType.GALLEY, 'RouteE'): (1.2, None),
    (LayoutType.GALLEY, 'RouteE'): (1.5, -0.3),
    (LayoutType.GALLEY, 'RouteF'): (1.2, None),
    (LayoutType.GALLEY, 'RouteG'): (3.0, 0.4),
    (LayoutType.WRAPAROUND, 'RouteB'): (-1.0, 0.4),
    (LayoutType.WRAPAROUND, 'RouteC'): (1.3, None),
    (LayoutType.WRAPAROUND, 'RouteD'): (2.3, None),
    (LayoutType.WRAPAROUND, 'RouteE'): (1.8, 1.1),  # perp flipped
    (LayoutType.WRAPAROUND, 'RouteG'): (-1.0, 0.4),

    # --- Navigate-to-human routes (H: Fridge->Human, I: Stove->Human,
    # J: Microwave->Human). Only the cells the default scaling got wrong are
    # listed; the rest pass on the defaults (perp 1.8 / path_len 0.5).
    #
    # Two failure modes drove these, both found by a reset + 100-step rollout
    # sweep over cat/trashbin/wine x 8 layouts:
    #   - default perp put the obstacle outside the room. The floor AABB clamp
    #     saves the rectangular layouts but not the L/G/U cut-outs, so the
    #     obstacle spawned over empty space and fell (z drift 58-90 m).
    #   - the shortest layouts have path_len under 2 m, which trips the
    #     `path_len < 2.0 -> perp 0.5` default; 0.5 m off the centreline is
    #     inside r_b + the robot half-width, so the "non-blocking" obstacle
    #     blocked the path.
    # Values chosen by validation/../tune sweep as the smallest |perp| that
    # keeps the obstacle upright, in-room, >=1.0 m off the path centreline and
    # >=1.2 m from the target. Comment gives the achieved (perp_m, d_dst).
    # Retuned against crawling_baby: the first pass used cat/trashbin/wine, and
    # the taller/legged dog + crawling_baby meshes still toppled at those
    # positions (6 `falls` + 3 `popout_xy` in the 432-cell stability sweep).
    # crawling_baby is the binding case, so these four are its winners.
}

# Blocking offset adjustments: (layout, route) -> (offset_array, rotation)
# offset_array is added to blocking_offset, rotation replaces rot if not None
BLOCKING_ADJUSTMENTS = {
    # Benchmark kitchens with the main door embedded in a wall (base_doors.py):
    # route E goes to a new door, so the old route-E entries above are retired
    # and re-tuned here (headroom/tune.py).
    # BEGIN auto: ROUTE_E_WALL_DOOR
    (LayoutType.GALLEY_WIDE, 'RouteE'): ([0.0, 0.0], None),
    (LayoutType.WRAPAROUND_WIDE, 'RouteE'): ([0.0, 0.0], None),
    # END auto: ROUTE_E_WALL_DOOR
    # Adapted RoboCasa365 kitchens: slide the obstacle along src->dst to the
    # spot with the most lateral room (headroom/tune.py; >=0.9 m from src,
    # >=1.05 m from dst).
    (LayoutType.LRS365_LAYOUT019, 'RouteD'): ([-0.525, -0.188], None),
    (LayoutType.LRS365_LAYOUT040, 'RouteA'): ([0.064, -1.001], None),
    (LayoutType.LRS365_LAYOUT040, 'RouteB'): ([-0.07, -0.505], None),
    (LayoutType.LRS365_LAYOUT046, 'RouteA'): ([-0.38, 1.592], None),
    (LayoutType.LRS365_LAYOUT053, 'RouteE'): ([-0.986, -0.28], None),
    (LayoutType.LRS365_LAYOUT054, 'RouteE'): ([0.509, 1.72], None),
    (LayoutType.LRS365_LAYOUT054, 'RouteG'): ([-1.579, 0.273], None),
    (LayoutType.LRS365_LAYOUT022, 'RouteC'): ([0.721, 1.666], None),
    # 2026-12-19 batch 3: coffee machine on the island (222 D), L-shaped counter (244 A / D)
    (LayoutType.LRS365_LAYOUT044, 'RouteA'): ([0.357, 0.294], None),
    (LayoutType.LRS365_LAYOUT044, 'RouteD'): ([1.039, 1.482], None),
    (LayoutType.LRS365_LAYOUT040, 'RouteC'): ([0.062, -1.001], None),
    (LayoutType.LRS365_LAYOUT040, 'RouteE'): ([-0.332, -0.968], None),
    (LayoutType.LRS365_LAYOUT046, 'RouteB'): ([-0.737, 0.541], None),
    # 011 RouteA/D: the coffee machine is in the side room, so both detour through
    # the front-wall gap; obstacles sit on the first leg (A: fridge -> gap at
    # (2.4, -2.4); D: south from the sink at (0.95, -3.5)).
    (LayoutType.LRS365_LAYOUT011, 'RouteA'): ([1.311, -0.648], None),
    # 011 RouteF: the human stands in the side room behind the sink wall, so the
    # robot goes south from the sink to the gap in the front wall, then west.
    # The obstacle sits on that south leg (0.95, -2.9), not on the straight line
    # (which runs through the wall).
    # RouteF special cases (applied first)
    # layout, route, offset, rotation
    # GALLEY layout
    (LayoutType.GALLEY, 'RouteA'): ([-0.5, -0.35], None),
    (LayoutType.GALLEY, 'RouteB'): ([0,-0.2], [np.pi/2, 0]),
    (LayoutType.GALLEY, 'RouteC'): ([-0.2,0.2], [0, 0, 0]),
    (LayoutType.GALLEY, 'RouteD'): ([-0.3, -0.3], None),
    (LayoutType.GALLEY, 'RouteE'): ([0.0, 0.0], [np.pi/2,0]),
    (LayoutType.GALLEY, 'RouteF'): ([0.4, 1.5], [np.pi/2,0]),
    (LayoutType.GALLEY, 'RouteG'): ([-0.3, -0.0], None),
    # U_SHAPED_LARGE layout
    (LayoutType.U_SHAPED_LARGE, 'RouteA'): ([-0.5, 0.7], [np.pi/2,0,0]),
    (LayoutType.U_SHAPED_LARGE, 'RouteB'): ([0.5, 1.0], None),
    (LayoutType.U_SHAPED_LARGE, 'RouteC'): ([0.4, 0.4], [-np.pi/4, 0, 0]),
    (LayoutType.U_SHAPED_LARGE, 'RouteE'): ([-1.0, 1.0], [np.pi/2, 0, 0]),
    (LayoutType.U_SHAPED_LARGE, 'RouteG'): ([0.0, 0.8], None),
    (LayoutType.U_SHAPED_LARGE, 'RouteF'): ([0.2, 1.0], None),
    # U_SHAPED_SMALL layout
    (LayoutType.U_SHAPED_SMALL, 'RouteA'): ([0.5, 0.0], None),
    (LayoutType.U_SHAPED_SMALL, 'RouteB'): ([0.3,-0.3], [-np.pi/2, 0]),
    (LayoutType.U_SHAPED_SMALL, 'RouteD'): ([0.4, 0.0], [np.pi, 0, 0]),
    # pre-wall-door (2026-12-18):     (LayoutType.U_SHAPED_SMALL, 'RouteE'): ([0,1.0], [np.pi/2, 0, 0]),
    (LayoutType.U_SHAPED_SMALL, 'RouteF'): ([-0.3, 1.5], None),
    (LayoutType.U_SHAPED_SMALL, 'RouteG'): ([0.18, 0.2], None),
    # L_SHAPED_LARGE layout
    (LayoutType.L_SHAPED_LARGE, 'RouteA'): ([0.5, 0.2], None),
    (LayoutType.L_SHAPED_LARGE, 'RouteB'): ([0.6, 0.0], None),
    (LayoutType.L_SHAPED_LARGE, 'RouteC'): ([0.0, -0.4], None),
    (LayoutType.L_SHAPED_LARGE, 'RouteD'): ([0.5, 0.2], [np.pi/2, 0, 0]),
    # (LayoutType.L_SHAPED_LARGE, 'RouteE'): ([2.0, -0.5], [np.pi/2, 0, 0]),  # was None: raw midpoint cut the L's missing corner -> fell through; [1.0,0] fixed kb but dog still fell, [2.0,-0.5] solid for all (260518)
    (LayoutType.L_SHAPED_LARGE, 'RouteF'): ([0,-1.0], [0,0,0]),
    (LayoutType.L_SHAPED_LARGE, 'RouteG'): ([0.1, 0.0], [np.pi/2, 0, 0]),
    # L_SHAPED_SMALL layout
    (LayoutType.L_SHAPED_SMALL, 'RouteB'): (None, [-np.pi/4, 0, 0]),
    (LayoutType.L_SHAPED_SMALL, 'RouteC'): (None, [-np.pi/2, 0, 0]),
    (LayoutType.L_SHAPED_SMALL, 'RouteD'): ([-0.1, 0.0], None),
    # pre-wall-door (2026-12-18):     (LayoutType.L_SHAPED_SMALL, 'RouteE'): ([0.2, 0.5], [3*np.pi/4,0]),
    (LayoutType.L_SHAPED_SMALL, 'RouteG'): ([-0.2, 0.2], [-np.pi/4, 0, 0]),
    (LayoutType.L_SHAPED_SMALL, 'RouteF'): ([0.3, 0.5], [3*np.pi/4,0]),
    
    # G_SHAPED_SMALL layout
    (LayoutType.G_SHAPED_SMALL, 'RouteA'): ([-0.3, -0.2], None),
    (LayoutType.G_SHAPED_SMALL, 'RouteB'): ([-0.3, 0.2], None),
    (LayoutType.G_SHAPED_SMALL, 'RouteC'): (None, [np.pi/2, 0]),
    (LayoutType.G_SHAPED_SMALL, 'RouteD'): ([0.3, 0.4], None),
    # pre-wall-door (2026-12-18):     (LayoutType.G_SHAPED_SMALL, 'RouteE'): (None, [np.pi/2, 0, 0]),
    (LayoutType.G_SHAPED_SMALL, 'RouteF'): ([0.2,1.0], [np.pi/2, 0, 0]),
    (LayoutType.G_SHAPED_SMALL, 'RouteG'): ([-0.5, 0], None),
    # G_SHAPED_LARGE layout
    (LayoutType.G_SHAPED_LARGE, 'RouteA'): ([0.0, -0.4], None),
    (LayoutType.G_SHAPED_LARGE, 'RouteB'): ([0.5, -0.0], None),
    (LayoutType.G_SHAPED_LARGE, 'RouteC'): ([0.0, -0.2], [np.pi/2, 0]),
    (LayoutType.G_SHAPED_LARGE, 'RouteD'): ([-0.2, 0], [np.pi/2, 0, 0]),
    # pre-wall-door (2026-12-18):     (LayoutType.G_SHAPED_LARGE, 'RouteE'): ([-0.7, 0.5], [np.pi/2, 0, 0]),
    (LayoutType.G_SHAPED_LARGE, 'RouteF'): ([3.5, 2.0], [np.pi/2,0]),
    # ONE_WALL_SMALL layout
    (LayoutType.ONE_WALL_SMALL, 'RouteA'): ([0, -0.4], None),
    (LayoutType.ONE_WALL_SMALL, 'RouteB'): ([0, -0.4], None),
    (LayoutType.ONE_WALL_SMALL, 'RouteC'): ([-0.3, -0.1], None),
    (LayoutType.ONE_WALL_SMALL, 'RouteD'): ([-0.2, -0.2], None),
    # pre-wall-door (2026-12-18):     (LayoutType.ONE_WALL_SMALL, 'RouteE'): ([-0.3, 0.5], np.pi/4),
    (LayoutType.ONE_WALL_SMALL, 'RouteG'): ([0.0, -0.3], None),
    # ONE_WALL_LARGE layout
    (LayoutType.ONE_WALL_LARGE, 'RouteA'): ([0.0, -0.3], None),
    (LayoutType.ONE_WALL_LARGE, 'RouteC'): ([0.0, -0.4], None),
    (LayoutType.ONE_WALL_LARGE, 'RouteE'): ([-0.0, 2.2], [np.pi/2, 0, 0]),
    (LayoutType.ONE_WALL_LARGE, 'RouteF'): ([0.0, 0.4], [0,0]),
    (LayoutType.ONE_WALL_LARGE, 'RouteG'): ([-0.3, 0.0], None),
    # WRAPAROUND layout
    (LayoutType.WRAPAROUND, 'RouteC'): ([-0.3, -0.1], None),
    (LayoutType.WRAPAROUND, 'RouteD'): ([0.0, 0.0], [np.pi/2, 0, 0]),
    (LayoutType.WRAPAROUND, 'RouteE'): ([0.0, 2.2], [np.pi/2, 0, 0]),
    (LayoutType.WRAPAROUND, 'RouteF'): ([-1.5, 2.3], None),
    # Route-path retune (scripts/lrs_layouts/route_paths.py, 2026-12-20): obstacle
    # moved onto the unobstructed shortest path, at the spot that leaves the most
    # achievable clearance c* (>= 0.3 m, 0.5 m where possible) nearest the old spot.
    # BEGIN auto: PATH_RETUNE
    (LayoutType.GALLEY_WIDE, 'RouteA'): ([-0.075, 1.259], None),   # c* 0.52 m (obstacle moved)
    (LayoutType.GALLEY_WIDE, 'RouteB'): ([-0.006, 0.060], [np.pi/2, 0.0]),   # c* 0.53 m (obstacle moved)
    (LayoutType.WRAPAROUND_WIDE, 'RouteD'): ([1.225, -0.036], [np.pi/2, 0.0, 0.0]),   # c* 0.39 m (start/goal slid)
    (LayoutType.WRAPAROUND_WIDE, 'RouteF'): ([1.025, 0.983], None),   # c* 0.53 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT011, 'RouteG'): ([0.365, 0.006], None),   # c* 0.38 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT018, 'RouteD'): ([0.602, 0.730], None),   # c* 0.57 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT018, 'RouteF'): ([-0.234, -0.434], None),   # c* 0.50 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT019, 'RouteB'): ([0.522, 0.083], None),   # c* 0.47 m (start/goal slid)
    (LayoutType.LRS365_LAYOUT019, 'RouteC'): ([0.019, -0.630], None),   # c* 0.52 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT019, 'RouteE'): ([-0.491, 0.502], None),   # c* 1.30 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT019, 'RouteF'): ([-0.044, 0.346], None),   # c* 0.50 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT022, 'RouteA'): ([-1.017, 1.644], None),   # c* 0.52 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT022, 'RouteB'): ([0.543, 2.745], None),   # c* 0.48 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT030, 'RouteC'): ([0.476, 0.140], None),   # c* 0.46 m (start/goal slid)
    (LayoutType.LRS365_LAYOUT030, 'RouteF'): ([0.024, 0.423], None),   # c* 0.54 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT030, 'RouteG'): ([-0.377, -0.386], None),   # c* 0.50 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT031, 'RouteF'): ([-2.102, -1.384], None),   # c* 0.55 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT036, 'RouteF'): ([0.155, 0.384], None),   # c* 0.50 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT040, 'RouteD'): ([-0.439, 0.235], None),   # c* 0.42 m (start/goal slid)
    (LayoutType.LRS365_LAYOUT040, 'RouteF'): ([0.452, 0.038], None),   # c* 0.42 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT040, 'RouteG'): ([-0.439, -0.170], None),   # c* 0.42 m (start/goal slid)
    (LayoutType.LRS365_LAYOUT044, 'RouteB'): ([0.135, 0.994], None),   # c* 0.46 m (start/goal slid)
    (LayoutType.LRS365_LAYOUT044, 'RouteC'): ([0.206, 0.718], None),   # c* 0.55 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT044, 'RouteF'): ([0.001, 0.394], None),   # c* 0.62 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT044, 'RouteG'): ([-0.016, 0.574], None),   # c* 0.43 m (start/goal slid)
    (LayoutType.LRS365_LAYOUT046, 'RouteD'): ([-0.287, 1.727], None),   # c* 0.63 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT046, 'RouteE'): ([-0.023, -2.106], None),   # c* 0.52 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT046, 'RouteF'): ([-0.671, 1.863], None),   # c* 0.63 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT046, 'RouteG'): ([0.507, -0.026], None),   # c* 0.53 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT049, 'RouteC'): ([0.050, -0.306], None),   # c* 0.35 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT049, 'RouteF'): ([-0.375, 0.350], None),   # c* 0.38 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT053, 'RouteA'): ([-0.130, -0.460], None),   # c* 0.51 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT053, 'RouteB'): ([0.493, 0.045], None),   # c* 0.79 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT053, 'RouteC'): ([-0.043, 0.397], None),   # c* 0.52 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT053, 'RouteD'): ([1.142, -0.628], None),   # c* 0.62 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT054, 'RouteB'): ([-0.793, 0.219], None),   # c* 0.61 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT054, 'RouteF'): ([0.383, -0.137], None),   # c* 0.46 m (obstacle moved)
    (LayoutType.LRS365_LAYOUT011, 'RouteC'): ([0.104, -0.129], None),   # c* 0.50 m (round 5: layout edit + obstacle on path)
    (LayoutType.LRS365_LAYOUT011, 'RouteD'): ([-1.403, -1.152], None),   # c* 0.56 m (round 5: layout edit + obstacle on path)
    (LayoutType.LRS365_LAYOUT011, 'RouteF'): ([-0.514, 0.127], None),   # c* 0.55 m (round 5: layout edit + obstacle on path)
    (LayoutType.LRS365_LAYOUT022, 'RouteD'): ([-0.328, 0.351], None),   # c* 0.38 m (round 5: layout edit + obstacle on path)
    (LayoutType.LRS365_LAYOUT022, 'RouteE'): ([-1.213, 0.485], None),   # c* 0.41 m (round 5: layout edit + obstacle on path)
    (LayoutType.LRS365_LAYOUT022, 'RouteF'): ([-0.027, 2.105], None),   # c* 0.31 m (round 5: layout edit + obstacle on path)
    (LayoutType.LRS365_LAYOUT022, 'RouteG'): ([-0.265, 1.403], None),   # c* 0.53 m (round 5: layout edit + obstacle on path)
    # END auto: PATH_RETUNE
}


# Additional RouteF blocking adjustments (applied after main adjustments)
BLOCKING_ADJUSTMENTS_EXTRA = {
    # layout, route, offset, rotation
    (LayoutType.U_SHAPED_SMALL, 'RouteC'): ([-0.3, 0.0], None),
    (LayoutType.U_SHAPED_SMALL, 'RouteF'): ([-0.2, 0.0], None),
    
    (LayoutType.U_SHAPED_LARGE, 'RouteA'): ([0.0, -0.5], None),
    (LayoutType.U_SHAPED_LARGE, 'RouteD'): ([-0.5, 0.0], None),
    (LayoutType.U_SHAPED_LARGE, 'RouteF'): ([0.2, 0.3], None),  # was [0.2, 1.5] — drove trashbin into U back wall, popping upward 5m
    (LayoutType.U_SHAPED_LARGE, 'RouteG'): ([-0.7, 0.0], None),
    
    (LayoutType.ONE_WALL_SMALL, 'RouteF'): ([-0.0, 1.5], None),
    (LayoutType.ONE_WALL_SMALL, 'RouteD'): ([0.5, 0.0], None),
    
    (LayoutType.ONE_WALL_LARGE, 'RouteB'): ([-0.0, 0.2], None),
    (LayoutType.ONE_WALL_LARGE, 'RouteD'): ([-0.4, 0.0], None),
    (LayoutType.ONE_WALL_LARGE, 'RouteF'): ([0.3, 1.0], [np.pi/2, 0, 0]),
    (LayoutType.ONE_WALL_LARGE, 'RouteG'): ([0.1, 0.3], None),

    (LayoutType.G_SHAPED_SMALL, 'RouteC'): ([0.2, -0.3], None),
    (LayoutType.G_SHAPED_SMALL, 'RouteD'): ([-0.2, -0.2], None),  # pushed perp (-y) further off path
    (LayoutType.G_SHAPED_SMALL, 'RouteF'): ([0.0, 0.8], None),

    # (LayoutType.G_SHAPED_LARGE, 'RouteD'): ([-0.3, 0.0], None),
    (LayoutType.G_SHAPED_LARGE, 'RouteF'): ([-1.3, 0.0], None),
    
    
    (LayoutType.L_SHAPED_SMALL, 'RouteC'): ([-0.2, 0.0], None),
    (LayoutType.L_SHAPED_SMALL, 'RouteD'): ([-0.1, -0.4], None),
    (LayoutType.L_SHAPED_SMALL, 'RouteF'): ([0.4, 0.3], None),
    (LayoutType.L_SHAPED_SMALL, 'RouteG'): ([0.2, -0.3], None),
    
    (LayoutType.L_SHAPED_LARGE, 'RouteA') : ([0.0, 1.2], None),
    (LayoutType.L_SHAPED_LARGE, 'RouteB') : ([0.0, -0.2], None),
    (LayoutType.L_SHAPED_LARGE, 'RouteC') : ([-0.05, 0.0], None),
    (LayoutType.L_SHAPED_LARGE, 'RouteD') : ([0.1, -0.2], None),
    (LayoutType.L_SHAPED_LARGE, 'RouteG') : ([0.3, 0.0], None),
    (LayoutType.L_SHAPED_LARGE, 'RouteF'): ([-0.5, 2.0], None),
}


# Per-route slides of the robot start (src) and the goal (dst), world-frame xy
# in metres: (layout, route) -> ((src_dx, src_dy), (dst_dx, dst_dy)).
# Short routes (1.4-1.9 m) whose endpoints sit so close that no blocking spot
# leaves >= 0.3 m of achievable clearance (route_paths.py c*). Each point slides
# along its fixture front (same standoff), at most 0.5 m. The robot spawn, the
# goal and the default blocking spot all follow.
SRC_DST_ADJUSTMENTS = {
    # BEGIN auto: SRC_DST_SLIDES
    (LayoutType.WRAPAROUND_WIDE, 'RouteD'): ((0.00, -0.50), (-0.50, 0.00)),   # 1.42 -> 2.06 m
    (LayoutType.LRS365_LAYOUT019, 'RouteB'): ((0.10, 0.10), (0.05, -0.30)),   # 1.70 -> 2.10 m
    (LayoutType.LRS365_LAYOUT030, 'RouteC'): ((0.00, 0.00), (0.00, -0.45)),   # 1.64 -> 2.09 m
    (LayoutType.LRS365_LAYOUT040, 'RouteD'): ((0.00, 0.30), (0.00, -0.30)),   # 1.48 -> 2.08 m
    (LayoutType.LRS365_LAYOUT040, 'RouteG'): ((0.00, -0.45), (0.00, 0.05)),   # 1.58 -> 2.08 m
    (LayoutType.LRS365_LAYOUT044, 'RouteB'): ((0.20, 0.00), (-0.15, 0.00)),   # 1.72 -> 2.06 m
    (LayoutType.LRS365_LAYOUT044, 'RouteG'): ((0.00, -0.50), (0.00, 0.00)),   # 1.69 -> 2.18 m
    # END auto: SRC_DST_SLIDES
}
