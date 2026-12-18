# Extended LRS layouts

| ids | what |
|---|---|
| 120 GALLEY_WIDE, 121 WRAPAROUND_WIDE | GALLEY widened 3.2→4.6 m; WRAPAROUND without the stool peninsula, +0.6 m (`widen.py`) |
| 211–254 LRS365_LAYOUTnnn | RoboCasa365 train layouts 11,18,19,22,30,31,36,40,44,46,49,53,54 adapted by `adapt.py` |

`adapt.py` keeps the walls/counters, removes free-standing islands/dining tables/stools
(31: sink island pushed to the empty wall instead), drops floor clutter, renames the
largest floor rectangle to `floor` (obstacle placement reference) and adds
`posed_human` and `standing_table` on free floor and `main_door` embedded in a free
wall slot (1.3 m clear floor in front, relaxed to 1.0/0.8 m; if every slot is blocked
the door replaces a window, as in 036). The wall and its backing are cut into two
side pieces and a lintel so no wall geometry overlaps the door
(`verify_doors.py` checks this on the built MuJoCo geoms), and a 1.6 m x 1 m
`floor_door` strip is laid behind the opening. `sync_params.py` writes the
human spot (`HUMAN_PARK_XY`) and the door's inward normal (`DOOR_INWARD_NORMAL`;
route E's goal is `DOOR_APPROACH_M` = 0.6 m in front of the door) into
`nav_placement_params.py`. 011: the human stands in the side room behind the sink
wall (route F detours through the front-wall gap; its obstacle is on the south leg).

`measure_headroom.py` builds each `NavigateKitchenDogBlockingRoute{A..G}` env and ray-casts the
free lateral width at the placed obstacle: headroom = widest side − 0.30 (obstacle) − 0.72 (robot).
`tune.py` slides short-headroom obstacles along src→dst (results → `BLOCKING_ADJUSTMENTS`).
`preview.py` renders `docs/lrs_extended_layouts/preview_<id>.png`.
Group `-9` = layouts with headroom ≥ 1.0 m on all routes.

## Per-layout edits and benchmark doors (2026-12-18)

- `adapt.py` tables `COFFEE_TO`, `STRETCH`, `HUMAN_TARGET`, `TABLE_UP`, `TABLE_WINDOW` hold
  the per-layout requests. `stretch()` lengthens a room along x or y at a split line:
  walls/floors spanning it get longer, groups beyond it move, and cabinet runs crossing it
  are lengthened at the fixtures under the line; a rebuild checks that nothing before the
  line moved and everything after it moved by exactly d.
- `base_doors.py` puts the main door of the benchmark kitchens (100, 102, 105, 107, 108)
  and the widened 120/121 into a wall, editing the yaml as text (comments kept) and
  asserting the patched file parses to the expected config. Route E's old tuning for
  these kitchens is retired (`pre-wall-door` comments in `nav_placement_params.py`).
- Placement tables (`BLOCKING_ADJUSTMENTS`, `NONBLOCKING_SCALING`, `DOOR_INWARD_NORMAL`,
  `HUMAN_PARK_XY`): an entry for the exact layout id wins over the base kitchen's.
