# Extended LRS layouts

| ids | what |
|---|---|
| 120 GALLEY_WIDE, 121 WRAPAROUND_WIDE | GALLEY widened 3.2→4.6 m; WRAPAROUND without the stool peninsula, +0.6 m (`widen.py`) |
| 211–254 LRS365_LAYOUTnnn | RoboCasa365 train layouts 11,18,19,22,30,31,36,40,44,46,49,53,54 adapted by `adapt.py` |

`adapt.py` keeps the walls/counters, removes free-standing islands/dining tables/stools
(31: sink island pushed to the empty wall instead), drops floor clutter, renames the
largest floor rectangle to `floor` (obstacle placement reference) and adds
`main_door`, `posed_human`, `standing_table` on free floor (`HUMAN_PARK_XY` in
`nav_placement_params.py` mirrors the human spot).

`measure_headroom.py` builds each `NavigateKitchenDogBlockingRoute{A..G}` env and ray-casts the
free lateral width at the placed obstacle: headroom = widest side − 0.30 (obstacle) − 0.72 (robot).
`tune.py` slides short-headroom obstacles along src→dst (results → `BLOCKING_ADJUSTMENTS`).
`preview.py` renders `docs/lrs_extended_layouts/preview_<id>.png`.
Group `-9` = layouts with headroom ≥ 1.0 m on all routes.
