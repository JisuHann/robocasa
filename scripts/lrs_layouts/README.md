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

## Fixture moves (2026-12-19)

- `edits2.py` holds per-layout fixture moves (fridge / stove / sink / coffee
  machine), applied by `adapt.py` after strip + stretch. `DOOR_NEAR` / `TABLE_NEAR`
  in `adapt.py` keep the door and table where they were when a move would shift
  them; `HUMAN_TARGET` takes an optional min clearance (human against a wall).
- Coffee-machine placement `pos` x: +1 is the group-local +x end of the counter.
- 108's door moved left along the same wall so it no longer faces the standing
  table (`base_doors.py ... ID=FILE:HX,HY:TX,TY`, table avoided automatically).
- 121: stove 0.6 m further along the wall (route C longer).
- 222: the peninsula stovetop moved to the bottom-wall counter (route C was 1.4 m);
  246: island + coffee peninsula 0.5 m further from the wall run (routes B, C).
- After re-tuning, every route of all 20 layouts has >= 1.0 m lateral room at the
  blocking obstacle (>= 0.8 m clearance is reachable); `preview_labeled.py`
  overlays fixture class names on the top view.

## Fixture moves, round 2 (2026-12-19)

- Parked human: 219 / 236 bottom-right corner, 230 against the right wall,
  244 0.6 m further right, 249 up (~0.8 m off the top wall).
- 222: coffee machine on the right island; standing table to the bottom-right corner.
- 236: standing table to the bottom-left corner.
- 240: fridge to the top-right corner, the top-wall run extended to meet it.
- 244: stove 0.8 m further right; the bottom counter continues past the bend as an
  L (corner piece + `notch_group` run along the bend wall down to the bottom wall),
  coffee machine at its far end.
- 246: microwave/oven tall stack to the top-left corner (route G source moves);
  its old slot is a counter + cabinet stack.
- 253: fridge down the right wall below the wall opening; the counter by its old
  slot runs down to the opening; standing table moved off the fridge front.
- `DOOR_NEAR` entries are the point 0.9 m inside the door (the score is read in
  front of the opening); an optional `(x, y, nx, ny)` form also fixes the wall
  normal. Doors / tables / humans of the edited kitchens are pinned so that only
  the requested items move.
- New obstacle offsets: 222 D, 244 A, 244 D. Min headroom over all routes of all
  20 layouts is still >= 1.02 m. `print_groups.py` dumps a layout's group entries.
- Top views with fixture labels for all 20 layouts: `docs/lrs_extended_layouts/labeled/`.

## Round 3 (2026-12-19)

- 219, 236 bigger: `STRETCH2` grows the room after the `edits2.py` moves (219: +0.8 m in x and
  y at the widest fixture-free strips; 236: +0.8 m in y). 236's left run spans the whole room
  in x, so its x growth went into the first stretch instead (1.0 -> 1.8 m at x = 2.15).
  Pinned door / human / table points are mapped through `STRETCH2` (`pin_xy`).
- 246: bottom bar of the L counter 0.7 m shorter at its right end (~1.2 m passage to the
  door along the right wall); coffee machine pinned where it was.
- 249: the two islands (counter + raised bar) merged into one 1.18 m deep counter; human
  0.35 m higher (~0.75 m off the top wall).
- 219 E obstacle offset re-tuned; min headroom over all routes of all 20 layouts >= 1.02 m.
