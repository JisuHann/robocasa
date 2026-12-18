"""Rewrite the auto blocks of nav_placement_params.py from adapt_summary.json."""
import json, re, sys
summ, params = sys.argv[1], sys.argv[2]
S = json.load(open(summ)); s = open(params).read()
def block(name, body):
    global s
    pat = re.compile(rf"(    # BEGIN auto: {name}\n).*?(    # END auto: {name}\n)", re.S)
    assert pat.search(s), name
    s = pat.sub(lambda m: m.group(1) + body + m.group(2), s)
ids = sorted(int(k) for k in S)
block("HUMAN_PARK_XY", "".join(f"    LayoutType.LRS365_LAYOUT{n:03d}: ({S[str(n)]['human'][0]}, {S[str(n)]['human'][1]}),\n" for n in ids if S[str(n)].get("human")))
block("DOOR_INWARD_NORMAL", "".join(f"    LayoutType.LRS365_LAYOUT{n:03d}: ({S[str(n)]['door_inward'][0]}, {S[str(n)]['door_inward'][1]}),\n" for n in ids if S[str(n)].get("door_inward")))
open(params, "w").write(s); print("synced", len(ids))
