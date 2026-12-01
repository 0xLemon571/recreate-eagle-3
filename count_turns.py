import json, collections, sys

def load(path):
    if ".jsonl" in path:
        out = []
        for line in open(path):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # partially written line from a running job
        return out
    data = json.load(open(path))
    return data if isinstance(data, list) else data.get("data", [])

def n_user_turns(c):
    msgs = c.get("conversations") or c.get("messages") or []
    return sum(m.get("from") == "human" or m.get("role") == "user" for m in msgs)

convs = [c for p in sys.argv[1:] for c in load(p)]
if not convs:
    sys.exit("No conversations loaded; check the path.")
print("top-level keys of first record:", list(convs[0].keys()))
turns = [n_user_turns(c) for c in convs]
print("n convs:", len(turns))
print("mean turns:", round(sum(turns) / len(turns), 2))
print("distribution:", sorted(collections.Counter(turns).items())[:15])
