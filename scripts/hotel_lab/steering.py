from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class Step:
    action: str
    offset: int = 0


@dataclass(frozen=True)
class Route:
    started_ms: int
    stalls: int = 0
    searches: int = 0
    escapes: int = 0
    needs_sidestep: bool = False


def same_scene(before, after):
    keys = ("wing", "segment", "room", "objective")
    return all(before[key] == after[key] for key in keys)


def assess_advance(before, after):
    if not same_scene(before, after) or not 0 < after["time_ms"] - before["time_ms"] <= 750:
        return "unknown"
    first, last = before["target"], after["target"]
    if not first or not last or first["identity"] != last["identity"]:
        return "unknown"
    if not first["sill"] or not last["sill"] or after["pan"] != 0:
        return "unknown"
    change = after["background_change"]
    if change is None:
        return "unknown"
    growth = last["height"] - first["height"]
    descent = last["sill"][1] - first["sill"][1]
    tolerance = max(8, first["height"] * .1)
    if change >= .25 and growth > tolerance and descent >= -8:
        return "approaching"
    stable = abs(growth) <= tolerance and abs(descent) <= 8 and abs(last["x"] - first["x"]) <= 16
    return "stationary" if stable and change <= .1 else "unknown"


def record_step(route, before, issued, after):
    if not same_scene(before, after):
        return Route(after["time_ms"])
    elapsed = after["time_ms"] - before["time_ms"]
    if elapsed <= 0:
        raise ValueError("动作反馈需要更新的画面。")
    if not issued or elapsed > 1500 or after["interaction"]:
        return Route(route.started_ms)
    if issued.action == "back":
        return replace(route, needs_sidestep=True, stalls=0)
    if issued.action == "sidestep":
        return Route(route.started_ms, escapes=route.escapes + 1)
    if issued.action in ("scan", "turn", "hold"):
        return replace(route, searches=route.searches + 1, stalls=0)
    evidence = assess_advance(before, after) if issued.action == "advance" else "unknown"
    if evidence == "approaching":
        return Route(route.started_ms)
    stalls = route.stalls + 1 if evidence == "stationary" else 0
    return replace(route, stalls=stalls, searches=0)


def aim_at_sill(target):
    x, y = target["sill"]
    left, _, right, _ = target["span"]
    depth = max(0., min(1., (y - 340) / 350))
    forward = 640 - 220 * depth
    tolerance = max(60 * (1 - depth), (right - left) * .4, 100 * depth)
    offset = round(x - forward)
    if abs(offset) > tolerance:
        return Step("turn", offset)
    if right - left < .25 * target["height"]:
        return Step("back")
    return Step("advance")


def orient_to_entrance(row):
    target = row["target"]
    if target and target["sill"]:
        return aim_at_sill(target)
    if target or row["bearing"]:
        x = target["x"] if target else row["bearing"]["point"][0]
        return Step("turn", round(x - 640)) if abs(x - 640) > 60 else Step("hold")
    return Step("hold") if row["waiting"] else Step("scan")


def plan_step(route, row):
    if row["checkout"]:
        return Step("checkout")
    if row["interaction"]:
        return Step("handoff")
    if row["time_ms"] - route.started_ms >= 60000 or route.escapes >= 3:
        return Step("stop")
    if route.stalls >= 2:
        return Step("back")
    step = orient_to_entrance(row)
    if route.needs_sidestep or (route.searches >= 5 and step.action in ("turn", "hold", "scan")):
        return Step("sidestep", 1 if route.escapes % 2 == 0 else -1)
    return step


def preview_steps(rows):
    previous = None
    for row in rows:
        if previous is None or not same_scene(previous, row):
            route = Route(row["time_ms"])
        evidence = assess_advance(previous, row) if previous else "unknown"
        yield dict(row, proposal=asdict(plan_step(route, row)), evidence=evidence)
        previous = row
