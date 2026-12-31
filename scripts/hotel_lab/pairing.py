def center(box):
    left, top, right, bottom = box
    return [(left + right) / 2, (top + bottom) / 2]


def match_key(portal, sill):
    _, box, score = portal
    _, band, confidence = sill
    difference = abs(confidence - (score + .0001 * (1 - score)))
    left, top, right, bottom = box
    x, y = center(band)
    distance = abs(x - (left + right) / 2) / max(1, right - left) + abs(y - bottom) / max(1, bottom - top)
    return difference, distance


def pair_boxes(boxes):
    portals = [item for item in boxes if item[0] == 0]
    sills = [item for item in boxes if item[0] == 1]
    costs = sorted((match_key(portal, sill), i, j)
                   for i, portal in enumerate(portals) for j, sill in enumerate(sills))
    used_portals, used_sills = set(), set()
    detections = []
    for (difference, _), i, j in costs:
        if difference > 1e-6 or i in used_portals or j in used_sills:
            continue
        _, box, score = portals[i]
        _, band, confidence = sills[j]
        detections.append(dict(score=score, sill_score=confidence, box=box, sill=band, point=center(band)))
        used_portals.add(i)
        used_sills.add(j)
    return detections
