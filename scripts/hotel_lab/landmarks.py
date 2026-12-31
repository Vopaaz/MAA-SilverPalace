def filter_signs(context, objective):
    if context["interaction"]:
        return []
    return [sign for sign in context["signs"] if (sign["label"] == "退房离店") == (objective == "checkout")]


def belongs_to_hud(detection):
    x, y = detection["point"]
    return x < 270 and y <= 218 or x < 232 and y >= 510 or 514 <= x <= 766 and y >= 660


def sign_distance(detection, sign):
    left, top, right, bottom = detection["box"]
    x, y = sign["point"]
    height = bottom - top
    distance = abs(x - (left + right) / 2)
    if not top - max(60, height * .6) <= y < top + height * .4:
        return float("inf")
    if distance > max(25, (right - left) * .65):
        return float("inf")
    return distance + abs(y - top) * .25


def match_signs(detections, signs):
    candidates = sorted((sign_distance(d, sign), i, j) for i, d in enumerate(detections)
                        for j, sign in enumerate(signs))
    labels = {}
    used = set()
    for distance, i, j in candidates:
        if distance < float("inf") and i not in labels and j not in used:
            labels[i] = signs[j]["label"]
            used.add(j)
    return [dict(item, label=labels.get(index)) for index, item in enumerate(detections)]


def observe_context(row, context):
    signs = filter_signs(context, row["objective"])
    checkout = (row["objective"] == "checkout" and context["interaction"] == "退房离店"
                and "结算本局" in context["goal"])
    detections = [] if context["interaction"] else [d for d in row["detections"] if not belongs_to_hud(d)]
    return dict(row, detections=match_signs(detections, signs), signs=signs,
                checkout=checkout, interaction=context["interaction"])


def find_bearing(row, locked_label):
    signs = row.get("signs", ())
    if locked_label:
        signs = [sign for sign in signs if sign["label"] == locked_label]
    if len(signs) == 1:
        return signs[0]
    return None
