from dataclasses import dataclass

from ..dwell_estimator.neighbors import learn, predict_dwell
from .handover_log import index_confirmed

# 沿用 handover_log 的时钟口径：实际进泊晚于排靠超过 15 分钟才算靠晚。
LATE_MOOR_TOLERANCE = 15

# 复核结论标签。
ESTIMATE_SHORT = "估时偏短"
ESTIMATE_OK = "估时在界"
ESTIMATE_PENDING = "估时责任待定"
MOORING_LATE = "靠晚"
ON_TIME = "准点靠泊"
ATTRIBUTION_PAUSED = "归因暂缓"
SCENE_CHANGE = "现场变更"
SCENE_STABLE = "工况未变"


@dataclass(frozen=True, slots=True)
class ReestimateCase:
    """换工况后重新估计所需的航次画像。"""

    call: str
    line: str
    boxes: int
    reefer: float
    draft: float


def _feature_case(ship):
    return ReestimateCase(
        call=ship.call,
        line=ship.line,
        boxes=ship.boxes,
        reefer=ship.perishable / ship.boxes,
        draft=ship.draft,
    )


def attribute_overruns(bookings, original_highs, receipts, history, cutoff, ships, yard, asof):
    """按原排靠单判定晚离泊原因。

    对账口径：
      * 未签或签报同效冲突的航次暂缓归因；
      * 工况（实靠泊位或岸桥数）未变沿用排靠时的原占泊上界；
      * 工况有变则只用排靠截面 cutoff 之前结案的历史重估上界，
        重估模型训练窗不纳入任何晚于排靠的结案，杜绝未来信息泄漏；
      * 实况超出训练域（近邻距离拒绝）时只登记现场变更，估时责任待定；
      * 实际占泊超过适用上界才记估时偏短，靠晚单独记，二者互不替代。
    """
    notes, conflicts = index_confirmed(receipts, asof)
    conflict_calls = {item["call"] for item in conflicts}
    fleet = {ship.call: _feature_case(ship) for ship in ships}
    planned = {row.call: row for row in bookings if row.berth is not None}

    findings = []
    model = None
    for call in sorted(planned):
        order = planned[call]
        if call in conflict_calls:
            findings.append(_paused(call, order, "签报同效冲突"))
            continue
        note = notes.get(call)
        if note is None:
            findings.append(_paused(call, order, "签报未回执"))
            continue
        if not note.signed:
            findings.append(_paused(call, order, "签报未签"))
            continue

        condition_changed = note.berth != order.berth or note.cranes != order.cranes
        actual_occupy = note.departed - note.moored
        mooring_late = note.moored - order.moor > LATE_MOOR_TOLERANCE
        timing = MOORING_LATE if mooring_late else ON_TIME
        scene = _scene_text(order, note)

        if not condition_changed:
            if call not in original_highs:
                raise ValueError(f"工况未变航次 {call} 缺少排靠时冻结的占泊上界")
            bound = original_highs[call]
            basis = "原排靠上界"
            support = None
            in_domain = True
        else:
            case = fleet.get(call)
            if case is None:
                raise ValueError(f"换工况航次 {call} 缺少报港画像，无法重估上界")
            if model is None:
                # 惰性拟合一次：learn 内部只保留 closed < cutoff 的结案。
                model = learn(history, cutoff)
            estimate = predict_dwell(
                model, case.line, case.boxes, case.reefer, case.draft,
                note.cranes, yard,
            )
            bound = estimate.high
            support = estimate.support
            in_domain = not estimate.manual
            basis = "按实靠工况重估上界"

        if condition_changed and not in_domain:
            findings.append({
                "call": call,
                "switch": SCENE_CHANGE,
                "scene": scene,
                "booked_berth": order.berth,
                "landed_berth": note.berth,
                "booked_cranes": order.cranes,
                "landed_cranes": note.cranes,
                "actual_occupy_minutes": actual_occupy,
                "applicable_high_minutes": round(bound, 2),
                "bound_basis": basis,
                "support": support,
                "estimate_judgment": ESTIMATE_PENDING,
                "mooring_judgment": timing,
                "seal": note.seal,
            })
            continue

        overrun = max(0.0, actual_occupy - bound)
        findings.append({
            "call": call,
            "switch": SCENE_CHANGE if condition_changed else SCENE_STABLE,
            "scene": scene,
            "booked_berth": order.berth,
            "landed_berth": note.berth,
            "booked_cranes": order.cranes,
            "landed_cranes": note.cranes,
            "actual_occupy_minutes": actual_occupy,
            "applicable_high_minutes": round(bound, 2),
            "bound_basis": basis,
            "support": support,
            "over_high_minutes": round(overrun, 2),
            "estimate_judgment": ESTIMATE_SHORT if overrun > 0 else ESTIMATE_OK,
            "mooring_judgment": timing,
            "seal": note.seal,
        })

    for call in sorted(conflict_calls):
        if call in planned:
            continue
        findings.append({"call": call, "switch": ATTRIBUTION_PAUSED, "reason": "签报同效冲突"})
    return findings


def _scene_text(order, note):
    changes = []
    if note.berth != order.berth:
        changes.append(f"换泊 {order.berth}→{note.berth}")
    if note.cranes != order.cranes:
        changes.append(f"岸桥 {order.cranes}→{note.cranes}")
    return "、".join(changes) if changes else "泊位与岸桥均未变"


def _paused(call, order, reason):
    return {
        "call": call,
        "switch": ATTRIBUTION_PAUSED,
        "reason": reason,
        "booked_berth": order.berth,
        "landed_berth": None,
        "booked_cranes": order.cranes,
        "landed_cranes": None,
        "actual_occupy_minutes": None,
        "applicable_high_minutes": None,
        "bound_basis": None,
        "support": None,
        "estimate_judgment": ESTIMATE_PENDING,
        "mooring_judgment": ATTRIBUTION_PAUSED,
        "seal": None,
    }
