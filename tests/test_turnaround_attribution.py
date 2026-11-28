from types import SimpleNamespace

import pytest

from berthwise.berth_assignment.contracts import Booking
from berthwise.dwell_estimator.neighbors import learn, predict_dwell
from berthwise.turnaround_review.attribution import (
    LATE_MOOR_TOLERANCE,
    ATTRIBUTION_PAUSED,
    ESTIMATE_OK,
    ESTIMATE_PENDING,
    ESTIMATE_SHORT,
    MOORING_LATE,
    ON_TIME,
    SCENE_CHANGE,
    SCENE_STABLE,
    attribute_overruns,
)

CUTOFF = 90
YARD = 0.5


def completion(k, **updates):
    raw = dict(call=f"K{k}", line="T", arrived=k * 10, closed=k * 10 + 12,
               boxes=200 + k * 5, reefer=.1, draft=8. + k * .3, cranes=3,
               yard=.5, duration=58 + 5 * k, late=bool(k % 2))
    raw.update(updates)
    return raw


def history(*keys):
    return [completion(k) for k in keys]


def ship(call="J9", line="T", boxes=210, perishable=21, draft=8.6):
    return SimpleNamespace(call=call, line=line, boxes=boxes,
                           perishable=perishable, draft=draft)


def booking(call="J9", berth="K1", cranes=3, moor=100, sail=160):
    return Booking(call=call, berth=berth, moor=moor, sail=sail, wait=10,
                   state="安排靠泊", reason="", cranes=cranes, margin=.6)


def receipt(call="J9", berth="K1", cranes=3, moored=100, started=105,
            ended=150, departed=158, signed=True, sequence=1, lifted=80):
    return dict(call=call, berth=berth, sequence=sequence, moored=moored,
                started=started, ended=ended, departed=departed, cranes=cranes,
                signed=signed, lifted=lifted, seal=f"桩簿-{call}")


def find(rows, call):
    return next(row for row in rows if row["call"] == call)


def test_unchanged_condition_keeps_original_bound_without_touching_history():
    # 工况未变沿用原上界：即使历史为空也不触发重估。
    rows = attribute_overruns(
        [booking()], {"J9": 70.0}, [receipt(departed=180, moored=100)],
        [], CUTOFF, [ship()], YARD, 200,
    )
    row = find(rows, "J9")
    assert row["switch"] == SCENE_STABLE and row["bound_basis"] == "原排靠上界"
    assert row["actual_occupy_minutes"] == 80 and row["applicable_high_minutes"] == 70
    assert row["over_high_minutes"] == 10 and row["estimate_judgment"] == ESTIMATE_SHORT
    assert row["mooring_judgment"] == ON_TIME and row["support"] is None

    rows = attribute_overruns(
        [booking()], {"J9": 80.0}, [receipt(departed=180)],
        [], CUTOFF, [ship()], YARD, 200,
    )
    assert find(rows, "J9")["estimate_judgment"] == ESTIMATE_OK


def test_changed_berth_reestimates_with_only_pre_plan_closures():
    past = history(*range(7))
    # 特征与目标相近但时长翻倍的未来结案：一旦泄漏会明显抬高上界。
    future = completion(8, closed=95, boxes=210, draft=8.6, duration=300, late=True)
    receipts = [receipt(berth="K2", cranes=3)]
    rows_with = attribute_overruns(
        [booking()], {"J9": 200.0}, receipts, past + [future], CUTOFF,
        [ship()], YARD, 200,
    )
    rows_without = attribute_overruns(
        [booking()], {"J9": 200.0}, receipts, past, CUTOFF,
        [ship()], YARD, 200,
    )
    leaked = rows_with[0]
    assert leaked == rows_without[0]
    assert leaked["switch"] == SCENE_CHANGE and leaked["bound_basis"] == "按实靠工况重估上界"
    strict_model = learn(past, CUTOFF)
    expected = predict_dwell(strict_model, "T", 210, .1, 8.6, 3, YARD)
    assert leaked["applicable_high_minutes"] == round(expected.high, 2)
    assert leaked["support"] == expected.support
    # 反证：未来结案若被误纳入，上界会不同，说明本断言确实有约束力。
    contaminated = predict_dwell(learn(past + [future], 96), "T", 210, .1, 8.6, 3, YARD)
    assert contaminated.high != expected.high


def test_crane_count_change_alone_triggers_reestimate():
    past = history(*range(7))
    rows = attribute_overruns(
        [booking(cranes=3)], {"J9": 200.0}, [receipt(berth="K1", cranes=2)],
        past, CUTOFF, [ship()], YARD, 200,
    )
    row = find(rows, "J9")
    assert row["switch"] == SCENE_CHANGE and row["scene"] == "岸桥 3→2"
    strict = predict_dwell(learn(past, CUTOFF), "T", 210, .1, 8.6, 2, YARD)
    assert row["applicable_high_minutes"] == round(strict.high, 2)


def test_out_of_domain_change_only_records_scene_and_holds_estimate_accountable():
    # 训练窗只有 2 条结案，近邻支持不足必落入人工域（manual）。
    rows = attribute_overruns(
        [booking(cranes=3)], {"J9": 200.0}, [receipt(cranes=2, departed=300)],
        history(0, 1), CUTOFF, [ship()], YARD, 320,
    )
    row = find(rows, "J9")
    assert row["switch"] == SCENE_CHANGE
    assert row["estimate_judgment"] == ESTIMATE_PENDING
    assert "over_high_minutes" not in row
    # 靠晚仍独立记录，不被待定吞掉。
    assert row["mooring_judgment"] == ON_TIME


def test_unsigned_and_conflicting_receipts_pause_attribution():
    unsigned = attribute_overruns(
        [booking("J9")], {"J9": 50.0}, [receipt(signed=False, berth="K2")],
        history(*range(7)), CUTOFF, [ship()], YARD, 200,
    )
    row = find(unsigned, "J9")
    assert row["switch"] == ATTRIBUTION_PAUSED and row["reason"] == "签报未签"
    assert row["estimate_judgment"] == ESTIMATE_PENDING
    assert row["actual_occupy_minutes"] is None and row["applicable_high_minutes"] is None

    conflicting = [receipt(sequence=2, lifted=90), receipt(sequence=2, lifted=91)]
    rows = attribute_overruns(
        [booking("J9")], {"J9": 50.0}, conflicting,
        history(*range(7)), CUTOFF, [ship()], YARD, 200,
    )
    row = find(rows, "J9")
    assert row["switch"] == ATTRIBUTION_PAUSED and row["reason"] == "签报同效冲突"


def test_late_mooring_is_recorded_independently_from_short_estimate():
    # 实占未超上界但进泊晚于排靠超过 15 分钟：只记靠晚。
    late = attribute_overruns(
        [booking(moor=100)], {"J9": 84.0},
        [receipt(moored=120, departed=200, started=125, ended=195)],
        [], CUTOFF, [ship()], YARD, 220,
    )[0]
    assert late["estimate_judgment"] == ESTIMATE_OK
    assert late["mooring_judgment"] == MOORING_LATE
    assert late["actual_occupy_minutes"] == 80

    # 恰好 15 分钟不算靠晚；超上界则估时偏短，两者可并存。
    both = attribute_overruns(
        [booking(moor=100)], {"J9": 70.0},
        [receipt(moored=100 + LATE_MOOR_TOLERANCE, started=120, ended=190, departed=200)],
        [], CUTOFF, [ship()], YARD, 220,
    )[0]
    assert both["mooring_judgment"] == ON_TIME
    assert both["estimate_judgment"] == ESTIMATE_SHORT
    assert both["over_high_minutes"] == 15


def test_unbooked_calls_are_not_attributed():
    held = Booking(call="J8", berth=None, moor=None, sail=None, wait=None,
                   state="继续候泊", reason="", cranes=2, margin=None)
    rows = attribute_overruns(
        [booking("J9"), held], {"J9": 70.0},
        [receipt("J9"), receipt("J8")], [], CUTOFF,
        [ship("J9"), ship("J8")], YARD, 200,
    )
    assert {row["call"] for row in rows} == {"J9"}


def test_missing_ship_profile_for_changed_condition_is_rejected():
    with pytest.raises(ValueError, match="报港画像"):
        attribute_overruns(
            [booking()], {"J9": 200.0}, [receipt(berth="K2")],
            history(*range(7)), CUTOFF, [], YARD, 200,
        )


def test_missing_original_bound_for_unchanged_condition_is_rejected():
    with pytest.raises(ValueError, match="占泊上界"):
        attribute_overruns(
            [booking()], {}, [receipt()],
            [], CUTOFF, [ship()], YARD, 200,
        )


def test_pipeline_exposes_attribution_evidence_on_review_stage():
    from berthwise.pipeline import run
    records = run()["stages"][5]["records"]
    by_call = {row["call"]: row for row in records if "estimate_judgment" in row}
    assert by_call["PAC-152"]["estimate_judgment"] == ESTIMATE_SHORT
    assert by_call["PAC-158"]["switch"] == SCENE_CHANGE
    assert by_call["PAC-158"]["bound_basis"] == "按实靠工况重估上界"
    assert by_call["PAC-162"]["mooring_judgment"] == MOORING_LATE
    assert by_call["PAC-162"]["estimate_judgment"] == ESTIMATE_OK
    assert by_call["PAC-161"]["switch"] == ATTRIBUTION_PAUSED
