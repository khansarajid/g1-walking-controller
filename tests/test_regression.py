"""Regression suite. Run after any change to the controller or parameters.

    pytest tests/ -v

Every assertion here is a property that was broken at some point during
development and is now pinned down. In particular the gait-quality checks
(swing clearance, double support, lateral drift) exist because gaits that
passed "did not fall over" still looked obviously wrong when watched:

* one shuffled, feet never leaving the ground
* one walked 2.4 m sideways while covering 2.8 m forward
* one survived 20 s from a 0.5 s settle and fell from 0.4 s and 0.6 s

so the suite checks HOW it walks, not just that it stayed upright.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from controller.simulate import rollout, robust, SETTLE_SET   # noqa: E402

PUSH_WINDOW = 0.1     # s; force x window = impulse


# --------------------------------------------------------------- Stage 0
def test_stand_stays_upright():
    m = rollout("stand", duration=20.0)
    assert m["survived"]
    assert m["tilt_max_deg"] < 10
    assert abs(m["distance_x_m"]) < 0.1


def test_stand_survives_forward_push():
    m = rollout("stand", duration=20.0, push_force=(60, 0), push_time=2.0,
                push_window=PUSH_WINDOW)
    assert m["survived"]
    assert m["tilt_max_deg"] < 25


def test_stand_survives_lateral_push():
    m = rollout("stand", duration=20.0, push_force=(0, 60), push_time=2.0,
                push_window=PUSH_WINDOW)
    assert m["survived"]


# --------------------------------------------------------------- Stage 1
def test_step_in_place_does_not_travel():
    m = rollout("step", duration=20.0)
    assert m["survived"]
    assert abs(m["distance_x_m"]) < 0.4
    assert abs(m["lateral_drift_y_m"]) < 0.4
    # both feet must genuinely leave the ground
    assert 0.5 < m["duty_factor_left"] < 0.9


# --------------------------------------------------------------- Stage 2a
def test_walk_20s():
    m = rollout("walk", duration=20.0)
    assert m["survived"]
    assert m["distance_x_m"] > 3.0
    assert abs(m["lateral_drift_y_m"]) < 0.5
    assert m["flight_frac"] < 0.05          # walking, not running


def test_walk_30s():
    m = rollout("walk", duration=30.0)
    assert m["survived"]
    assert m["distance_x_m"] > 4.5


def test_walk_survives_every_start_condition():
    ok, worst, _ = robust("walk", duration=20.0)
    assert ok, f"fell from at least one start; worst dx={worst['distance_x_m']}"


def test_walk_survives_forward_push_at_every_gait_phase():
    """40 N is the worst-case threshold, not the single-phase one.

    Survival depends on when in the cycle the push lands: 80 N is survivable
    at one phase and 60 N is not, a quarter-cycle later.
    """
    from controller import preset
    period = 1.0 / preset("walk").step_freq
    for k in range(4):
        m = rollout("walk", duration=20.0, push_force=(40, 0),
                    push_time=5.0 + k * period / 4, push_window=PUSH_WINDOW)
        assert m["survived"], f"fell when pushed at phase {k}/4"


def test_walk_survives_lateral_push():
    """Single phase only - see README, this is an upper bound not a threshold."""
    m = rollout("walk", duration=20.0, push_force=(0, 60), push_time=5.0,
                push_window=PUSH_WINDOW)
    assert m["survived"]


# --------------------------------------------------------------- Stage 2b
def test_human_gait_quality():
    """Not just upright - it must look like walking."""
    m = rollout("human", duration=20.0)
    assert m["survived"]
    assert m["distance_x_m"] > 2.0
    assert m["swing_clearance_m"] > 0.05        # feet actually leave the floor
    assert m["double_support_frac"] < 0.25      # real single support
    assert abs(m["lateral_drift_y_m"]) < 0.6    # walks forwards, not sideways


def test_human_30s():
    m = rollout("human", duration=30.0)
    assert m["survived"]
    assert m["distance_x_m"] > 3.0


def test_human_survives_every_start_condition():
    ok, worst, _ = robust("human", duration=20.0)
    assert ok, f"fell from at least one start; worst dx={worst['distance_x_m']}"


# --------------------------------------------------------- known limitation
@pytest.mark.parametrize("k_vx,expect_survive", [(0.216, True), (0.0, False)])
def test_stride_is_capped_by_the_balance_feedback(k_vx, expect_survive):
    """Pins down the repo's main finding, so a refactor cannot quietly undo it.

    The Raibert term is what keeps this gait upright, and it shortens the step
    whenever the robot is slower than commanded. Remove it and the stride grows
    and the robot falls over. See README, "Key finding".
    """
    from controller import preset
    p = preset("human")
    p.k_vx = k_vx
    m = rollout(params=p, duration=15.0)
    assert m["survived"] is expect_survive
