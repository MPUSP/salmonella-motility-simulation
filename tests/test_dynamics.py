"""Tests for the dynamics of the motility simulation.

Each test pins one property the model is supposed to have, so a regression shows
up as a failing assertion instead of as a shifted figure. Three of them would
have failed on release 1.0.0:

* ``test_stall_occupancy_does_not_grow_as_the_time_step_shrinks``
* ``test_net_displacement_is_step_independent``
* ``test_liquid_diffusivity_matches_the_persistence_relation``

The rest guard the two behaviour-preserving changes and the legacy path.

Run with either::

    PYTHONPATH=src python tests/test_dynamics.py
    PYTHONPATH=src pytest tests

The module needs no test framework: it runs on the packages the simulation
already depends on.
"""

import dataclasses
import math
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import reference_release_1_0_0 as reference  # noqa: E402

from salmonella_motility_simulation import simulation  # noqa: E402
from salmonella_motility_simulation.__main__ import (  # noqa: E402
    load_parameter_table,
)

CONFIG_PATH = ROOT / "data" / "config.yml"
PARAMETER_PATH = ROOT / "data" / "motility_summary_parameters.csv"

PARAMETERS = load_parameter_table(PARAMETER_PATH)
WT_LIQUID = PARAMETERS[("WT", "liquid")]
WT_AGAROSE = PARAMETERS[("WT", "agarose")]


def make_config(**overrides: object) -> dict:
    """Return the shipped config with ``simulation`` entries overridden."""
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    config["simulation"].update(overrides)
    return simulation.apply_box_scale(config)


def legacy(config: dict) -> dict:
    """Return the config with both dynamics flags set to the 1.0.0 behaviour."""
    config = {
        key: dict(value) if isinstance(value, dict) else value
        for key, value in config.items()
    }
    config["dynamics"] = {
        "instantaneous_reorientation": False,
        "stall_draw_per_contact": False,
    }
    return config


def stall_occupancy(result: dict, config: dict) -> float:
    """Return the fraction of motile cell-steps spent in the stalled state."""
    states = result["state_history"][:, result["is_motile"]]
    return float((states == config["states"]["stalled"]).mean())


def net_displacement_um(result: dict) -> np.ndarray:
    """Return the straight-line start-to-end distance of every track."""
    delta = result["history"][-1] - result["history"][0]
    return np.sqrt((delta**2).sum(axis=1))


# ---------------------------------------------------------------------------
# The stall test fires once per contact event
# ---------------------------------------------------------------------------

# The ladder halves the step at every rung. A per-time-step stall draw makes the
# number of draws per encounter grow as 1 / dt, so the occupancy climbs along it.
TIME_STEPS = [0.02, 0.01, 0.005, 0.0025]
LADDER_SEEDS = [1000, 1001, 1002, 1003]
LADDER_CELLS = 120
LADDER_DURATION_S = 10.0

# The ladder is the expensive part of this suite, and four tests read it, so
# each of the two dynamics is run once and the summary is kept.
_LADDER_CACHE: dict[bool, list[dict[str, float]]] = {}


def time_step_ladder(use_legacy: bool) -> list[dict[str, float]]:
    """Run WT in agarose at every rung and summarise the observables.

    Each rung reports the mean stall occupancy, the mean net displacement and
    the realised number of stalls per contact event, over
    ``LADDER_SEEDS`` x ``LADDER_CELLS`` tracks.
    """
    if use_legacy in _LADDER_CACHE:
        return _LADDER_CACHE[use_legacy]
    rungs = []
    for dt_s in TIME_STEPS:
        config = make_config(
            dt_s=dt_s, track_duration_s=LADDER_DURATION_S, n_cells=LADDER_CELLS
        )
        if use_legacy:
            config = legacy(config)
        occupancies, displacements = [], []
        contacts = stalls = 0
        for seed in LADDER_SEEDS:
            obstacles = simulation.make_obstacle_field(config, seed=seed + 300)
            result = simulation.simulate_population(config, WT_AGAROSE, obstacles, seed)
            occupancies.append(stall_occupancy(result, config))
            displacements.append(float(net_displacement_um(result).mean()))
            contacts += result["contact_events"]
            stalls += result["stall_entries"]
        rungs.append(
            {
                "dt_s": dt_s,
                "stall_occupancy": float(np.mean(occupancies)),
                "net_displacement_um": float(np.mean(displacements)),
                "contact_events": float(contacts),
                "stalls_per_contact": stalls / max(contacts, 1),
            }
        )
    _LADDER_CACHE[use_legacy] = rungs
    return rungs


def test_stall_occupancy_does_not_grow_as_the_time_step_shrinks() -> None:
    """Stall occupancy is a property of the model, not of the integration step.

    This is the sharp test. Under a per-time-step draw the occupancy has no
    limit as ``dt_s`` goes to zero, so no obstacle observable converges.
    """
    occupancies = [rung["stall_occupancy"] for rung in time_step_ladder(False)]
    spread = max(occupancies) / min(occupancies)
    assert spread < 1.25, f"stall occupancy drifts with the step: {occupancies}"


def test_net_displacement_is_step_independent() -> None:
    """Mean net displacement in agarose does not depend on the step.

    This is the convergence rule the simulation should satisfy: every group mean
    must sit within a few per cent of its value at the finest step tested. It is
    a weaker discriminator than the occupancy test above, because it averages
    over cells that never meet an obstacle, so it is run on many tracks.
    """
    means = [rung["net_displacement_um"] for rung in time_step_ladder(False)]
    finest = means[-1]
    deviations = [abs(mean - finest) / finest for mean in means]
    assert max(deviations) < 0.06, list(zip(TIME_STEPS, means))


def test_realised_stall_rate_matches_the_nominal_probability() -> None:
    """``stall_probability`` means what `README.md` says it means.

    It is the chance that one encounter ends in a stall, so the realised number
    of stalls per contact event must reproduce it at every step.
    """
    for rung in time_step_ladder(False):
        assert rung["contact_events"] > 1000, rung
        deviation = abs(rung["stalls_per_contact"] - WT_AGAROSE.stall_probability)
        assert deviation < 0.05, rung


def test_legacy_stall_rule_still_shows_the_step_dependence() -> None:
    """The legacy path is kept faithfully, defect and all.

    Two things must still happen there. An eightfold refinement of the step
    raises the stall occupancy by more than half, and the realised number of
    stalls per encounter passes 1 -- which no probability can do, and which is
    the clearest statement of what the per-time-step draw was counting.
    """
    rungs = time_step_ladder(True)
    occupancies = [rung["stall_occupancy"] for rung in rungs]
    per_contact = [rung["stalls_per_contact"] for rung in rungs]
    assert occupancies[-1] / occupancies[0] > 1.5, occupancies
    assert per_contact[-1] > 1.0, per_contact
    assert per_contact[-1] > per_contact[0], per_contact


def test_stall_entries_never_exceed_contact_events() -> None:
    """One encounter can produce at most one stall."""
    config = make_config(dt_s=0.005, track_duration_s=8.0, n_cells=20)
    obstacles = simulation.make_obstacle_field(config, seed=1300)
    result = simulation.simulate_population(config, WT_AGAROSE, obstacles, 1000)
    assert result["contact_events"] > 100, result["contact_events"]
    assert result["stall_entries"] <= result["contact_events"]


# ---------------------------------------------------------------------------
# Reorientation is instantaneous
# ---------------------------------------------------------------------------


def test_reorient_state_is_never_occupied() -> None:
    """A cell always advances; it never parks in a non-advancing state."""
    config = make_config(dt_s=0.005, track_duration_s=8.0, n_cells=20)
    result = simulation.simulate_population(config, WT_LIQUID, None, 1000)
    assert result["reorientations"] > 0, "no turn happened, so this proves nothing"
    assert not np.any(result["state_history"] == config["states"]["reorient"])


def test_legacy_path_still_occupies_the_reorient_state() -> None:
    """The legacy dwell is kept, so old results stay reproducible."""
    config = legacy(make_config(dt_s=0.005, track_duration_s=8.0, n_cells=20))
    result = simulation.simulate_population(config, WT_LIQUID, None, 1000)
    assert np.any(result["state_history"] == config["states"]["reorient"])


def test_legacy_path_needs_a_reorientation_duration() -> None:
    """A missing duration is an error, not a silent zero-length dwell."""
    config = legacy(make_config(dt_s=0.05, track_duration_s=1.0, n_cells=4))
    params = dataclasses.replace(WT_LIQUID, reorientation_duration_s=0.0)
    try:
        simulation.simulate_population(config, params, None, 1000)
    except ValueError:
        return
    raise AssertionError("a zero reorientation duration was accepted")


def test_liquid_diffusivity_matches_the_persistence_relation() -> None:
    """The simulated effective diffusivity reproduces ``v^2 tau / 2``.

    ``tau = 1 / (D_theta + lambda * (1 - exp(-sigma^2 / 2)))`` is the relation
    the motility parameters are fitted through. It has no duration term, so it
    describes a walker that turns instantly and swims the whole time. This test
    is the check that the simulated walker is that walker.

    The mean squared displacement of a persistent random walk at a finite lag is
    ``4 D [t - tau (1 - exp(-t / tau))]``, so the plain ``MSD / (4 t)``
    estimator is biased low by about ``tau / t``. The bias is divided out here.
    The box is enlarged for this test so the reflecting walls do not truncate
    the displacement.
    """
    params = WT_LIQUID
    dt_s, lag_s = 0.005, 2.0
    config = make_config(
        dt_s=dt_s,
        track_duration_s=20.0,
        n_cells=26,
        box_width_um=2000.0,
        box_height_um=2000.0,
    )
    tau = 1.0 / (
        params.rotational_diffusion_rad2_s
        + params.reorientation_rate_s
        * (1.0 - math.exp(-(params.turn_angle_sd_rad**2) / 2.0))
    )
    expected = params.run_speed_um_s**2 * tau / 2.0
    bias = 1.0 - (tau / lag_s) * (1.0 - math.exp(-lag_s / tau))

    def estimate(run_config: dict) -> float:
        lag_steps = round(lag_s / dt_s)
        estimates = []
        for seed in range(1000, 1008):
            result = simulation.simulate_population(run_config, params, None, seed)
            history, motile = result["history"], result["is_motile"]
            origins = np.arange(0, history.shape[0] - lag_steps, lag_steps)
            jumps = (
                history[origins + lag_steps][:, motile, :]
                - history[origins][:, motile, :]
            )
            estimates.append(float((jumps**2).sum(axis=2).mean()) / (4.0 * lag_s))
        return float(np.mean(estimates)) / bias

    ratio = estimate(config) / expected
    assert 0.85 < ratio < 1.15, f"D_eff is {ratio:.3f} of v^2 tau / 2"

    # And the defect this replaces: a dwell costs roughly the square of the
    # fraction of time the cell spends swimming.
    legacy_ratio = estimate(legacy(config)) / expected
    assert legacy_ratio < 0.85, legacy_ratio


# ---------------------------------------------------------------------------
# Changes that must not change any result
# ---------------------------------------------------------------------------


def test_legacy_flags_reproduce_release_1_0_0() -> None:
    """With both flags off the loop is the 1.0.0 loop, random number for random
    number, in both media."""
    config = legacy(make_config(dt_s=0.02, track_duration_s=4.0, n_cells=12))
    for seed in (1000, 1001, 1002):
        for medium in ("liquid", "agarose"):
            params = PARAMETERS[("WT", medium)]
            obstacles = (
                None
                if medium == "liquid"
                else reference.make_obstacle_field(config, seed=seed + 300)
            )
            current = simulation.simulate_population(config, params, obstacles, seed)
            expected = reference.simulate_population(config, params, obstacles, seed)
            assert np.array_equal(current["history"], expected["history"]), (
                f"{medium}, seed {seed}: trajectories differ"
            )
            assert np.array_equal(
                current["state_history"], expected["state_history"]
            ), f"{medium}, seed {seed}: state histories differ"


def test_obstacle_field_matches_the_quadratic_generator() -> None:
    """The grid-accelerated generator is an optimisation, not a new field."""
    for box_scale in (1.0, 2.0, 3.0):
        config = make_config(box_scale=box_scale)
        for seed in (300, 1300, 1301):
            fast = simulation.make_obstacle_field(config, seed=seed)
            slow = reference.make_obstacle_field(config, seed=seed)
            assert np.array_equal(fast.x_um, slow.x_um)
            assert np.array_equal(fast.y_um, slow.y_um)
            assert np.array_equal(fast.r_um, slow.r_um)


def test_obstacle_index_matches_the_linear_scan() -> None:
    """The grid index returns the same disk as the scan it replaces."""
    config = make_config()
    field = simulation.make_obstacle_field(config, seed=1300)
    width = config["simulation"]["box_width_um"]
    height = config["simulation"]["box_height_um"]
    index = simulation.ObstacleIndex(field, width, height)
    rng = np.random.default_rng(0)
    points = rng.uniform([0.0, 0.0], [width, height], size=(20000, 2))
    for x, y in points:
        assert index.nearest_overlapping(
            x, y
        ) == simulation.nearest_overlapping_obstacle(x, y, field)


def test_obstacle_index_handles_an_empty_field() -> None:
    index = simulation.ObstacleIndex(None, 148.0, 96.0)
    assert index.n_obstacles == 0
    assert index.nearest_overlapping(10.0, 10.0) is None


# ---------------------------------------------------------------------------
# The box scales without diluting the mesh
# ---------------------------------------------------------------------------


def test_box_scale_of_one_changes_nothing() -> None:
    """The default leaves the shipped configuration exactly as it is."""
    shipped = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert simulation.apply_box_scale(shipped) == shipped


def test_obstacle_count_scales_with_the_box_area() -> None:
    shipped = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    for box_scale in (2, 4, 8):
        scaled = make_config(box_scale=box_scale)
        assert (
            scaled["obstacles"]["count"] == shipped["obstacles"]["count"] * box_scale**2
        )
        assert scaled["simulation"]["box_width_um"] == (
            shipped["simulation"]["box_width_um"] * box_scale
        )


def test_enlarged_box_keeps_the_obstacle_area_fraction() -> None:
    """Scaling the count with the area holds the mesh density, within scatter."""
    published = [
        simulation.obstacle_area_fraction(
            simulation.make_obstacle_field(make_config(), seed=seed),
            make_config()["simulation"]["box_width_um"],
            make_config()["simulation"]["box_height_um"],
        )
        for seed in range(1300, 1320)
    ]
    scaled = make_config(box_scale=4)
    enlarged = simulation.obstacle_area_fraction(
        simulation.make_obstacle_field(scaled, seed=1300),
        scaled["simulation"]["box_width_um"],
        scaled["simulation"]["box_height_um"],
    )
    assert abs(enlarged - float(np.mean(published))) / enlarged < 0.06, enlarged


def test_bad_box_scale_is_rejected() -> None:
    shipped = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    shipped["simulation"]["box_scale"] = 0.0
    try:
        simulation.apply_box_scale(shipped)
    except ValueError:
        return
    raise AssertionError("a non-positive box_scale was accepted")


# ---------------------------------------------------------------------------
# Runner, so the suite needs no test framework
# ---------------------------------------------------------------------------


def main() -> int:
    """Run every test in this module and report. Returns a process exit code."""
    tests = [
        (name, value)
        for name, value in sorted(globals().items())
        if name.startswith("test_") and callable(value)
    ]
    failures = []
    for name, test in tests:
        started = time.perf_counter()
        try:
            test()
        except AssertionError as error:
            failures.append((name, error))
            outcome = "FAIL"
        else:
            outcome = "ok"
        print(f"{outcome:>4}  {name}  ({time.perf_counter() - started:.1f} s)")
    for name, error in failures:
        print(f"\nFAIL {name}\n  {error}")
    print(f"\n{len(tests) - len(failures)} of {len(tests)} tests passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
