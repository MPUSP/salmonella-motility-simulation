"""Core simulation logic for Salmonella motility.

Two rules of the integration loop are selectable through the ``dynamics``
section of `data/config.yml`. Both default to the corrected behaviour:

``instantaneous_reorientation``
    A running cell that draws a turn changes heading and keeps swimming on the
    same step. Release 1.0.0 instead parked it in a non-advancing ``reorient``
    state for ``reorientation_duration_s``. The persistence relation the
    parameters are fitted through, ``tau = 1 / (D_theta + lambda * (1 -
    exp(-sigma^2 / 2)))``, carries no duration term: it describes a walker that
    turns instantly and swims the whole time.

``stall_draw_per_contact``
    The stall test is drawn once per contact event, on the step where a cell
    first overlaps a disk it was not already touching. Release 1.0.0 drew on
    every time step of continued overlap, so a sliding or stalled cell was
    re-drawn each step and stall occupancy grew without limit as the step
    shrank.

Set either flag to ``false`` to reproduce release 1.0.0 exactly, step for step
and random number for random number. ``tests/test_dynamics.py`` asserts that.
"""

import math
from collections import defaultdict
from typing import Any
import numpy as np
from salmonella_motility_simulation import classes

#: Translational-noise scale of a stalled cell, as a multiple of the passive
#: diffusion coefficient. Release 1.0.0 wrote this number as a bare literal
#: inside the integration loop, so it reached no config file. The value is
#: unchanged; it can now be set through ``noise.stall_translational_scale``.
STALL_TRANSLATIONAL_SCALE = 0.20

#: How far beyond a disk surface a cell must travel before its contact counts
#: as over, in micrometres. A bare overlap test would not do: a stalled cell is
#: parked one part in a million outside the surface, so it would leave and
#: re-enter contact on almost every step and the per-step re-draw would come
#: back. This distance is far larger than that projection offset and far
#: smaller than the smallest disk radius, so it separates "still touching" from
#: "left and came back" without merging two genuinely different encounters.
CONTACT_RELEASE_UM = 0.1


def dynamics_flag(config: dict[str, Any], name: str) -> bool:
    """Read one flag of the ``dynamics`` config section, defaulting to True."""
    return bool(config.get("dynamics", {}).get(name, True))


# ---------------------------------------------------------------------------
# Obstacle generation
# ---------------------------------------------------------------------------


def apply_box_scale(config: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of the config with the box enlarged and the mesh kept dense.

    ``simulation.box_scale`` multiplies both box dimensions. The obstacle count
    is scaled with the box *area*, so the disk number density, the disk-size
    distribution and the covered area fraction stay at their published values at
    any box size. Enlarging the box without scaling the count would dilute the
    mesh and raise every agarose observable, which would look like a result.

    The default, 1.0, leaves the config unchanged.
    """
    box_scale = float(config["simulation"].get("box_scale", 1.0))
    if box_scale <= 0.0:
        raise ValueError(f"simulation.box_scale must be positive, got {box_scale}")
    scaled = {
        key: dict(value) if isinstance(value, dict) else value
        for key, value in config.items()
    }
    scaled["simulation"]["box_width_um"] = (
        float(config["simulation"]["box_width_um"]) * box_scale
    )
    scaled["simulation"]["box_height_um"] = (
        float(config["simulation"]["box_height_um"]) * box_scale
    )
    scaled["obstacles"]["count"] = round(
        int(config["obstacles"]["count"]) * box_scale**2
    )
    return scaled


def obstacle_area_fraction(
    obstacles: classes.ObstacleField | None, width_um: float, height_um: float
) -> float:
    """Return the fraction of the box covered by obstacle disks.

    Disks never overlap, so the summed disk area is the covered area. Report
    this whenever the box changes: it is the evidence that an enlarged domain
    did not dilute the mesh.
    """
    if obstacles is None or obstacles.n_obstacles == 0:
        return 0.0
    return float(np.pi * np.square(obstacles.r_um).sum() / (width_um * height_um))


def make_obstacle_field(
    config: dict[str, Any],
    seed: int = 0,
) -> classes.ObstacleField:
    """Generate a reproducible non-overlapping disk field.

    Placed disks are kept in a uniform grid, so a candidate is tested only
    against the neighbourhood a conflict could come from instead of against
    every disk already placed. The random stream is consumed in the original
    order -- radius, x, y per attempt -- and the acceptance rule is unchanged,
    so for any seed and config this returns the same field as the quadratic
    version it replaces, disk for disk. Only the cost changes, from O(n^2) to
    O(attempts), which is what makes a large box affordable.
    """

    box_width_um: float = config["simulation"]["box_width_um"]
    box_height_um: float = config["simulation"]["box_height_um"]
    n_obstacles: int = config["obstacles"]["count"]
    radius_range_um: tuple[float, float] = config["obstacles"]["radius_range_um"]
    obstacle_clearance_um: float = config["obstacles"]["clearance_um"]

    rng = np.random.default_rng(seed)
    # Any conflicting pair is closer than r + ro + clearance, which is at most
    # twice the largest radius plus the clearance. A grid on that spacing puts
    # every possible conflict in the 3 x 3 cells around the candidate.
    cell_um = 2.0 * float(max(radius_range_um)) + obstacle_clearance_um
    # A plain dict with ``get``, not a defaultdict: probing a neighbour must not
    # create an entry, or the grid fills with empty cells as the field grows.
    grid: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
    circles: list[tuple[float, float, float]] = []
    attempts = 0
    max_attempts = n_obstacles * 300

    while len(circles) < n_obstacles and attempts < max_attempts:
        attempts += 1
        radius = float(rng.uniform(*radius_range_um))
        x = float(rng.uniform(radius + 1.8, box_width_um - radius - 1.8))
        y = float(rng.uniform(radius + 1.8, box_height_um - radius - 1.8))
        cell = (math.floor(x / cell_um), math.floor(y / cell_um))
        if all(
            (x - xo) ** 2 + (y - yo) ** 2 >= (radius + ro + obstacle_clearance_um) ** 2
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for xo, yo, ro in grid.get((cell[0] + dx, cell[1] + dy), ())
        ):
            circles.append((x, y, radius))
            grid.setdefault(cell, []).append((x, y, radius))

    if not circles:
        return classes.ObstacleField(np.empty(0), np.empty(0), np.empty(0))

    arr = np.asarray(circles, dtype=float)
    return classes.ObstacleField(x_um=arr[:, 0], y_um=arr[:, 1], r_um=arr[:, 2])


def sample_free_positions(
    n_cells: int,
    width_um: float,
    height_um: float,
    obstacles: classes.ObstacleField | None,
    seed: int,
) -> np.ndarray:
    """Sample initial positions while avoiding obstacle interiors."""
    rng = np.random.default_rng(seed)
    pts: list[tuple[float, float]] = []
    attempts = 0
    while len(pts) < n_cells and attempts < 20000:
        attempts += 1
        x = float(rng.uniform(1.0, width_um - 1.0))
        y = float(rng.uniform(1.0, height_um - 1.0))
        if obstacles is None or obstacles.n_obstacles == 0:
            pts.append((x, y))
            continue
        dx = x - obstacles.x_um
        dy = y - obstacles.y_um
        if np.all(dx * dx + dy * dy >= (obstacles.r_um + 0.7) ** 2):
            pts.append((x, y))
    if len(pts) != n_cells:
        raise RuntimeError("Could not place all cells outside obstacles.")
    return np.asarray(pts, dtype=float)


# ---------------------------------------------------------------------------
# Collision helpers
# ---------------------------------------------------------------------------


def nearest_overlapping_obstacle(
    x_um: float, y_um: float, obstacles: classes.ObstacleField
) -> int | None:
    """Return the overlapping obstacle with the largest penetration depth."""
    if obstacles.n_obstacles == 0:
        return None
    dx = x_um - obstacles.x_um
    dy = y_um - obstacles.y_um
    dist = np.sqrt(dx * dx + dy * dy)
    penetration = obstacles.r_um - dist
    if not np.any(penetration > 0.0):
        return None
    return int(np.argmax(np.where(penetration > 0.0, penetration, -np.inf)))


class ObstacleIndex:
    """Uniform-grid form of :func:`nearest_overlapping_obstacle`.

    The linear scan is fine for 58 disks and hopeless for the thousands a large
    box needs, because it runs once per cell per time step. The grid cell is the
    largest disk radius, so any disk a query point can overlap has its centre in
    the query cell or one of its eight neighbours. Candidates are held in
    ascending global index, so a tie in penetration resolves to the lowest index
    -- the same disk ``numpy.argmax`` picks in the linear scan. The result is
    therefore identical, which ``tests/test_dynamics.py`` asserts on random
    points.
    """

    def __init__(
        self,
        obstacles: classes.ObstacleField | None,
        width_um: float,
        height_um: float,
    ) -> None:
        self.obstacles = obstacles
        self.width_um = float(width_um)
        self.height_um = float(height_um)
        self.n_obstacles = 0 if obstacles is None else int(obstacles.n_obstacles)
        self._buckets: dict[tuple[int, int], np.ndarray] = {}
        self._neighbourhoods: dict[tuple[int, int], np.ndarray] = {}
        self._cell_um = 1.0
        if obstacles is None or self.n_obstacles == 0:
            return
        self._x = np.asarray(obstacles.x_um, dtype=float)
        self._y = np.asarray(obstacles.y_um, dtype=float)
        self._r = np.asarray(obstacles.r_um, dtype=float)
        self._cell_um = float(self._r.max())
        raw: dict[tuple[int, int], list[int]] = defaultdict(list)
        for index in range(self.n_obstacles):
            raw[self._cell_of(self._x[index], self._y[index])].append(index)
        self._buckets = {
            key: np.asarray(sorted(values), dtype=np.int64)
            for key, values in raw.items()
        }

    def _cell_of(self, x_um: float, y_um: float) -> tuple[int, int]:
        return (math.floor(x_um / self._cell_um), math.floor(y_um / self._cell_um))

    def _candidates(self, x_um: float, y_um: float) -> np.ndarray:
        """Return the disks whose centre lies in the 3 x 3 cells around a point."""
        key = self._cell_of(x_um, y_um)
        cached = self._neighbourhoods.get(key)
        if cached is not None:
            return cached
        ix, iy = key
        parts = [
            bucket
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            if (bucket := self._buckets.get((ix + dx, iy + dy))) is not None
        ]
        merged = (
            np.sort(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
        )
        self._neighbourhoods[key] = merged
        return merged

    def nearest_overlapping(self, x_um: float, y_um: float) -> int | None:
        """Return the overlapping disk with the largest penetration, or None."""
        if self.n_obstacles == 0:
            return None
        candidates = self._candidates(x_um, y_um)
        if candidates.size == 0:
            return None
        dx = x_um - self._x[candidates]
        dy = y_um - self._y[candidates]
        penetration = self._r[candidates] - np.sqrt(dx * dx + dy * dy)
        best = int(np.argmax(penetration))
        if penetration[best] <= 0.0:
            return None
        return int(candidates[best])

    def centre(self, index: int) -> tuple[float, float]:
        """Return the centre of one disk."""
        return float(self._x[index]), float(self._y[index])

    def radius(self, index: int) -> float:
        """Return the radius of one disk."""
        return float(self._r[index])

    def centre_distance(self, x_um: float, y_um: float, index: int) -> float:
        """Return the distance from a point to the centre of one disk."""
        return math.hypot(x_um - self._x[index], y_um - self._y[index])


def project_to_surface(
    x_um: float,
    y_um: float,
    center_x_um: float,
    center_y_um: float,
    radius_um: float,
    fallback_normal: tuple[float, float] = (1.0, 0.0),
) -> tuple[float, float]:
    """Project an overlapping point onto the obstacle surface."""
    dx = x_um - center_x_um
    dy = y_um - center_y_um
    dist = math.hypot(dx, dy)
    if dist < 1.0e-12:
        nx, ny = fallback_normal
        norm = math.hypot(nx, ny)
        nx /= norm
        ny /= norm
        return center_x_um + nx * (radius_um + 1.0e-6), center_y_um + ny * (
            radius_um + 1.0e-6
        )
    scale = (radius_um + 1.0e-6) / dist
    return center_x_um + dx * scale, center_y_um + dy * scale


def reflect_in_box(
    x_um: float, y_um: float, theta_rad: float, width_um: float, height_um: float
) -> tuple[float, float, float]:
    """Apply reflecting boundary conditions to a proposed position."""
    x_new = x_um
    y_new = y_um
    theta_new = theta_rad
    if x_new < 0.0 or x_new > width_um:
        theta_new = math.pi - theta_new
        x_new = float(np.clip(x_new, 0.0, width_um))
    if y_new < 0.0 or y_new > height_um:
        theta_new = -theta_new
        y_new = float(np.clip(y_new, 0.0, height_um))
    return x_new, y_new, theta_new


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def simulate_population(
    config: dict[str, Any],
    params: classes.MotilityParameters,
    obstacles: classes.ObstacleField | None,
    seed: int,
) -> dict[str, Any]:
    """Simulate one phenotype in one environment.

    Returns the trajectory arrays plus three contact diagnostics.
    ``contact_events`` counts every first overlap with a disk the cell was not
    already touching, ``stall_entries`` counts how many of those ended in a
    stall, and ``reorientations`` counts the turns. Their ratio estimates the
    realised per-encounter stall probability, which must not drift with the
    time step.
    """

    instantaneous_reorientation = dynamics_flag(config, "instantaneous_reorientation")
    stall_draw_per_contact = dynamics_flag(config, "stall_draw_per_contact")

    state_run: int = config["states"]["run"]
    state_reorient: int = config["states"]["reorient"]
    state_stalled: int = config["states"]["stalled"]
    state_nonmotile: int = config["states"]["non_motile"]
    run_translation_noise_scale: float = config["noise"]["run_translational_scale"]
    reorientation_diffusion_scale: float = config["noise"][
        "reorientation_diffusion_scale"
    ]
    stall_slide_fraction: float = config["noise"]["stall_slide_fraction"]
    stall_rotational_diffusion_scale: float = config["noise"][
        "stall_rotational_diffusion_scale"
    ]
    stall_translation_noise_scale: float = float(
        config["noise"].get("stall_translational_scale", STALL_TRANSLATIONAL_SCALE)
    )

    dt_s: float = config["simulation"]["dt_s"]
    duration_s: float = config["simulation"]["track_duration_s"]
    n_cells: int = config["simulation"]["n_cells"]
    box_width_um: float = config["simulation"]["box_width_um"]
    box_height_um: float = config["simulation"]["box_height_um"]

    if not instantaneous_reorientation and params.reorientation_duration_s <= 0.0:
        raise ValueError(
            "dynamics.instantaneous_reorientation is false, so "
            "reorientation_duration_s must be positive; got "
            f"{params.reorientation_duration_s} for {params.phenotype} in "
            f"{params.medium}."
        )

    rng = np.random.default_rng(seed)
    n_steps = int(round(duration_s / dt_s))

    pos = sample_free_positions(
        n_cells, box_width_um, box_height_um, obstacles, seed=seed + 1
    )
    theta = rng.uniform(-math.pi, math.pi, size=n_cells)
    is_motile = rng.random(n_cells) < params.motile_fraction
    state = np.where(is_motile, state_run, state_nonmotile).astype(np.int8)
    timer = np.zeros(n_cells, dtype=float)
    # Index of the disk each cell is currently touching; -1 means free.
    contact = np.full(n_cells, -1, dtype=np.int64)
    history = np.zeros((n_steps + 1, n_cells, 2), dtype=float)
    state_history = np.zeros((n_steps + 1, n_cells), dtype=np.int8)
    history[0] = pos
    state_history[0] = state

    index = ObstacleIndex(obstacles, box_width_um, box_height_um)
    passive_sigma = math.sqrt(2.0 * params.passive_diffusion_um2_s * dt_s)
    run_sigma = math.sqrt(
        2.0 * params.passive_diffusion_um2_s * run_translation_noise_scale * dt_s
    )
    reorient_sigma = math.sqrt(
        2.0 * params.passive_diffusion_um2_s * reorientation_diffusion_scale * dt_s
    )
    stall_sigma = math.sqrt(
        2.0 * params.passive_diffusion_um2_s * stall_translation_noise_scale * dt_s
    )
    run_theta_sigma = math.sqrt(2.0 * params.rotational_diffusion_rad2_s * dt_s)
    stall_theta_sigma = math.sqrt(
        2.0
        * params.rotational_diffusion_rad2_s
        * stall_rotational_diffusion_scale
        * dt_s
    )
    turn_probability = min(params.reorientation_rate_s * dt_s, 1.0)

    contact_events = 0
    stall_entries = 0
    reorientations = 0

    for step in range(1, n_steps + 1):
        for i in range(n_cells):
            x_old, y_old = pos[i]
            theta_i = theta[i]
            state_i = int(state[i])
            new_x, new_y = x_old, y_old

            if state_i == state_nonmotile:
                new_x += rng.normal(0.0, passive_sigma)
                new_y += rng.normal(0.0, passive_sigma)

            elif state_i == state_run:
                theta_i += run_theta_sigma * rng.normal()
                if rng.random() < turn_probability:
                    if instantaneous_reorientation:
                        # The turn is instantaneous: the heading kick lands here,
                        # at the transition, and the cell keeps swimming on this
                        # same step. There is no non-advancing dwell.
                        theta_i += rng.normal(0.0, params.turn_angle_sd_rad)
                        reorientations += 1
                    else:
                        state_i = state_reorient
                        timer[i] = rng.exponential(params.reorientation_duration_s)
                        new_x += rng.normal(0.0, reorient_sigma)
                        new_y += rng.normal(0.0, reorient_sigma)
                if state_i == state_run:
                    new_x += params.run_speed_um_s * dt_s * math.cos(
                        theta_i
                    ) + rng.normal(0.0, run_sigma)
                    new_y += params.run_speed_um_s * dt_s * math.sin(
                        theta_i
                    ) + rng.normal(0.0, run_sigma)

            elif state_i == state_reorient:
                timer[i] -= dt_s
                new_x += rng.normal(0.0, reorient_sigma)
                new_y += rng.normal(0.0, reorient_sigma)
                if timer[i] <= 0.0:
                    theta_i += rng.normal(0.0, params.turn_angle_sd_rad)
                    reorientations += 1
                    state_i = state_run
                    timer[i] = 0.0

            elif state_i == state_stalled:
                timer[i] -= dt_s
                theta_i += stall_theta_sigma * rng.normal()
                new_x += rng.normal(0.0, stall_sigma)
                new_y += rng.normal(0.0, stall_sigma)
                if timer[i] <= 0.0:
                    theta_i += rng.normal(0.0, params.turn_angle_sd_rad)
                    state_i = state_run
                    timer[i] = 0.0

            if index.n_obstacles and state_i in (
                state_run,
                state_reorient,
                state_stalled,
            ):
                overlap = index.nearest_overlapping(new_x, new_y)
                if overlap is None:
                    # The contact ends only once the cell is clearly clear of
                    # the disk, not on the first step its centre sits a rounding
                    # error outside the surface.
                    previous = int(contact[i])
                    if (
                        previous >= 0
                        and index.centre_distance(new_x, new_y, previous)
                        > index.radius(previous) + CONTACT_RELEASE_UM
                    ):
                        contact[i] = -1
                else:
                    cx, cy = index.centre(overlap)
                    radius = index.radius(overlap)
                    surface_x, surface_y = project_to_surface(
                        new_x,
                        new_y,
                        cx,
                        cy,
                        radius,
                        fallback_normal=(math.cos(theta_i), math.sin(theta_i)),
                    )
                    normal_x = surface_x - cx
                    normal_y = surface_y - cy
                    norm = math.hypot(normal_x, normal_y)
                    normal_x /= norm
                    normal_y /= norm
                    tangent_x = -normal_y
                    tangent_y = normal_x
                    step_x = new_x - x_old
                    step_y = new_y - y_old
                    tangent_component = step_x * tangent_x + step_y * tangent_y
                    if abs(tangent_component) < 1.0e-9:
                        tangent_component = (
                            params.run_speed_um_s
                            * dt_s
                            * (1.0 if rng.random() < 0.5 else -1.0)
                        )

                    # One draw per encounter. ``and`` short circuits, so a
                    # continued contact consumes no random number and can
                    # neither stall again nor reset a running stall timer.
                    is_new_contact = int(contact[i]) != overlap
                    if is_new_contact:
                        contact_events += 1
                    draw_stall = is_new_contact or not stall_draw_per_contact
                    if draw_stall and rng.random() < params.stall_probability:
                        stall_entries += 1
                        state_i = state_stalled
                        timer[i] = rng.exponential(params.stall_mean_duration_s)
                        new_x, new_y = surface_x, surface_y
                    else:
                        slide_dx = tangent_x * tangent_component * stall_slide_fraction
                        slide_dy = tangent_y * tangent_component * stall_slide_fraction
                        new_x = surface_x + slide_dx
                        new_y = surface_y + slide_dy
                        theta_i = math.atan2(tangent_y, tangent_x)
                        if tangent_component < 0.0:
                            theta_i += math.pi
                        second_overlap = index.nearest_overlapping(new_x, new_y)
                        if second_overlap is not None:
                            second_x, second_y = index.centre(second_overlap)
                            new_x, new_y = project_to_surface(
                                new_x,
                                new_y,
                                second_x,
                                second_y,
                                index.radius(second_overlap),
                                fallback_normal=(normal_x, normal_y),
                            )
                    contact[i] = overlap

            new_x, new_y, theta_i = reflect_in_box(
                new_x, new_y, theta_i, box_width_um, box_height_um
            )
            pos[i] = (new_x, new_y)
            theta[i] = theta_i
            state[i] = state_i

        history[step] = pos
        state_history[step] = state

    return {
        "history": history,
        "state_history": state_history,
        "is_motile": is_motile,
        "params": params,
        "obstacles": obstacles,
        "box_width_um": box_width_um,
        "box_height_um": box_height_um,
        "obstacle_area_fraction": obstacle_area_fraction(
            obstacles, box_width_um, box_height_um
        ),
        "contact_events": int(contact_events),
        "stall_entries": int(stall_entries),
        "reorientations": int(reorientations),
    }
