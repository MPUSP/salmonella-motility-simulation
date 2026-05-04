# Salmonella Motility Simulation

An agent-based, standalone 2D single-cell motility simulation for flagellated bacteria.

This project contains Python scripts to simulate single-cell movement in various predefined conditions.
These conditions are currently:

Strains:

- `PproA`
- `WT`
- `PproB`

Environments:

- `liquid`
- `agarose`

The project uses predefined parameters obtained from single cell measurements, see `data/motility_summary_parameters.csv`.
An arbitrary number of `phenotype` x `environment` combinations can be added by extending the input CSV file.
It is **not** a full inference pipeline and it does **not** refit parameters from raw trajectory data.

## Contents

- `src/salmonella_motility_simulation/`: Installable Python package.
- `src/salmonella_motility_simulation/__main__.py`: CLI entry point and simulation implementation.
- `src/salmonella_motility_simulation/__init__.py`: Package marker and top-level package metadata.
- `src/*.py`: Python source files for classes, simulations and plotting.
- `data/motility_summary_parameters.csv`: Input parameter table.
- `output/`: Figures and tables as output from the simulation.
- `pyproject.toml`: Project configuration and dependencies.

## Packaging and imports (PyPI standard)

This repository follows the recommended `src/` layout for Python packages.

- Why `src/` layout: it helps prevent accidentally importing local source files as if they were installed packages.
- Why `__init__.py` exists: it marks `salmonella_motility_simulation` as a package and defines top-level package metadata.
- Why `__main__.py` exists: `python -m salmonella_motility_simulation` executes this module.

Authoritative references:

- Packaging guide (src layout): https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/
- Packaging tutorial (pyproject-based builds): https://packaging.python.org/en/latest/tutorials/packaging-projects/
- Python import system reference: https://docs.python.org/3/reference/import.html
- `__main__` documentation: https://docs.python.org/3/library/__main__.html

## Scientific purpose

The goal of this script is to provide a model that is:

- more biologically interpretable than a pure active Brownian particle model,
- much simpler than a large multi-state transport engine,
- directly grounded in observed or pre-estimated summary motility parameters,
- easy for another scientist to read, explain, and modify.

## Model overview

The model has three main components.

### 1. Motile cells in run mode

Motile cells move with:

- a phenotype- and medium-specific run speed,
- gradual angular decorrelation through rotational diffusion,
- a stochastic chance of entering a reorientation state.

In this state, the cell performs the visually dominant long displacements in the
simulation.

### 2. Reorientation state

Cells occasionally pause or strongly slow down for a short time.

During this state:

- translational motion is weak,
- the state lasts for a short random duration,
- when the state ends, the heading changes by a random turn angle.

This is a simple coarse-grained analogue of pauses / tumbles / reorientation
events.

### 3. Non-motile cells

A phenotype- and medium-specific fraction of cells are permanently non-motile
throughout the simulation.

These cells:

- never enter active run mode,
- undergo only weak passive diffusion,
- contribute short, local trajectories.

## Agarose model

The agarose condition adds one explicit environmental interaction:

- the environment contains static, non-overlapping circular obstacles,
- cells are not initialized inside obstacles,
- if a motile cell overlaps an obstacle after a proposed move, it is projected
  back to the obstacle surface.

After contact, the cell either:

- slides tangentially along the obstacle with reduced displacement, or
- enters a short stalled state with a phenotype-specific probability.

This gives the agarose condition a mechanistically clearer interpretation than a
simple global speed reduction, while still keeping the code compact.

## What the model deliberately does not include

To preserve clarity, the script does **not** attempt to model:

- chemotaxis,
- cell-cell interactions,
- hydrodynamics,
- wall accumulation,
- phenotype switching,
- source-target transport metrics,
- pore-network reconstruction,
- direct fitting to raw trajectories.

The script should be read as an **illustrative but data-grounded track
generator**.

## Input CSV

The script reads one CSV file with the following required columns:

- `phenotype`
- `medium`
- `motile_fraction`
- `run_speed_um_s`
- `rotational_diffusion_rad2_s`
- `reorientation_rate_s`
- `reorientation_duration_s`
- `turn_angle_sd_rad`
- `passive_diffusion_um2_s`
- `stall_probability`
- `stall_mean_duration_s`

The script validates that all of these columns are present and filters to the
six required phenotype x environment combinations.

### Meaning of each parameter

#### `motile_fraction`

Fraction of cells that are assigned to the motile subpopulation at the start of
the simulation.

#### `run_speed_um_s`

Speed of a motile cell during run mode, in micrometers per second.

#### `rotational_diffusion_rad2_s`

Angular diffusion coefficient controlling how quickly the heading wanders during
run mode.

Higher values produce more curved and less persistent trajectories.

#### `reorientation_rate_s`

Rate at which a running cell enters the reorientation state.

#### `reorientation_duration_s`

Mean duration of a single reorientation event.

#### `turn_angle_sd_rad`

Standard deviation of the heading change applied when reorientation ends.

#### `passive_diffusion_um2_s`

Weak translational diffusion used for:

- non-motile cells,
- reorientation motion,
- stalled motion.

#### `stall_probability`

In agarose only, probability that an obstacle contact leads to a short stall
instead of tangent sliding.

#### `stall_mean_duration_s`

Mean duration of a stall event in agarose.

## Default parameter file

The bundled file `data/motility_summary_parameters.csv` is a compact summary
table derived from previously calibrated or observed phenotype-level motility
quantities. It is intended as a ready-to-run default dataset for the model.

## Figure design

The output figure is styled for readability and comparison:

- colorblind-safe phenotype colors:
  - `PproA` = orange
  - `WT` = gray
  - `PproB` = blue
- no axis ticks
- equal aspect ratio in each panel
- light gray agarose obstacles
- translucent tracks
- small endpoint markers
- compact parameter annotation boxes

The figure footer explicitly states that the model is coarse-grained and
illustrative, even though it is parameterized by observed or pre-estimated
summary values.

## Reproducibility

The script uses `numpy.random.default_rng` with deterministic seeds.

This means:

- each panel is reproducible,
- obstacle placement is reproducible,
- different panels are not accidentally identical.

The script avoids hidden global RNG state.

## Requirements

The script uses only:

- `numpy`
- `pandas`
- `matplotlib`
- Python standard library

Install them with:

```bash
pixi install
```

## Usage

Run with the bundled defaults:

```bash
pixi run simulation
```

This writes:

`output/single_cell_motility_tracks.png`

You can also specify custom paths:

```bash
PYTHONPATH=src python -m salmonella_motility_simulation \
  --csv data/motility_summary_parameters.csv \
  --output output/my_tracks.png
```

If you want to build the package artifacts as for PyPI release:

```bash
python -m pip install --upgrade build
python -m build
```

This creates wheel and source distribution files under `dist/`.

## Script structure

The script is intentionally organized into readable sections:

1. imports and constants
2. dataclasses
3. CSV loading and validation
4. obstacle generation
5. collision helpers
6. population simulation
7. plotting
8. CLI parsing
9. `main()`

This makes it easier to adapt one part of the model without digging through a
large analysis framework.

## Interpreting the visual output

Typical qualitative trends you should expect are:

- in liquid, all three phenotypes explore broadly, but with visibly different
  persistence and motile fraction,
- in agarose, differences between strains become visually stronger,
- low-motility phenotypes become more confined and locally trapped,
- high-motility phenotypes maintain broader exploration despite obstacle
  collisions.

Because the script is designed for representative tracks, not transport
statistics, the output is best interpreted visually rather than as a formal
quantitative performance score.

## Limitations

This model should not be oversold. In particular:

- it is 2D rather than 3D,
- agarose is represented by simple disks rather than a measured pore geometry,
- reorientation is coarse-grained,
- obstacle interactions are heuristic,
- parameter values are treated as already estimated inputs,
- the output tracks are representative realizations, not a full uncertainty
  analysis.

## Suggested extensions

If you want to extend this script while keeping it readable, the safest next
steps are:

- add a companion GIF generator,
- allow obstacle density and radius to be passed as CLI arguments,
- expose simulation duration and cell count as CLI options,
- export per-cell trajectories as CSV,
- compare multiple parameter tables side by side.

## Citation / description text

If you want one sentence to describe the model in a repository or methods note,
you can use:

> A coarse-grained 2D motility model in which cells switch between run,
> reorientation, and non-motile behavior, with explicit obstacle collisions in
> agarose and phenotype-specific parameters taken from observed summary data.
