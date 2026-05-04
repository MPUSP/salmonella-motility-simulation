"""Functions for plotting the main figure."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle


def panel_annotation(params: classes.MotilityParameters) -> str:
    """Build a compact annotation box for one panel."""
    return (
        f"motile {params.motile_fraction:.2f}\n"
        f"run {params.run_speed_um_s:.1f} um/s\n"
        f"reorient {params.reorientation_rate_s:.2f} 1/s\n"
        f"stall {params.stall_probability:.2f}"
    )


def plot_figure(
    table: dict[tuple[str, str], classes.MotilityParameters],
    out_path: Path,
    base_seed: int = 17,
) -> None:
    """Generate the polished six-panel track figure."""
    fig, axes = plt.subplots(3, 2, figsize=(11.0, 11.8), facecolor="#f8f6f1")
    fig.subplots_adjust(
        top=0.885, bottom=0.07, left=0.12, right=0.985, hspace=0.11, wspace=0.02
    )

    # get unique phenotypes and media from the table keys
    phenotypes = sorted(set(k[0] for k in table.keys()))
    media = sorted(set(k[1] for k in table.keys()))
    legend_handles = [
        Line2D([0], [0], color=table[(p, media[0])].color, lw=3, label=p)
        for p in phenotypes
    ]
    fig.suptitle(
        "Coarse-grained single-cell motility model grounded in observed summary parameters",
        fontsize=18,
        y=0.973,
    )
    fig.text(
        0.5,
        0.946,
        "Run, reorientation, and non-motile states in liquid versus agarose-like obstacle mesh",
        ha="center",
        fontsize=11.8,
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.942),
        ncol=3,
        frameon=False,
        fontsize=13,
    )

    for col, medium in enumerate(media):
        axes[0, col].set_title(
            "liquid" if medium == "liquid" else "agarose-like mesh", fontsize=16, pad=10
        )

    for row, phenotype in enumerate(phenotypes):
        fig.text(
            0.055, 0.777 - row * 0.309, phenotype, fontsize=16, va="center", ha="center"
        )
        for col, medium in enumerate(media):
            ax = axes[row, col]
            params = table[(phenotype, medium)]
            panel_seed = base_seed + row * 41 + col * 7
            obstacles = (
                None
                if medium == "liquid"
                else make_obstacle_field(
                    box_width_um, box_height_um, seed=panel_seed + 300
                )
            )
            sim = simulate_population(
                params=params,
                obstacles=obstacles,
                n_cells=n_cells,
                duration_s=track_duration_s,
                dt_s=dt_s,
                width_um=box_width_um,
                height_um=box_height_um,
                seed=panel_seed,
            )
            history = sim["history"]
            state_history = sim["state_history"]
            is_motile = sim["is_motile"]

            ax.set_facecolor("#fcfbf8")
            if obstacles is not None:
                for xo, yo, ro in zip(
                    obstacles.x_um, obstacles.y_um, obstacles.r_um, strict=True
                ):
                    ax.add_patch(
                        Circle(
                            (xo, yo),
                            ro,
                            facecolor="#cfcfcf",
                            edgecolor="none",
                            zorder=0,
                        )
                    )

            for i in range(history.shape[1]):
                alpha = 0.26 if is_motile[i] else 0.09
                lw = 1.15 if is_motile[i] else 0.8
                ax.plot(
                    history[:, i, 0],
                    history[:, i, 1],
                    color=params.color,
                    alpha=alpha,
                    lw=lw,
                    zorder=1,
                )
                final_state = int(state_history[-1, i])
                marker_color = (
                    params.color if final_state != state_nonmotile else "#b9b9b9"
                )
                marker = "s" if final_state == state_stalled else "o"
                ax.scatter(
                    history[-1, i, 0],
                    history[-1, i, 1],
                    s=19,
                    color=marker_color,
                    marker=marker,
                    edgecolor="none",
                    alpha=0.95,
                    zorder=3,
                )

            ax.text(
                0.02,
                0.98,
                panel_annotation(params),
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=9.8,
                color="#202020",
                bbox=dict(
                    boxstyle="round,pad=0.25",
                    facecolor=(1, 1, 1, 0.85),
                    edgecolor="none",
                ),
            )
            ax.set_xlim(0.0, box_width_um)
            ax.set_ylim(0.0, box_height_um)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(1.0)
                spine.set_edgecolor("#2e2e2e")

    fig.text(
        0.5,
        0.03,
        "Each panel shows 26 simulated cells over 20 s. The model is coarse-grained and illustrative, but directly parameterized by observed or pre-estimated summary motility parameters.",
        ha="center",
        fontsize=10.5,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        str(out_path), dpi=240, facecolor=fig.get_facecolor(), bbox_inches="tight"
    )
    plt.close(fig)
