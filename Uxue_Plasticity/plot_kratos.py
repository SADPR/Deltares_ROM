import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Plot FOM and PROM results from RomManager.")
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    folder = args.run_directory
    summary = json.loads((folder / "summary.json").read_text())
    labels = {"tension": "Tension", "compression": "Compression"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), layout="constrained")
    for column, case in enumerate(summary["cases"]):
        name = case["case"]
        fom = np.loadtxt(folder / f"fom_{name}.csv", delimiter=",", skiprows=1)
        prom = np.loadtxt(folder / f"rom_{name}.csv", delimiter=",", skiprows=1)
        curve, newton = axes[:, column]
        for series, label, color, style in (
            (fom, "Kratos FOM", "#16526d", "-"),
            (prom, "Kratos PROM", "#bd542b", "--"),
        ):
            curve.plot(100 * series[:, 1], series[:, 2] / 1e6, label=label, color=color, linestyle=style)
            newton.step(series[:, 0], series[:, 3], where="mid", label=label, color=color, linestyle=style)
        curve.set(
            title=labels[name], xlabel=r"Prescribed $\bar{\varepsilon}_{xx}$ [%]",
            ylabel=r"$\sigma_{xx}$ averaged over the solid [MPa]",
        )
        newton.set(xlabel="Increment", ylabel="Newton iterations")
        for ax in (curve, newton):
            ax.legend(frameon=False)
            ax.grid(alpha=0.22)
    fig.savefig(folder / "fom_prom.png", dpi=200)
    plt.close(fig)

    error, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, case in zip(axes, summary["cases"], strict=True):
        name = case["case"]
        fom = np.loadtxt(folder / f"fom_{name}.csv", delimiter=",", skiprows=1)
        prom = np.loadtxt(folder / f"rom_{name}.csv", delimiter=",", skiprows=1)
        ax.plot(fom[:, 0], (prom[:, 2] - fom[:, 2]) / 1e6, color="#bd542b")
        ax.set(
            title=labels[name], xlabel="Increment",
            ylabel=r"$\sigma_{xx}^{PROM}-\sigma_{xx}^{FOM}$ [MPa]",
        )
        ax.grid(alpha=0.22)
    error.savefig(folder / "stress_error.png", dpi=200)
    plt.close(error)


if __name__ == "__main__":
    main()
