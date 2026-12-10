import argparse
import json
from pathlib import Path

import KratosMultiphysics as KM
from KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis import (
    StructuralMechanicsAnalysis,
)

from kratos_j2 import add_case_arguments, observe_kratos, prepare_run, save_history


def main():
    parser = argparse.ArgumentParser(description="Run the J2 FOM with StructuralMechanicsAnalysis.")
    add_case_arguments(parser, "results/fom_kratos")
    args = parser.parse_args()
    update_load = prepare_run(args, parser)
    deck = KM.Parameters(Path("ProjectParameters.json").read_text())
    expected_steps = sum(args.segment_steps)
    observed = {}
    cases = []
    for name, amplitude in (("tension", args.amplitude), ("compression", -args.amplitude)):
        mu = [amplitude]
        parameters = update_load(deck.Clone(), mu)
        simulation = observe_kratos(observed, StructuralMechanicsAnalysis, KM.Model(), parameters, mu)
        simulation.Run()
        simulation.GetFinalData()
        history = observed["FOM", amplitude]
        save_history(f"fom_{name}.csv", history, expected_steps)
        cases.append({
            "case": name,
            "amplitude": amplitude,
            "increments": expected_steps,
            "max_newton_iterations": int(history[:, 3].max()),
            "final_stress_mpa": float(history[-1, 2] / 1e6),
        })
    summary = json.dumps({"solver": "StructuralMechanicsAnalysis", "cases": cases}, indent=2)
    Path("summary.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
