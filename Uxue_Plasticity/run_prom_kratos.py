import argparse
from functools import partial
import json
from pathlib import Path

import KratosMultiphysics as KM
from KratosMultiphysics.RomApplication.rom_manager import RomManager
import numpy as np


from kratos_j2 import add_case_arguments, observe_kratos, prepare_run, save_history


def main():
    parser = argparse.ArgumentParser(description="Train and verify the J2 PROM with Kratos RomManager.")
    add_case_arguments(parser, "results/kratos_j2")
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    if not 0 <= args.tolerance < 1:
        parser.error("Specify a tolerance in [0, 1).")
    update_load = prepare_run(args, parser)

    settings = KM.Parameters(json.dumps({
        "rom_stages_to_train": ["ROM"],
        "projection_strategy": "galerkin",
        "type_of_decoder": "linear",
        "assembling_strategy": "global",
        "store_nonconverged_fom_solutions": False,
        "ROM": {
            "model_part_name": "Structure",
            "svd_truncation_tolerance": args.tolerance,
            "nodal_unknowns": ["DISPLACEMENT_X", "DISPLACEMENT_Y"],
            "snapshots_interval": 1,
            "print_singular_values": True,
            "use_non_converged_sols": False,
        },
    }))
    observed = {}
    manager = RomManager(
        project_parameters_name="ProjectParameters.json",
        general_rom_manager_parameters=settings,
        CustomizeSimulation=partial(observe_kratos, observed),
        UpdateProjectParameters=update_load,
        mu_names=["macro_strain_amplitude"],
    )
    mu_train = [[args.amplitude], [-args.amplitude]]
    manager.Fit(mu_train=mu_train)
    summary = []
    expected_steps = sum(args.segment_steps)
    for mu, name in zip(mu_train, ("tension", "compression")):
        record = dict(case=name, amplitude=mu[0], increments=expected_steps)
        histories = {}
        snapshots = {}
        for kind in ("FOM", "ROM"):
            series = observed[kind, mu[0]]
            found, key = manager.data_base.check_if_in_database(kind, mu)
            if not found:
                raise RuntimeError(f"Missing {kind} snapshots for {name}.")
            snapshots[kind] = manager.data_base.get_single_numpy_from_database(key)
            if snapshots[kind].shape[1] != expected_steps:
                raise RuntimeError(f"Invalid {kind} snapshot count for {name}.")
            save_history(f"{kind.lower()}_{name}.csv", series, expected_steps)
            histories[kind] = series
            record[f"{kind.lower()}_max_iterations"] = int(series[:, 3].max())
            record[f"{kind.lower()}_final_stress_mpa"] = float(series[-1, 2] / 1e6)
        f_stress, r_stress = (histories[kind][:, 2] for kind in ("FOM", "ROM"))
        record["relative_l2_stress_xx"] = float(np.linalg.norm(f_stress-r_stress) / np.linalg.norm(f_stress))
        f_u, r_u = (snapshots[kind] for kind in ("FOM", "ROM"))
        record["relative_l2_displacements"] = float(np.linalg.norm(f_u-r_u) / np.linalg.norm(f_u))
        summary.append(record)
    native_basis = np.load("rom_data/RightBasisMatrix.npy", mmap_mode="r")
    combined = dict(pod_tolerance=args.tolerance, modes=native_basis.shape[1], cases=summary)
    Path("summary.json").write_text(json.dumps(combined, indent=2) + "\n")
    print(json.dumps(combined, indent=2))


if __name__ == "__main__":
    main()
