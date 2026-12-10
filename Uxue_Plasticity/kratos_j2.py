import json
import os
from pathlib import Path

import KratosMultiphysics as KM
import KratosMultiphysics.ConstitutiveLawsApplication
import numpy as np


DT = 0.0025
DEFAULT_SEGMENT_STEPS = (100, 100, 101, 100)


def write_project(root, output, segment_steps):
    deck = json.loads((root / "ProjectParameters.json").read_text())
    deck["analysis_stage"] = "KratosMultiphysics.StructuralMechanicsApplication.structural_mechanics_analysis"
    deck["solver_settings"]["material_import_settings"]["materials_filename"] = os.path.relpath(
        root / "StructuralMaterials.json", output,
    )
    deck["modelers"][0]["parameters"]["input_filename"] = os.path.relpath(root / "rve_geometry", output)
    deck["output_processes"] = {}
    end_time = 0.0
    corners = [end_time]
    for count in segment_steps:
        for _ in range(count):
            end_time += DT
        corners.append(end_time)
    deck["solver_settings"]["time_stepping"]["time_step"] = DT
    deck["solver_settings"]["use_old_stiffness_in_first_iteration"] = False
    deck["problem_data"]["end_time"] = end_time
    with (output / "ProjectParameters.json").open("w") as handle:
        json.dump(deck, handle, indent=2)
        handle.write("\n")
    return corners


def make_load_update(corners):
    unit_slopes = [0.25 / (right - left) for left, right in zip(corners, corners[1:])]

    def update(parameters, mu=None):
        if mu is None:
            return parameters
        amplitude = float(mu[0])
        slope = amplitude * unit_slopes[0]
        terms = [f"({slope:.17g})*t"]
        for i, time in enumerate(corners[1:-1], start=1):
            slope_change = amplitude * (unit_slopes[i] - unit_slopes[i - 1])
            offset = f"(t-({time:.17g}))"
            terms.append(f"({0.5 * slope_change:.17g})*({offset}+abs{offset})")
        formula = "(x-0.5)*(" + "+".join(terms) + ")"
        constraint = parameters["processes"]["constraints_process_list"][0]["Parameters"]
        constraint["value"][0].SetString(formula)
        return parameters

    return update


def observe_kratos(histories, cls, model, parameters, mu=None):
    """Capture convergence and quantities of interest from unmodified Kratos solvers."""

    class Observation(cls):
        def Initialize(self):
            super().Initialize()
            self.history = []
            if mu is None:
                return
            solver = self._GetSolver()
            builder = solver._GetBuilderAndSolver()
            builder_name = type(builder).__name__
            self.kind = "ROM" if builder_name == "GlobalROMBuilderAndSolver" else "FOM"
            print(f"J2_BUILDER mu={mu[0]} {builder_name}", flush=True)
            self.model_part = solver.GetComputingModelPart()
            self.elements = list(self.model_part.Elements)
            self.weights = [
                np.asarray(element.CalculateOnIntegrationPoints(KM.INTEGRATION_WEIGHT, self.model_part.ProcessInfo))
                for element in self.elements
            ]
            self.volume = sum(weights.sum() for weights in self.weights)
            if not self.volume > 0.0:
                raise RuntimeError("The model part has zero integration volume.")
            self.boundary = max(self.model.GetModelPart("Structure.dirichlet").Nodes, key=lambda node: node.X0)
            solve = solver.SolveSolutionStep

            def require_convergence():
                converged = solve()
                if not converged:
                    step = self.model_part.ProcessInfo[KM.STEP]
                    raise RuntimeError(f"{type(builder).__name__}, mu={mu[0]}, increment {step} failed to converge.")
                return converged

            solver.SolveSolutionStep = require_convergence

        def FinalizeSolutionStep(self):
            super().FinalizeSolutionStep()
            info = self.model_part.ProcessInfo
            stress = 0.0
            for element, weights in zip(self.elements, self.weights):
                values = element.CalculateOnIntegrationPoints(KM.CAUCHY_STRESS_VECTOR, info)
                stress += weights @ np.asarray(values)[:, 0]
            macro_strain = self.boundary.GetSolutionStepValue(KM.DISPLACEMENT_X) / (self.boundary.X0 - 0.5)
            self.history.append((info[KM.STEP], macro_strain, stress / self.volume, info[KM.NL_ITERATION_NUMBER]))
            print(f"J2_STEP mu={mu[0]} step={info[KM.STEP]} nl={info[KM.NL_ITERATION_NUMBER]}", flush=True)

        def GetFinalData(self):
            series = np.asarray(self.history, dtype=float)
            histories[self.kind, float(mu[0])] = series
            return {"final_stress_xx_pa": float(series[-1, 2])}

    return Observation(model, parameters)


def add_case_arguments(parser, output):
    parser.add_argument("--output", type=Path, default=Path(output))
    parser.add_argument("--amplitude", type=float, default=0.003)
    parser.add_argument("--segment-steps", nargs=4, type=int, default=DEFAULT_SEGMENT_STEPS)


def prepare_run(args, parser):
    if not (np.isfinite(args.amplitude) and args.amplitude > 0 and min(args.segment_steps) > 0):
        parser.error("Specify a finite positive amplitude and four positive segment step counts.")
    root = Path(__file__).resolve().parent
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    corners = write_project(root, output, args.segment_steps)
    os.chdir(output)
    return make_load_update(corners)


def save_history(path, series, expected_steps):
    if series.shape != (expected_steps, 4) or not np.isfinite(series).all():
        raise RuntimeError(f"Invalid history for {path}: {series.shape}")
    if not np.array_equal(series[:, 0], np.arange(1, expected_steps + 1)):
        raise RuntimeError(f"Invalid step sequence for {path}.")
    np.savetxt(
        path, series, delimiter=",",
        header="step,macro_strain_xx,stress_xx_pa,newton_iterations", comments="",
        fmt=("%d", "%.17g", "%.17g", "%d"),
    )
