# J2 plasticity with Kratos

This case models a plate with a hole under plane stress. The mesh uses six-node quadratic elements and the Kratos von Mises constitutive law. The load parameter is the signed amplitude of the prescribed macroscopic strain in the xx direction. The default tension and compression cases reach +0.003 and −0.003 in 401 increments each.

## Run the full-order model

```bash
cd Uxue_Plasticity
source ./env.sh
python3 -B -u run_fom.py --output results/fom_kratos
```

`run_fom.py` runs `StructuralMechanicsAnalysis` for both load cases. It writes the run parameters, the CSV files for stress and Newton iterations, and a summary. Both launchers use `kratos_j2.py` to define loads and read solver results.

## Train and verify the reduced-order model

```bash
cd Uxue_Plasticity
bash run_all.sh --output results/kratos_j2_03 --tolerance 1e-6
```

Run either command sequence from the root of `Deltares_ROM`. If you use another Kratos installation, define `KRATOS_INSTALL` before you run the driver. The installation requires StructuralMechanicsApplication, ConstitutiveLawsApplication, LinearSolversApplication, and RomApplication. The reference run used Kratos 10.3, build `532e0dba7df`, with two OpenMP threads and one BLAS thread.

| Step | Reads | Writes |
|---|---|---|
| Configure the case | `ProjectParameters.json`, `StructuralMaterials.json`, and `rve_geometry.mdpa` | A run-specific `ProjectParameters.json` with relative paths and load conditions |
| Run `RomManager.Fit()` | The run parameters and the two load amplitudes | Converged FOM snapshots, a POD basis, and PROM snapshots in `rom_data/` |
| Export the histories | The FOM and PROM results from Kratos | Four CSV files for stress and Newton iterations, and `summary.json` with the number of modes and the relative errors |
| Plot the results | The CSV files and `summary.json` | `fom_prom.png` and `stress_error.png` |

The driver starts its own FOM runs inside `RomManager.Fit()`. The PROM uses global Galerkin projection and the full mesh. The tolerance `1e-6` controls POD truncation. Newton uses the displacement criterion and a line search in both models. The case uses the current stiffness because the global builder crashed with the previous stiffness on this build of Kratos. The plots show stress averaged over the solid volume with the integration weights from Kratos.

Select a new output directory for each run. The suffix `03` identifies the third native run. The files `fom_tension.csv` and `fom_compression.csv` contain the FOM histories. Files with the prefix `rom_` contain the PROM histories. The directory `rom_data/` contains the basis and the Kratos database. The mesh, run parameters, and amplitudes are sufficient to regenerate its arrays. Retain the CSV files, summary, figures, and log to compare runs.

The local verification run in `results/kratos_j2_repeat/` uses the two load cases from training. The first native run completed 401 increments per case with 100 modes. About 56 s elapsed between the first and last writes to its log. The workflow produces the summary and CSV files without the optional Excel dependencies.
