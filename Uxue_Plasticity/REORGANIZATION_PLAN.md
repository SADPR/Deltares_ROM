# Uxue_Plasticity reorganization plan

This review initially covered `/home/sares/Uxue_Plasticity`, a standalone directory. At the time of the audit, `git rev-parse --show-toplevel` returned `fatal: not a git repository`. On December 10, 2026, we moved the directory into `Deltares_ROM` and kept the old path as a symlink. The commit messages below record the original migration proposals.

The initial request was a read-only audit. The next request replaced the custom workflow with the native Kratos workflow and removed files that the native workflow no longer uses. This plan records the initial layout, its dependencies, and the migration steps. [Cleanup record](CLEANUP.md)

## 1. Initial layout

| Function | Initial workflow | Inputs and outputs |
|---|---|---|
| Environment and driver | `env.sh`, `run_all.sh` | `env.sh` defines the local Kratos path and thread counts for OpenMP and BLAS. The initial driver reused the FOM results and ran POD, PROM, and plotting in sequence. |
| Custom FOM | `fom_solver_rve.py` | Read the project parameters, materials, and mesh. Wrote stresses, strains, displacements, internal variables, and curves to `training_set/`. Wrote the log to `fom.log` and the GiD binary to `gid_output/`. |
| Custom training | `stage1_build_pod_basis.py` | Read `training_set/U_*.npy`, `batch_log.txt`, and `fom.log`. Checked that each load case completed 401 increments. Wrote the basis and summary to `results/pod/`. |
| Custom PROM | `run_prom.py` and `prom_galerkin.py` | Read the basis, project parameters, and load paths. Wrote histories and diagnostics to `results/prom/`. |
| Diagnostics | `plot_fom_prom.py` | Read the FOM and PROM histories and logs. Wrote figures and `summary.json` to `results/comparison/`. |
| Native Kratos workflow | `run_prom_kratos.py`, `plot_kratos.py` | The launcher sets the case boundary conditions. `RomManager.Fit()` runs the FOM, POD, and PROM. The plot script reads CSV files from the native run. |

- `fom_solver_rve.py` served as both a launcher and a shared module. The POD and PROM scripts imported it. The SHA-256 digests of this file, the mesh, and the two original JSON files match those of the J2 case in `ML_assisted_CLs`.
- `fom_solver_rve.py` and `prom_galerkin.py` used the same step allocation for each load segment. Their `BuildDynamicSegmentSteps` syntax trees match. They also duplicated the Newton and line search settings. The native workflow gives Kratos these responsibilities.
- `prom_galerkin.py` specified `pod_rbf_model/modes_split_elastic_first` as a default path. That folder was absent from this case. `run_prom.py` supplied `results/pod` explicitly.
- The initial results occupied `training_set/`, `gid_output/`, `results/`, and two files at the project root. The GiD configuration used a single output filename. A second load case could overwrite the first GiD binary. `.gitignore` lists those outputs for future version control.
- `env.sh` contains the absolute path to the local installation. `KRATOS_INSTALL` overrides that path. The initial scripts also resolved case files and data from the working directory. The native launcher uses a separate directory in `results/` for each run.
- The initial documentation defined `mono_pos`, `mono_neg`, and the amplitude fractions. The file names also used `theta1`, `phi1`, `alphapath`, sign and decimal substitutions, and basis identifiers without definitions.

## 2. References that affect the migration

| Item | Local references | How to preserve the reference |
|---|---|---|
| `fom_solver_rve.py` | Imports in `stage1_build_pod_basis.py` and `prom_galerkin.py`, the former README, and the original FOM command | Verify the native FOM first. Retire the dependent scripts with it. The original solver remains in `ML_assisted_CLs`. |
| `run_prom.py`, `prom_galerkin.py`, `stage1_build_pod_basis.py`, and `plot_fom_prom.py` | The former driver and README, and imports between the scripts | Update the driver and runbook together. Verify that the native workflow imports its modules before you retire the custom scripts. |
| `training_set/` and `fom.log` | The POD script read them to check convergence. The plot script used the histories and the Newton counts from the log. | Generate new native snapshots and a new basis. Identify any retained records as historical. |
| `results/pod/`, `results/prom/`, and `results/comparison/` | `run_prom.py` read the basis and case metadata from the POD stage. `plot_fom_prom.py` read both summaries and the results for each case. | Keep the retained records together. Use a separate directory such as `results/kratos_j2/` for the native workflow. |
| `gid_output/` and `Uxue_Plasticity.post.lst` | `ProjectParameters.json` named the binary. The list file pointed to `gid_output/rve_geometry.post.bin`. | Treat the binary and list file as a pair. The native run parameters disable GiD output. |
| `ProjectParameters.json`, `StructuralMaterials.json`, and `rve_geometry.mdpa` | The project parameters reference the materials and `input_filename=rve_geometry`. The case also depends on `Structure.dirichlet`, `Structure.material_1`, and `Structure.material_2`. | Keep the three file names. Generate run parameters that reference the inputs by relative paths. |
| `results/kratos_j2/rom_data/` | RomManager writes a SQLite database and uses hashes to identify the associated arrays. The native workflow reads `RomParameters.json` with the basis matrix. | Keep these files together in the run directory. The database needs the same hashes and array paths. |

The search found test symlinks in `/tmp/uxue-prom.CvXq7pYI` and `/tmp/uxue-native.HKL3hhtq`. The symlinks pointed to the inputs or other case files for those temporary tests. The initial project had no internal symlinks or project-specific hash manifests. A search for `Uxue_Plasticity` and imports of `prom_galerkin` found no references in the code and documentation examined in `Deltares_ROM`, `ML_assisted_CLs`, and `ML_assisted_CLs_clean`.

The audit could not verify remote Slurm jobs, Sherlock clones, or other interactive sessions. This environment lacked `squeue` and `sacct`. The local `/home/sares/Sherlock` directory was empty and had no remote mount. The custom PROM run still wrote results at the start of the audit. That run later exited with code 0. Before you move shared data, check the queue and clones from a session with access to Sherlock. Check local consumers of each affected path.

## 3. Migration steps

| Step | Scope and references | Quick check | Proposed commit message |
|---|---|---|---|
| 1. Add the native launcher | Small change. Keep the project parameters, constitutive law, and mesh. Generate run parameters. Add `run_prom_kratos.py` with `RomManager.Fit()`. | Run tension and compression for four increments each. Confirm both builder names and four snapshots per simulation. | `Add J2 training with RomManager` |
| 2. Update the driver and runbook | Small change. Make `run_all.sh` load `env.sh`, invoke the native launcher, and call `plot_kratos.py`. Give the native runs separate output paths. | Check `env.sh` and `run_all.sh` with `bash -n`. Generate figures from the short test CSV files. Confirm that the driver rejects an existing output directory. | `Connect the driver and plots to the native Kratos workflow` |
| 3. Verify the native workflow | Solver change. Run both full load ramps before you retire custom code. Check the boundary conditions, increment counts, and reproduction errors. | Check 401 rows per load case and per model, the final amplitudes, the global Galerkin settings, and the disabled HROM flags. Compare the PROM histories with those of the same native FOM. | `Record the J2 verification with global Galerkin` |
| 4. Retire the custom workflow | Requires approval for the exact files and data. Update commands, temporary links, and any external references that appear. Keep the agreed logs, figures, and summaries. | Run the short test from the project root after cleanup. Check that the native launcher and the plot script run with the retired inputs absent. | `Retire the custom J2 workflow` |
| 5. Adopt Git or move histories | Requires approval. Select a repository or initialize Git. Keep that step separate from any move of results. A future `clean.sh` applies only to the selected run directory. | Check excluded data and active sessions. Test the list mode of the proposed cleanup script on the intended directory. | `Define versioned files and per-run outputs` |

The plan preserves the names of the mesh, materials, and submodels. The local workflow needs one directory per run. If the project adds parameter sweeps or Slurm jobs, a campaign template and a `run.sh` per run would serve that workflow.

## 4. Draft runbook

```bash
cd Uxue_Plasticity
bash run_all.sh --output results/kratos_j2_03 --tolerance 1e-6
```

1. If you use another installation, set `KRATOS_INSTALL`. The driver loads `env.sh`. The installation needs StructuralMechanics, ConstitutiveLaws, LinearSolvers, and RomApplication.
2. Run the driver. `run_prom_kratos.py` reads the project parameters, mesh, and materials. It generates run parameters with relative paths. The sign of the prescribed `Exx` amplitude identifies tension or compression.
3. Read `summary.json` and the CSV files for the quantitative comparison. `RomManager.Fit()` runs the two full cases, computes a POD basis from converged states, and reproduces the loads with global Galerkin.
4. Open `fom_prom.png` for stress curves and Newton iterations. Open `stress_error.png` for the error in stress relative to the FOM. `plot_kratos.py` uses the CSV files and the summary to generate both figures.

The suffix `repeat` identifies the repeat of `results/kratos_j2/`, and `03` identifies the third native run. The files `fom_tension.csv` and `fom_compression.csv` contain FOM histories. The files `rom_tension.csv` and `rom_compression.csv` contain PROM histories. The option `--tolerance` controls POD truncation. The driver requires a new output path for each run. The case inputs suffice to regenerate the Kratos database arrays. The CSV files contain the data for the figures.

In the custom workflow, `mono_pos` meant tension and `mono_neg` meant compression. The fields in `0p25_0p5_0p75_1p0` listed fractions of the final amplitude. The `alphapath_` tag encoded the load waypoints with `p` for a plus sign, `m` for a minus sign, and `d` for a decimal point. The case fixed `theta1` and `phi1` at zero. The tag `uniax_c0` selects the xx component, and `amax` is the reference amplitude. The matrix `Phi_f` contains the free-DOF basis. The matrix `Phi_d` maps the boundary conditions to the prescribed degrees of freedom.

In the archived run, the FOM log reports 87.7 s for the tension increments and 85.3 s for compression. The POD summary reports 0.36 s. The PROM summary reports 78.9 s for tension and 75.3 s for compression. The local archive at `results/archive_custom/` contains these records.

## Native Kratos verification

The short test of four increments per case confirmed both builders. The first attempt returned `AttributeError: 'numpy.ndarray' object has no attribute 'items'` because the database interface expects a dictionary of quantities of interest. The launcher passes a scalar quantity of interest to Kratos and writes the histories to CSV.

The second attempt returned code 139 when the global builder used the previous stiffness. The final configuration uses the current tangent in both models and retains the native line search.

The full run exited with code 0. At a POD tolerance of `1e-6`, Kratos retained 100 modes. Each model completed 401 increments for both loads. The relative L2 errors in mean stress were 1.252 × 10⁻⁶ for tension and 1.236 × 10⁻⁶ for compression. The log spans about 56 s from the first to the last write. The local summary and log are `results/kratos_j2/summary.json` and `results/kratos_j2.log`.
