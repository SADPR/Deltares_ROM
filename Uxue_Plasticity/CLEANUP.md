# Retirement of the custom J2 workflow

On December 10, 2026, we removed 32 files from the custom workflow, for a total of 78,156,135 bytes. The verification run in `results/kratos_j2_repeat/` confirmed the native FOM, training, and PROM before the cleanup. The archive in `results/archive_custom/` contains the original logs, summaries, and figures. Some historical figures have Spanish labels. The native workflow reads its own inputs and results.

## Regenerate the custom results

1. Use the `homogenization_J2_using_Kratos_Hole_Tension` case from `ML_assisted_CLs` in a separate directory.
2. Run its `fom_solver_rve.py` with Kratos and ConstitutiveLawsApplication to regenerate the FOM and the GiD output.
3. Build the POD basis from the 802 converged displacement snapshots on the free degrees of freedom. Use a Euclidean SVD and a relative Frobenius truncation tolerance of `1e-6`. The archived POD summary identifies the 105 modes and the two load cases.
4. Use the case's `prom_solver_rve.py` with this basis and the two load paths in the archived POD summary.

The archived log reports 173 s for the FOM increments on the two load ramps. The custom PROM took about 154 s to replay the two cases. Its local driver stopped at the first failed load increment. It also logged the full and projected residuals after the last Newton update of each converged increment.

## Removed files

- `fom_solver_rve.py` (34,455 bytes)
- `prom_galerkin.py` (21,011 bytes)
- `stage1_build_pod_basis.py` (6,687 bytes)
- `run_prom.py` (2,389 bytes)
- `plot_fom_prom.py` (5,297 bytes)
- `Uxue_Plasticity.post.lst` (40 bytes)
- `gid_output/rve_geometry.post.bin` (11,594,500 bytes)
- `training_set/U_theta1_0.0_phi1_0.0_alphapath_p0d0000_m0d0008_m0d0015_m0d0023_m0d0030.npy` (6,805,184 bytes)
- `training_set/U_theta1_0.0_phi1_0.0_alphapath_p0d0000_p0d0008_p0d0015_p0d0023_p0d0030.npy` (6,805,184 bytes)
- `training_set/internal_variables_gp_theta1_0.0_phi1_0.0_alphapath_p0d0000_m0d0008_m0d0015_m0d0023_m0d0030.npy` (18,755,840 bytes)
- `training_set/internal_variables_gp_theta1_0.0_phi1_0.0_alphapath_p0d0000_p0d0008_p0d0015_p0d0023_p0d0030.npy` (18,755,840 bytes)
- `training_set/strain_theta1_0.0_phi1_0.0_alphapath_p0d0000_m0d0008_m0d0015_m0d0023_m0d0030.npy` (9,776 bytes)
- `training_set/strain_theta1_0.0_phi1_0.0_alphapath_p0d0000_p0d0008_p0d0015_p0d0023_p0d0030.npy` (9,776 bytes)
- `training_set/stress_theta1_0.0_phi1_0.0_alphapath_p0d0000_m0d0008_m0d0015_m0d0023_m0d0030.npy` (9,776 bytes)
- `training_set/stress_theta1_0.0_phi1_0.0_alphapath_p0d0000_p0d0008_p0d0015_p0d0023_p0d0030.npy` (9,776 bytes)
- `results/pod/Phi_d.npy` (5,888 bytes)
- `results/pod/Phi_f.npy` (1,575,968 bytes)
- `results/pod/dirichlet_dofs.npy` (2,048 bytes)
- `results/pod/free_dofs.npy` (15,136 bytes)
- `results/pod/singular_values.npy` (6,544 bytes)
- `results/prom/mono_neg_0p25_0p5_0p75_1p0/newton.csv` (18,225 bytes)
- `results/prom/mono_neg_0p25_0p5_0p75_1p0/rom_U_uniax_c0_alphapath_p0d0000ep00_m7d5000em04_m1d5000em03_m2d2500em03_m3d0000em03_amax_3.0000e-03.npy` (6,805,184 bytes)
- `results/prom/mono_neg_0p25_0p5_0p75_1p0/rom_delta_macro_strain_uniax_c0_alphapath_p0d0000ep00_m7d5000em04_m1d5000em03_m2d2500em03_m3d0000em03_amax_3.0000e-03.npy` (9,776 bytes)
- `results/prom/mono_neg_0p25_0p5_0p75_1p0/rom_macro_strain_uniax_c0_alphapath_p0d0000ep00_m7d5000em04_m1d5000em03_m2d2500em03_m3d0000em03_amax_3.0000e-03.npy` (9,776 bytes)
- `results/prom/mono_neg_0p25_0p5_0p75_1p0/rom_strain_uniax_c0_alphapath_p0d0000ep00_m7d5000em04_m1d5000em03_m2d2500em03_m3d0000em03_amax_3.0000e-03.npy` (9,776 bytes)
- `results/prom/mono_neg_0p25_0p5_0p75_1p0/rom_stress_uniax_c0_alphapath_p0d0000ep00_m7d5000em04_m1d5000em03_m2d2500em03_m3d0000em03_amax_3.0000e-03.npy` (9,776 bytes)
- `results/prom/mono_pos_0p25_0p5_0p75_1p0/newton.csv` (18,219 bytes)
- `results/prom/mono_pos_0p25_0p5_0p75_1p0/rom_U_uniax_c0_alphapath_p0d0000ep00_p7d5000em04_p1d5000em03_p2d2500em03_p3d0000em03_amax_3.0000e-03.npy` (6,805,184 bytes)
- `results/prom/mono_pos_0p25_0p5_0p75_1p0/rom_delta_macro_strain_uniax_c0_alphapath_p0d0000ep00_p7d5000em04_p1d5000em03_p2d2500em03_p3d0000em03_amax_3.0000e-03.npy` (9,776 bytes)
- `results/prom/mono_pos_0p25_0p5_0p75_1p0/rom_macro_strain_uniax_c0_alphapath_p0d0000ep00_p7d5000em04_p1d5000em03_p2d2500em03_p3d0000em03_amax_3.0000e-03.npy` (9,776 bytes)
- `results/prom/mono_pos_0p25_0p5_0p75_1p0/rom_strain_uniax_c0_alphapath_p0d0000ep00_p7d5000em04_p1d5000em03_p2d2500em03_p3d0000em03_amax_3.0000e-03.npy` (9,776 bytes)
- `results/prom/mono_pos_0p25_0p5_0p75_1p0/rom_stress_uniax_c0_alphapath_p0d0000ep00_p7d5000em04_p1d5000em03_p2d2500em03_p3d0000em03_amax_3.0000e-03.npy` (9,776 bytes)
