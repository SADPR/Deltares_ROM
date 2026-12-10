#!/usr/bin/env bash
export KRATOS_INSTALL="${KRATOS_INSTALL:-/home/sares/Kratos_Eigen_Check/bin/Release}"
export PYTHONPATH="$KRATOS_INSTALL${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${UXUE_OMP_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${UXUE_BLAS_THREADS:-1}"
export MPLBACKEND=Agg
