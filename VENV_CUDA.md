# perfDSA/.venv_cuda

Separate CUDA-enabled virtualenv for perfDSA (PyTorch 2.7.1+cu118).

Created because `.venv` had CPU-only torch (`2.14.1+cpu`), so SLURM GPU jobs fell back to CPU. Kept as a second env so the in-flight CPU job was not broken mid-run.
