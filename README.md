# Inexact subspace iteration

This repository contains code to run the inexact iterative numerical algebra schemes for spectral estimation and forecasting from [https://arxiv.org/abs/2303.12534](https://arxiv.org/abs/2303.12534).

## Local setup

Use Python 3.15 and run these commands from the repository root.

```sh
python3.15 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name rarev-est --display-name "Python 3.15 (.venv)"
```

In your editor, select `.venv/bin/python` as the notebook kernel.

See the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html) for GPU installation instructions.
 
## Instructions
The Jupyter notebook [VPM_Muller_Brown.ipynb](VPM_Muller_Brown.ipynb) contains template code to simulate the Müller-Brown potential (as described in the paper)
and solve the eigenproblem with subspace iteration and forecast problems (MFPT and committor).
The neural-network training will be most efficient with a GPU.
