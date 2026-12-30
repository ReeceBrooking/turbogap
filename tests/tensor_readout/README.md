# Tensor readout test

Checks the dipole and polarisability models (`tensor_readout` and `site_bond`
blocks of a `.gap` file) against an independent evaluation of the same formulas.

```sh
make
tests/tensor_readout/run.sh
```

Non-zero exit means the program and the reference disagree by more than the
tolerance. Nothing is downloaded and no trained model is needed.

| variable              | meaning                                          |
| --------------------- | ------------------------------------------------ |
| `TURBOGAP_BIN`        | binary under test (default `bin/turbogap`)       |
| `TURBOGAP_PYTHON`     | python with numpy (default `python3`)            |
| `TURBOGAP_RANKS`      | MPI ranks for the tensor runs (default 3)        |
| `TURBOGAP_TENSOR_TOL` | relative tolerance (default `1e-10`)             |
| `TURBOGAP_KEEP`       | keep the staging directory                       |

## Unit checks

`tensor_test.f90` checks each routine of the tensor path (the kernels in
`src/tensor_methods.f90`, `get_readout_sizes` and `add_bond_blocks`) against
numbers worked out by hand, one labelled check per feature. `run.sh` builds it
against `lib/libturbogap.a` from `make` and runs it first.

## What is being compared

`gen.py` writes a 12-atom C/O periodic cell and two models, one dipole and one
polarisability, each with two soap_turbo blocks and four site_bond blocks. The
sparse sets and weights are random numbers: the predictions mean nothing
physically, but every term of the model contributes to them.

`ref.py` evaluates the model with numpy: neighbours by brute force over
periodic images, the readout geometry, the site scalars, the bond descriptors
(as a plain double loop over bonds) and the two-ended bond kernel. The one thing
it does not compute itself is the SOAP descriptor. It takes the SOAP vectors
that an ordinary energy run of the same descriptor writes with `write_soap`.

So the test covers the parsing of the model files, the readout and bond maths,
the sum over MPI ranks and the output, and it shows that the tensor code path
(`get_tensor_soap`) builds the same SOAP vectors as the energy code path
(`get_gap_soap`). It does not show that a model trained in Python is
reproduced: that needs a trained model and its Python predictions.

## Refusals

After the comparison, `run.sh` breaks the model one way at a time (a missing
site_bond `rcut` or `delta`, a soap_turbo block with its species in another
order, a keyword value of the wrong type, a block without `gap_end`, a
non-integer `zeta`, ...) and requires each run to stop with exit status 1 and
its own error message, rather than run on to an answer.
