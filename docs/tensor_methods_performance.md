# Performance changes to the bond model in `tensor_methods.f90`

This note records three changes made to the bond-model routines (8, 10, 11) of
`src/tensor_methods.f90`, why each one was made, and what it gained. The
results are unchanged; only the order in which the arithmetic is done differs.

Notation used throughout:

| symbol | meaning |
|---|---|
| `nb` | bonds of one atom (neighbours inside the bond cutoff) |
| `M` | sparse bonds of one `site_bond` block (`n_sparse`) |
| `n_soap` | length of a SOAP vector |
| `n_bond` | length of a bond descriptor, `C**2 * n_species * (bond_lmax + 1)` |
| `N` | atoms in the frame |

## Summary

| # | change | routine | cost before | cost after |
|---|---|---|---|---|
| 1 | SOAP dot products once per atom, not once per bond | 11, new 10a | `N * nb * M * n_soap` per block | `N * M * n_soap` per block |
| 2 | matrix products instead of loops for the bond kernel | 10 | same count, done one `dot_product` at a time | same count, two `dgemm` calls |
| 3 | per-atom moments instead of a loop over pairs of bonds | 8 | `nb**2` per atom | `nb` per atom |

Time for one call of `add_bond_blocks` on a synthetic frame (100 atoms, about
110 bonds each, 4 polarisability blocks, `n_soap` = 400, `M` = 250 to 400):

| build | original | after 1 and 2 | after 1, 2 and 3 |
|---|---|---|---|
| `-O0 -fcheck=all` | 1.56 s | 0.28 s | 0.16 s |
| `-O3` | 0.74 s | 0.18 s | 0.16 s |

The six tensor components agree between all three versions to 13 or more
significant figures. How these numbers were obtained, and what they do not
cover, is in the last section.

## Change 1: SOAP kernels once per atom

### What the code did

The kernel of a bond against sparse bond `m` is a product of three dot products:

    (b_j . Qb_m) * (q_i . Qi_m) * (q_j . Qj_m)

Routine 10 received the raw SOAP vectors and computed all three inside a loop
over sparse bonds and bonds:

```fortran
do m = 1, size(Qb, 2)
    dot_i = dot_product(soap_i(:), Qi(:, m))
    do j = 1, size(b, 2)
        dot_b = dot_product(b(:, j), Qb(:, m))
        dot_j = dot_product(soap_j(:, j), Qj(:, m))
        t(:, j) = t(:, j) + ((dot_b * dot_i * dot_j) ** nint(zeta)) * alphas(:, m)
    end do
end do
```

### Why that was slow

`dot_j` is the expensive line: `n_soap` multiplications, against `n_bond`
(typically ten times fewer) for `dot_b`. But `q_j . Qj_m` depends only on the
neighbour ATOM and the sparse bond. It does not depend on which bond the atom
is seen through. An atom is the far end of about `nb` bonds, one for each
centre that has it as a neighbour, so the same `n_soap`-long dot product was
computed about `nb` times over the frame.

There was a second, smaller cost. The call passed
`soap_store(:, modulo(neighbors_list(...) - 1, n_total_sites) + 1)`. An array
indexed by a list of positions is not a contiguous block of memory, so Fortran
copied `n_soap * nb` numbers into a temporary array for every atom and block
before the routine even started.

### What the code does now

`add_bond_blocks` (routine 11) has two parts.

Part 1 runs once per frame. It goes through the neighbour list once and notes
which atoms are centres and which are the far end of a bond, and gives each a
column number counted within its species. Then, for each block, it calls the
new routine 10a twice:

```fortran
call get_soap_kernels(soap_store, <centres of the block's central species>, blk%Qi, kernels(ib)%Ki)
call get_soap_kernels(soap_store, <bond ends of the block's neighbour species>, blk%Qj, kernels(ib)%Kj)
```

`get_soap_kernels` is one matrix product, `kernel = Q^T soap`, giving
`kernel(m, atom)` for all the atoms at once.

Part 2 is the loop over atoms that was there before. Where it used to hand SOAP
vectors to routine 10, it now copies one ready-made kernel column per bond:

```fortran
kernel_j_keep(1:n_sparse, n_keep) = kernels(ib)%Kj(:, column_j(atom))
```

That is `M` numbers copied, in place of `M` dot products of length `n_soap`.

### What it gains and what it costs

- SOAP work per block falls from `N * nb * M * n_soap` to `N * M * n_soap`:
  a factor of about the number of bonds per atom.
- Only atoms that actually appear as a bond end in this MPI rank's neighbour
  list get a kernel column, so a rank does no work for atoms it never touches.
- The temporary copy of SOAP vectors per atom and block is gone.
- Cost: part 1 holds `M` numbers per atom and block. That is about as much
  memory as `soap_store` itself when `M` is close to `n_soap`.
- The argument list of routine 10 changed: it takes `kernel_i` and `kernel_j`
  in place of `soap_i`, `soap_j`, `Qi`, `Qj`. Check 10 of `tensor_test.f90` was
  updated to match; its expected numbers are the same.

## Change 2: matrix products in routine 10

### What the code did

After change 1 the remaining dot product is `dot_b`, still computed one pair
`(m, j)` at a time in the loop shown above, with the power and the
multiplication by `alphas` inside the same loop. `nint(zeta)` was evaluated
again for every pair.

### What the code does now

```fortran
!   Kmat(m, j) = b_j . Qb_m, all at once:  Kmat = Qb^T b
call dgemm("t", "n", n_sparse, n_bonds, n_bond, 1.d0, Qb, n_bond, b, n_bond, 0.d0, Kmat, n_sparse)
power = nint(zeta)
do j = 1, n_bonds
    Kmat(:, j) = (Kmat(:, j) * kernel_i(:) * kernel_j(:, j))**power
end do
!   t = delta**2 * alphas Kmat
call dgemm("n", "n", n_cols, n_bonds, n_sparse, delta**2, alphas, n_cols, Kmat, n_sparse, 0.d0, t, n_cols)
```

This is the same shape as routine 5 (`get_site_scalars`): a matrix product, an
element-wise step, a second matrix product.

### What it gains

The number of multiplications is the same as before. The gain is in how they
are done:

- `dgemm` is the BLAS matrix product. An optimised BLAS (OpenBLAS, MKL, as in
  the Mahti and Puhti makefiles) blocks the work to fit the processor's cache
  and uses its vector instructions, which a loop of separate `dot_product`
  calls cannot.
- The element-wise step runs down whole columns (`Kmat(:, j)`,
  `kernel_j(:, j)`). Fortran stores arrays column by column, so each of these
  is a contiguous run of memory.
- The exponent is converted to an integer once.

With the reference BLAS (`-lblas`, what `Makefile.Ubuntu_gfortran_mpi` links)
this part of the gain is small. Changes 1 and 2 were measured together; most of
the factor in the summary table comes from change 1.

## Change 3: bond descriptors from moments

### What the code did

For bond `j`, the descriptor needs a sum over the atom's OTHER bonds `k`:

    sum_{k /= j} R_c(r_k) * P_l(cos theta_jik)

Routine 8 did this as written, a loop over `k` inside a loop over `j`:

```fortran
do jb = 1, n_bonds
    A = 0.d0
    do k = 1, n_bonds
        if( bond_entry(jb) == bond_entry(k) )cycle
        call radial_basis(rjs(bond_entry(k)), rcut, n_channels, radial)
        cos_jik = dot_product(xyz(:, bond_entry(jb)), xyz(:, bond_entry(k))) / (rjs(bond_entry(jb)) * rjs(bond_entry(k)))
        cos_jik = max(-1.d0, min(1.d0, cos_jik))
        call legendre_polynomials(cos_jik, bond_lmax, P)
        ...
```

### Why that was slow

- The loop body runs `nb**2` times per atom: about 12 000 times at 110 bonds.
- `radial_basis` for bond `k` gives the same answer whichever `j` is being
  worked on, but it was called again for every `j`. Each call contains a
  cosine (the cutoff function) and a Chebyshev recurrence.
- The unit vectors were rebuilt, with a division, for every pair.

### The idea

With `bond_lmax = 2` the Legendre polynomials are, with `x = u_j . u_k`:

    P_0 = 1        P_1 = x        P_2 = (3 x**2 - 1) / 2

`x` is linear in `u_k` and `x**2 = u_j^T (u_k u_k^T) u_j` is linear in the
products `u_k u_k^T`. So everything that depends on `k` can be summed first,
without knowing `j`. Per radial channel `c` and neighbour species `t`:

    M0 = sum_k R_c(r_k)                  1 number
    M1 = sum_k R_c(r_k) * u_k            3 numbers
    M2 = sum_k R_c(r_k) * u_k u_k^T      6 numbers (xx yy zz xy yz zx)

and then, for each bond `j`:

    l = 0:   M0
    l = 1:   u_j . M1
    l = 2:   1.5 * u_j^T M2 u_j  -  0.5 * M0

These sums ("moments") include `k = j`, which the formula excludes. The term of
bond `j` itself is `R_c(r_j) * P_l(1) = R_c(r_j)` for every `l`, so it is
subtracted from the slot of `j`'s own species.

### What the code does now

Two passes over the bonds, neither nested in the other:

1. For each bond: its radial basis and unit vector, computed once and kept,
   and added into `M0`, `M1`, `M2`.
2. For each bond: the three orders read off the moments, the self term
   subtracted, and the result multiplied by the bond's own radial basis and
   scaled to unit length.

Three smaller things were done at the same time:

- The work array is `A(l, t, c)`, the order the descriptor index runs in, so it
  is copied into `b` in one slice per channel `a` and not through four nested
  loops.
- `b = 0.d0` and `bond_entry = 0` at the top were removed. They cleared arrays
  sized for the atom with the most neighbours in the frame, for every atom,
  although every entry that is read later is also written.
- In routine 11, an atom whose species is not the centre of any block is
  skipped before routine 8 is called.

### The rounding problem, and how it is handled

Subtracting the self term is exact on paper. In floating point it leaves noise
of about 1e-16 times the size of the moments. Normally that is far below the
answer. It is not when the other bonds contribute much less than bond `j`
does itself:

- `j` is the atom's only bond. The true answer is exactly zero; the subtraction
  gives about 1e-17, and scaling to unit length would turn that noise into a
  descriptor of length 1.
- The other bonds sit right at the cutoff, where the cutoff function makes
  them tiny. A first version without a safeguard differed from the pair loop by
  up to 7e-11 for such bonds (3 bonds out of 46 000 in a random test).

So after the subtraction the routine compares the size of the result with the
size of the moments. If the result is below one thousandth of it, that bond's
sum is redone directly over the other bonds, as the formula is written. This
keeps at least 13 significant digits everywhere and returns an exact zero for
a single bond, as before. The direct sum costs `nb` steps for that one bond; it
is taken rarely, so the routine stays linear in the number of bonds.

### What it gains and what it costs

Time for one call of routine 8, microseconds per atom (4 channels, 2 species):

| bonds | `-O0 -fcheck=all` before | after | `-O3` before | after |
|---|---|---|---|---|
| 27 | 106 | 17 | 22 | 4 |
| 49 | 270 | 31 | 57 | 8 |
| 78 | 618 | 49 | 135 | 13 |
| 114 | 1282 | 72 | 276 | 19 |

The gain grows with the number of bonds, as expected when a quadratic cost
becomes a linear one: about 5 times at 27 bonds and 15 times at 114.

Agreement with the pair loop: over 2000 random atoms (0 to 59 neighbours,
46 000 bonds) the largest difference in any descriptor entry is 1.7e-13.

Cost: the routine is tied to `bond_lmax = 2`. It stops with an error message if
the constant in `types.f90` is changed; a higher order needs one more set of
moments (27 numbers for `l = 3`) and the matching line in pass 2.

## How the numbers were measured

- Compiler: system `gfortran`, linked against the reference `-lblas` and
  `-llapack`. Only `types.f90`, `tensor_methods.f90` and a test program were
  compiled, outside the source tree.
- `tensor_test`: all checks pass after each change, built with `-fcheck=all`.
- Inputs are synthetic: random unit SOAP vectors, random neighbour directions
  and distances, random sparse sets, with some neighbours given supercell ids
  to exercise the `modulo`. The old and new versions were run on identical
  input and their outputs compared.
- Timings are wall time of a single run on a shared workstation. Read them as
  ratios, not as absolute figures.

Not covered:

- The full `turbogap` program was not rebuilt or run with these changes,
  because the `mpif90` wrapper of the build environment could not find its
  compiler at the time. The call of `add_bond_blocks` from `turbogap.f90` is
  unchanged, and routines 8 and 11 keep their argument lists.
- No real model or trajectory was timed, and nothing was compared against the
  Python reference after the changes.
- `Makefile.Ubuntu_gfortran_mpi` currently compiles with
  `-O0 -fcheck=all`. That is the right setting for debugging and the wrong one
  for timing: the `-O3` line next to it should be used before judging speed on
  real frames.

## Not done

Two further ideas were looked at and left alone:

- **Smaller MPI reduction.** Every rank reduces the full `n_soap * N`
  `soap_store` once per frame (`turbogap.f90`, before the call of
  `add_bond_blocks`). If the kernels of change 1 were computed inside
  `get_gap_soap`, where each rank already holds the SOAP vectors of its own
  atoms, only `M * N` numbers per block would need reducing and `soap_store`
  could be dropped. This touches the staged plumbing in `turbogap.f90` and
  `gap_interface.f90`.
- **One matrix product per block instead of one per atom** in routine 10, by
  collecting all of a rank's bonds of a block first. Worth doing only if
  routine 10 still shows up in a profile with an optimised BLAS.
