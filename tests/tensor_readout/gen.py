# Synthetic two-species tensor models (random sparse sets and alphas) for an end-to-end check.
#
# gen.py          model files under gap/, as run.sh stages them
# gen.py --flat   every file in the current directory, as a regression case's
#                 files/ directory holds them (tests/regression/cases/tensor_*)
# --small         fewer sparse points and a shorter SOAP vector: the same terms
#                 and code paths in a tenth of the lines (the regression cases)
import numpy as np, os, sys
G = '' if '--flat' in sys.argv[1:] else 'gap/'
rng = np.random.default_rng(7)
SMALL = '--small' in sys.argv[1:]
T, NMAX, LMAX = (2, 2, 2) if SMALL else (2, 3, 3)
DIM = (T*NMAX)*(T*NMAX+1)//2*(LMAX+1)
RC_SOAP, RC_READ, RC_BOND = 3.5, 3.0, 4.5
C, CX, CB, LB = 3, 2, 2, 2
NB = CB*CB*T*(LB+1)
M = 3 if SMALL else 9
L = 6.0
# structure
n = 12
pos = []
while len(pos) < n:
    p = rng.random(3)*L
    if all(np.linalg.norm((p-q+L/2) % L - L/2) > 1.0 for q in pos): pos.append(p)
spec = ['C' if i % 3 else 'O' for i in range(n)]
with open('atoms.xyz', 'w') as f:
    f.write(f'{n}\nLattice="{L} 0 0 0 {L} 0 0 0 {L}" Properties=species:S:1:pos:R:3 pbc="T T T"\n')
    for s, p in zip(spec, pos): f.write(f'{s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}\n')
if G: os.makedirs(G, exist_ok=True)
def unit_cols(a): return a/np.linalg.norm(a, axis=0)
def dump(name, a):   # one value per line, column after column
    np.savetxt(G+name, a.T.reshape(-1), fmt='%.17e')
def soap_block(cs, extra):
    return f"""gap_beg soap_turbo
n_species = 2
species = C O
central_species = {cs}
rcut = {RC_SOAP} {RC_SOAP}
buffer = 0.5 0.5
atom_sigma_r = 0.5 0.5
atom_sigma_t = 0.5 0.5
atom_sigma_r_scaling = 0. 0.
atom_sigma_t_scaling = 0. 0.
amplitude_scaling = 1. 1.
n_max = {NMAX} {NMAX}
l_max = {LMAX}
nf = 4. 4.
central_weight = 1. 1.
scaling_mode = polynomial
basis = "poly3"
radial_enhancement = 0
zeta = 2
delta = 0.7
{extra}gap_end

"""
Qs = [unit_cols(rng.random((DIM, M))) for _ in range(T)]
for cs in range(T): dump(f'Qs_{cs+1}.dat', Qs[cs])
# energy model, only used to make turbogap write its SOAP vectors
with open(f'{G}energy.gap', 'w') as f:
    for cs in range(T):
        np.savetxt(f'{G}alphas_e_{cs+1}.dat', rng.random(M)-0.5, fmt='%.17e')
        f.write(soap_block(cs+1, f"desc_sparse = '{G}Qs_{cs+1}.dat'\nalphas_sparse = '{G}alphas_e_{cs+1}.dat'\n"))
for target, D, K in (('dipole', 3, C*T), ('polarisability', 6, 2*C*T + (CX*T)*(CX*T+1)//2)):
    tag = target[:3]
    KB = D//3
    with open(f'{G}{tag}.gap', 'w') as f:
        f.write(f"gap_beg tensor_readout\ntarget = {target}\nrcut = {RC_READ}\nn_channels = {C}\n"
                f"cross_channels = {0 if D == 3 else CX}\nspecies_pairs = .true.\nuse_soap = .true.\nuse_2b = .false.\nuse_3b = .false.\n"
                f"use_bond = .true.\nbond_channels = {CB}\nbond_l_max = {LB}\ngap_end\n\n")
        for cs in range(T):
            np.savetxt(f'{G}alphas_{tag}_{cs+1}.dat', rng.random((M, K))-0.5, fmt='%.17e')
            f.write(soap_block(cs+1, f"n_columns = {K}\ndesc_sparse = '{G}Qs_{cs+1}.dat'\n"
                                     f"alphas_sparse = '{G}alphas_{tag}_{cs+1}.dat'\n"))
        for bt in range(1, T*T+1):
            mb = 1 + (bt + 1)//2 if SMALL else 5 + bt   # blocks of different sizes
            Q = np.vstack([unit_cols(rng.random((NB, mb))-0.5), unit_cols(rng.random((DIM, mb))),
                           unit_cols(rng.random((DIM, mb)))])
            dump(f'bond_{tag}_{bt}.dat', Q)
            np.savetxt(f'{G}bond_alphas_{tag}_{bt}.dat', rng.random((mb, KB))-0.5, fmt='%.17e')
            f.write(f"gap_beg site_bond\nbond_type = {bt}\nrcut = {RC_BOND}\nn_bond = {NB}\nzeta = 2\ndelta = 0.3\n"
                    f"n_columns = {KB}\ndesc_sparse = '{G}bond_{tag}_{bt}.dat'\n"
                    f"alphas_sparse = '{G}bond_alphas_{tag}_{bt}.dat'\ngap_end\n\n")
for tag in ('energy', 'dip', 'pol'):
    with open(f'input_{tag}', 'w') as f:
        f.write(f"atoms_file = 'atoms.xyz'\npot_file = '{G}{tag}.gap'\nn_species = 2\nspecies = C O\nmasses = 12.01 15.99\n")
        if tag == 'energy': f.write("write_soap = .true.\n")
