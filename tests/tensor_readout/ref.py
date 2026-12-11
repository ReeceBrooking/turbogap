# Independent reference: the tensor from the formulas, given the SOAP vectors that master's
# energy code path wrote (soap_1.dat, soap_2.dat).   usage: ref.py dip|pol [nobond]
import numpy as np, sys, itertools
tag = sys.argv[1]; with_bonds = len(sys.argv) < 3
T, C, CX, CB, LB = 2, 3, 2, 2, 2
RC_READ, RC_BOND, DELTA, ZETA, BDELTA, BZETA = 3.0, 4.5, 0.7, 2, 0.3, 2
D = 3 if tag == 'dip' else 6
lines = open('atoms.xyz').read().split('\n')
n = int(lines[0]); L = 6.0
spec = np.array([0 if l.split()[0] == 'C' else 1 for l in lines[2:2+n]])
pos = np.array([[float(x) for x in l.split()[1:4]] for l in lines[2:2+n]])
def read_soap(fn):
    with open(fn) as f:
        ns, nd = map(int, f.readline().split()); return np.loadtxt(f).reshape(ns, nd).T
soap = read_soap('soap_1.dat') + read_soap('soap_2.dat')      # each file has zero columns for the other species
def cols(fn, nrow): return np.loadtxt(fn).reshape(-1, nrow).T
def neigh(i, rc):
    out = []
    for j in range(n):
        for s in itertools.product(range(-2, 3), repeat=3):
            v = pos[j] + L*np.array(s) - pos[i]; r = np.linalg.norm(v)
            if 1e-9 < r < rc: out.append((j, v/r, r))
    return out
def radial(r, rc, nch):
    x = 2*(r/rc-1)**2 - 1
    Tn = [1.0, x]
    for _ in range(nch): Tn.append(2*x*Tn[-1]-Tn[-2])
    return np.array(Tn[:nch])*(0.5*(1+np.cos(np.pi*r/rc)))**2
def voigt(S): return np.array([S[0,0], S[1,1], S[2,2], S[0,1], S[1,2], S[0,2]])
def traceless(a, b):
    S = 0.5*(np.outer(a, b)+np.outer(b, a)); return voigt(S - np.eye(3)*np.trace(S)/3)
K = C*T if D == 3 else 2*C*T + (CX*T)*(CX*T+1)//2
tensor = np.zeros(D)
for i in range(n):
    v = np.zeros((D, K)); cross = np.zeros((3, CX*T))
    for j, u, r in neigh(i, RC_READ):
        R = radial(r, RC_READ, C)
        for c in range(C):
            col = c*T + spec[j]
            if D == 3: v[:, col] += R[c]*u
            else:
                v[:, col] += R[c]*np.array([1, 1, 1, 0, 0, 0.])
                v[:, C*T + col] += R[c]*traceless(u, u)
        if D == 6:
            for c in range(CX): cross[:, c*T + spec[j]] += R[c]*u
    if D == 6:
        pair = 0
        for p in range(CX*T):
            for q in range(p, CX*T):
                v[:, 2*C*T + pair] = traceless(cross[:, p], cross[:, q]); pair += 1
    cs = spec[i] + 1
    Qs = cols(f'gap/Qs_{cs}.dat', soap.shape[0]); al = np.loadtxt(f'gap/alphas_{tag}_{cs}.dat')   # [M, K]
    s = DELTA**2 * ((soap[:, i] @ Qs)**ZETA) @ al
    tensor += v @ s
    if not with_bonds: continue
    bonds = neigh(i, RC_BOND)
    NB = CB*CB*T*(LB+1)
    for jb, (j, uj, rj) in enumerate(bonds):
        A = np.zeros((CB, T, LB+1))
        for kb, (k, uk, rk) in enumerate(bonds):
            if kb == jb: continue
            x = np.clip(uj @ uk, -1, 1)
            A[:, spec[k], :] += np.outer(radial(rk, RC_BOND, CB), [1, x, 0.5*(3*x*x-1)])
        b = np.outer(radial(rj, RC_BOND, CB), A.reshape(-1)).reshape(-1)
        nb = np.linalg.norm(b)
        if nb > 0: b /= nb
        bt = spec[i]*T + spec[j] + 1
        Q = cols(f'gap/bond_{tag}_{bt}.dat', NB + 2*soap.shape[0])
        al = np.loadtxt(f'gap/bond_alphas_{tag}_{bt}.dat').reshape(Q.shape[1], -1)
        Qb, Qi, Qj = Q[:NB], Q[NB:NB+soap.shape[0]], Q[NB+soap.shape[0]:]
        t = BDELTA**2 * (((b @ Qb)*(soap[:, i] @ Qi)*(soap[:, j] @ Qj))**BZETA) @ al
        f = (0.5*(1+np.cos(np.pi*rj/RC_BOND)))**2
        if D == 3: tensor += f*uj*t[0]
        else: tensor += f*(np.array([1, 1, 1, 0, 0, 0.])*t[0] + traceless(uj, uj)*t[1])
print(' '.join(f'{x:.15e}' for x in tensor))
