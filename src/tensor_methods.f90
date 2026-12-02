! Dipole and polarisability readout for SOAP GAP models (forward pass only).
!
! STAGED FILE. Every routine below has its interface fixed, because the rest of
! the code already calls it. The bodies are yours: each one currently returns
! zeros so that the program compiles and runs. Replace everything between
! "YOUR CODE" and "END YOUR CODE"; declare any extra local variables you need
! under "Internal variables".
!
! Routines 7 -> 11 are the two-ended bond model (site_bond blocks). Routine 11
! is the one the main program calls; it uses 8, 9 and 10.
!
! Suggested order: 1 -> 11. After each one run
!     make && bin/tensor_test
! which checks the routines one at a time against hand-computed numbers.
!
! Maths and index formulas: docs/gap_tensor_readout_integration_guide.md, section 3.
! Python -> Fortran lookups: docs/python_to_fortran_cheatsheet.md.

module tensor_methods

  use types

  contains

!**************************************************************************
! 1. Sizes of the readout, derived from what the .gap file said.
!
!    Called once when the model is loaded and once per MPI rank, so that every
!    array extent in the code comes from this one place.
!
!    Set:  readout%n_dim      D   3 for a dipole, 6 for a polarisability
!          readout%n_cross    K1  cross_channels * n_species
!          readout%n_columns  K   dipole: C*T    polarisability: 2*C*T + K1*(K1+1)/2
!    From: readout%model_type (compare with model_dipole / model_polarisability),
!          readout%n_channels (C), readout%cross_channels (C_x), n_species (T)
  subroutine get_readout_sizes(readout, n_species)

    implicit none

!   Input variables
    integer, intent(in) :: n_species
!   In/out variables (inout, not out: the fields read from the file must survive)
    type(tensor_readout), intent(inout) :: readout
!   Internal variables

!   YOUR CODE
    select case( readout%model_type)
    case(model_dipole)
        readout%n_dim = 3
        readout%n_cross = 0
        readout%n_columns = readout%n_channels * n_species
    case(model_polarisability)
        readout%n_dim = 6
        readout%n_cross = readout%cross_channels * n_species
        readout%n_columns = 2 * readout%n_channels * n_species + readout%n_cross * (readout%n_cross + 1) / 2
    end select
!   END YOUR CODE

  end subroutine
!**************************************************************************




!**************************************************************************
! 2. Cutoff function: 1 at r = 0, falling smoothly to 0 at r = rcut.
!
!    Returns the SQUARED cosine, ((1 + cos(pi*r/rcut))/2)**2, which is what the
!    models are fitted with (cutoff_function = "cosine2"). All cutoff logic
!    lives here: callers use the value as returned and never square it again,
!    so another cutoff shape can be added later in this one place.
!
!    A function, not a subroutine, because it returns one number and is used
!    inside expressions.
  function cosine_cutoff(r, rcut) result(fcut)

    implicit none

!   Input variables
    real*8, intent(in) :: r, rcut
!   Output variables
    real*8 :: fcut
!   Internal variables
    real*8 :: pi

!   YOUR CODE
    pi = dacos(-1.d0)
    fcut = 0.5d0*(1.d0 + dcos((pi * r) / rcut))
    fcut = fcut**2
!   END YOUR CODE

  end function
!**************************************************************************




!**************************************************************************
! 3. Radial basis for ONE pair: warped Chebyshev polynomials times the cutoff.
!
!    radial(n) = T_{n-1}(x) * cosine_cutoff(r, rcut),   x = 2*(r/rcut - 1)**2 - 1
!    (cosine_cutoff already returns the squared cosine; do not square it here)
!
!    Called per neighbour (not for all neighbours at once): nothing is stored,
!    and the caller slices the first C_x channels for the cross group.
  subroutine radial_basis(r, rcut, n_channels, radial)

    implicit none

!   Input variables
    real*8, intent(in) :: r, rcut
    integer, intent(in) :: n_channels
!   Output variables
    real*8, intent(out) :: radial(1:n_channels)
!   Internal variables
    integer :: n
    real*8 :: x
!   YOUR CODE
    x = 2.d0 * ((r / rcut) - 1.d0)**2 - 1.d0
    radial(1) = 1.d0
    if (n_channels > 1) then
        radial(2) = x
    end if
    if (n_channels > 2) then
        do n = 3, n_channels
            radial(n) = 2.d0 * x * radial(n-1) - radial(n-2)
        end do
    end if
    radial = radial * cosine_cutoff(r, rcut)
!   END YOUR CODE

  end subroutine
!**************************************************************************




!**************************************************************************
! 4. Readout geometry v_i for every atom this MPI rank owns.
!
!    The neighbour arrays are the slices TurboGAP passes to every pair routine
!    (compare get_2b_energy_and_forces in gap.f90). Inside this routine they all
!    start at index 1:
!      n_neigh(i)           entries of atom i in the pair arrays, INCLUDING itself
!      rjs(k)               distance of pair k; the first entry of each atom is
!                           the atom itself, with rjs = 0 -> skip it
!      xyz(1:3, k)          r_j - r_i, used as stored (no sign flip)
!      neighbor_species(k)  species index t' of the neighbour, 1..n_species
!    The list is longer than the readout cutoff: keep only rjs(k) < readout%rcut.
!
!    v(1:D, 1:K, i) = [ bond basis | cross group ] of atom i. The site index is
!    last so that v(:, :, i) is one contiguous block.
!
!    This is the only routine that needs to know dipole from polarisability.
  subroutine get_readout_geometry(n_neigh, rjs, xyz, neighbor_species, n_species, readout, v)

    implicit none

!   Input variables
    real*8, intent(in) :: rjs(:), xyz(:, :)
    integer, intent(in) :: n_neigh(:), neighbor_species(:), n_species
    type(tensor_readout), intent(in) :: readout
!   Output variables
    real*8, intent(out) :: v(:, :, :)
!   Internal variables
    integer :: i, j, col, n, g, k, p, q, pair
    real*8 :: r_unit(1:3)
    real*8 :: radial(1:readout%n_channels)
    real*8 :: geom(1:6, 1:2)
    real*8 :: cross(1:3, readout%n_cross), a(1:3), b(1:3)
    real*8 :: tr
!   CROSS GROUP, declarations: you will need
!     - an array for this atom's cross vectors, 3 components x K1 slots
!       (K1 = readout%n_cross; it can be sized like radial is, from readout)
!     - integers for the two slots p, q and for a running column counter
!   Note: radial has C entries and the cross group reads the first C_x of
!   them, which is fine as long as C_x <= C.

!   YOUR CODE
    v = 0.d0
    select case( readout%model_type )
    case( model_dipole)
        k = 0
        do i = 1, size(n_neigh)
            do j = 1, n_neigh(i)
                k = k + 1
                if( j == 1 )cycle
                if( rjs(k) >= readout%rcut )cycle
                r_unit = xyz(:, k) / rjs(k)
                call radial_basis(rjs(k), readout%rcut, readout%n_channels, radial)
                do n = 1, readout%n_channels
                    col = (n - 1) * n_species + neighbor_species(k)
                    v(1:3, col, i) = v(1:3, col, i) + radial(n)*r_unit
                end do
            end do
        end do
    case(model_polarisability)
            k = 0
            do i = 1, size(n_neigh)
!               CROSS GROUP, step 1 (once per atom, before its neighbours):
!               set the cross-vector array to zero. It belongs to atom i only.
                cross = 0.d0
                do j = 1, n_neigh(i)
                    k = k + 1
                    if( j == 1 )cycle
                    if( rjs(k) >= readout%rcut )cycle
                    r_unit = xyz(:, k) / rjs(k)
                    geom(:, 1) = [1.d0, 1.d0, 1.d0, 0.d0, 0.d0, 0.d0]
                    geom(:, 2) = [r_unit(1)**2 - 1.d0/3.d0, r_unit(2)**2 - 1.d0/3.d0, r_unit(3)**2 - 1.d0/3.d0, &
                        r_unit(1) * r_unit(2), r_unit(2) * r_unit(3), r_unit(1) * r_unit(3)]
                    call radial_basis(rjs(k), readout%rcut, readout%n_channels, radial)
                    do n = 1, readout%cross_channels
                        col = (n - 1) * n_species + neighbor_species(k)
                        cross(1:3, col) = cross(1:3, col) + radial(n)*r_unit
                    end do
                    do g = 1, 2
                        do n = 1, readout%n_channels
                            col = (g - 1) * n_species * readout%n_channels + (n - 1) * n_species + neighbor_species(k)
                            v(1:6, col, i) = v(1:6, col, i) + radial(n)*geom(:, g)
                        end do
                    end do
!                   CROSS GROUP, step 2 (once per neighbour, still inside the j loop):
!                   add this pair to the cross vectors. Same as your dipole line,
!                   but into the cross-vector array, for n = 1 .. C_x only:
!                     slot = (n - 1)*n_species + neighbor_species(k)
!                     cross vector(slot) = cross vector(slot) + radial(n)*r_unit
                end do
!               CROSS GROUP, step 3 (once per atom, after ALL its neighbours):
!               the cross vectors are now complete sums. Turn them into columns:
!                 loop p = 1 .. K1, and inside it q = p .. K1   (pairs with p <= q)
!                 count the pairs as you go: 1, 2, 3, ...
!                 for each pair build the symmetric 3x3 product of vector p and
!                   vector q:  S(a,b) = 0.5*( vp(a)*vq(b) + vq(a)*vp(b) )
!                 subtract a third of its trace from the diagonal
!                 store (Sxx, Syy, Szz, Sxy, Syz, Szx) in column
!                   2*C*T + (pair count)   of v(1:6, :, i)
                pair = 0
                do p = 1, readout%n_cross
                    do q = p, readout%n_cross
                        pair = pair + 1
                        col = 2 * readout%n_channels * n_species + pair
                        a = cross(:, p)
                        b = cross(:, q)
                        tr = a(1)*b(1) + a(2)*b(2) + a(3)*b(3)
                        v(1:6, col, i) = [a(1)*b(1) - tr/3.d0, a(2)*b(2) - tr/3.d0, a(3)*b(3) - tr/3.d0, &
                            0.5d0*(a(1)*b(2) + a(2)*b(1)), 0.5d0*(a(2)*b(3) + a(3)*b(2)), 0.5d0*(a(3)*b(1) + a(1)*b(3))]
                    end do
                end do

            end do  
    end select
!   END YOUR CODE

  end subroutine
!**************************************************************************




!**************************************************************************
! 5. Site scalars of one SOAP block:  s_i(k) = delta**2 * sum_m (q_i . Q_m)**zeta * alpha(k, m)
!
!      soap(1:n_soap, 1:n_sites)        one COLUMN per atom, unit-normalised
!      Qs(1:n_soap, 1:n_sparse)         sparse points, one column each
!      alphas(1:n_cols, 1:n_sparse)     one column per sparse point
!      site_scalars(1:n_sites, 1:n_cols)
!
!    Two matrix products with an element-wise power in between;
!    local_property_predict (local_properties.f90) is the one-column version.
!    n_sites can be 0 (a chunk with no atom of this species): dgemm must not be
!    called then.
  subroutine get_site_scalars(soap, Qs, alphas, delta, zeta, site_scalars)

    implicit none

!   Input variables
    real*8, intent(in) :: soap(:, :), Qs(:, :), alphas(:, :), delta, zeta
!   Output variables
    real*8, intent(out) :: site_scalars(:, :)
!   Internal variables
    integer :: n_sites, n_sparse, n_soap, n_cols
    real*8, allocatable :: Kmat(:, :)

!   YOUR CODE
    ! Loop over each atom with its own column. Loop over m representative points.
    site_scalars = 0.d0
    n_soap = size(soap, 1)
    n_sites = size(soap, 2)
    n_sparse = size(Qs, 2)
    n_cols = size(alphas, 1)
    allocate(Kmat(1:n_sites, 1:n_sparse))
    call dgemm("t", "n", n_sites, n_sparse, n_soap, 1.d0, soap, n_soap, Qs, n_soap, 0.d0, Kmat, n_sites)
    Kmat = Kmat**nint(zeta)
    call dgemm("n", "t", n_sites, n_cols, n_sparse,  delta**2, Kmat, n_sites, alphas, n_cols, 0.d0, site_scalars, n_sites)
!   END YOUR CODE

  end subroutine
!**************************************************************************




!**************************************************************************
! 6. Contraction:  tensor(x) = tensor(x) + sum_i sum_k site_scalars(i, k) * v(x, k, i)
!
!      site_scalars(1:n_sites, 1:n_cols)
!      v(1:D, 1:n_cols, 1:n_sites)       the SAME atoms, in the same order
!      tensor(1:D)                       ADDED to: it is the running total over
!                                        all blocks and chunks (hence inout)
  subroutine contract_readout(site_scalars, v, tensor)

    implicit none

!   Input variables
    real*8, intent(in) :: site_scalars(:, :), v(:, :, :)
!   In/out variables
    real*8, intent(inout) :: tensor(:)
!   Internal variables
    integer :: i

!   YOUR CODE
    do i = 1, size(site_scalars, 1)
        tensor = matmul(v(:, :, i), site_scalars(i, :)) + tensor
    end do
!   END YOUR CODE

  end subroutine
!**************************************************************************'




!**************************************************************************
! 7. Legendre polynomials P_0 .. P_lmax at one point x (x = cos of an angle).
!
!      P_0 = 1,  P_1 = x,  (l + 1) P_{l+1} = (2l + 1) x P_l - l P_{l-1}
!
!    P is 1-based like every other array here, so the order is offset by one:
!    P(l + 1) holds P_l, and P has l_max + 1 elements (P(1) = P_0, P(2) = P_1).
  subroutine legendre_polynomials(x, l_max, P)

    implicit none

!   Input variables
    real*8, intent(in) :: x
    integer, intent(in) :: l_max
!   Output variables
    real*8, intent(out) :: P(1:l_max + 1)
!   Internal variables
    integer :: l

!   YOUR CODE
    P = 0.d0
    P(1) = 1.d0
    if( l_max > 0)then
        P(2) = x
    end if
    if( l_max > 1)then
        do l = 2, l_max
            P(l+1) = ((2*l - 1) * x * P(l) - (l - 1) * P(l-1)) / l 
        end do
    end if
!   END YOUR CODE

  end subroutine
!**************************************************************************




!**************************************************************************
! 8. Bond descriptors of ONE atom i: one unit vector per bond (i, j).
!
!    The arrays are this atom's slice of the neighbour list, as in routine 4:
!    entry 1 is the atom itself (rjs = 0, skip it). A BOND is every other entry
!    with rjs(k) < rcut. rcut is the bond cutoff, not the readout's.
!
!    For bond j the descriptor describes the bond length and where the atom's
!    OTHER bonds k sit relative to it:
!
!      b(index, j) = R_a(r_ij) * sum_{k /= j} R_c(r_ik) * P_l(cos theta_jik)
!                                 (sum over bonds k whose neighbour is species t)
!
!      index = (a - 1)*C*T*(L + 1) + ((c - 1)*T + (t - 1))*(L + 1) + l + 1
!      a, c = 1 .. C     radial channels, C = n_channels (argument: the model's
!                        bond_channels, passed in by the caller)
!      t    = 1 .. T     species of neighbour k, T = n_species
!      l    = 0 .. L     Legendre order, L = bond_lmax        (types.f90)
!                        P_l is element l + 1 of routine 7's output
!
!    R is radial_basis (routine 3) at THIS rcut with C channels; cos theta_jik
!    is the dot product of the two unit bond vectors (clamp it to [-1, 1]).
!    Finally scale each column to unit length; a column of zeros (an atom with
!    a single bond) stays zero.
!
!    Output:
!      n_bonds                 number of bonds of this atom
!      bond_entry(1:n_bonds)   position k of each bond in the slice (2 .. n)
!      b(:, 1:n_bonds)         the descriptors, in the same order
!    Entries beyond n_bonds are not read by the caller.
!    Local arrays that depend on C can be sized from the argument, e.g.
!    radial(1:n_channels), as radial is sized from readout in routine 4.
  subroutine get_bond_descriptors(rjs, xyz, neighbor_species, n_species, rcut, n_channels, n_bonds, bond_entry, b)

    implicit none

!   Input variables
    real*8, intent(in) :: rjs(:), xyz(:, :), rcut
    integer, intent(in) :: neighbor_species(:), n_species, n_channels
!   Output variables
    integer, intent(out) :: n_bonds, bond_entry(:)
    real*8, intent(out) :: b(:, :)
!   Internal variables
    real*8 :: radial(1:n_channels), cos_jik, P(1:bond_lmax+1), A(n_channels, n_species, bond_lmax+1), norm
    integer :: j, k, jb, l, jch, kch, kt, idx
    
!   YOUR CODE
    n_bonds = 0
    bond_entry = 0
    b = 0.d0
    do j = 2, size(rjs)
        if( rjs(j) < rcut)then
            n_bonds = n_bonds + 1
            bond_entry(n_bonds) = j
        end if
    end do
    do jb = 1, n_bonds
        A = 0.d0
        do k = 1, n_bonds
            if( bond_entry(jb) == bond_entry(k) )cycle
            call radial_basis(rjs(bond_entry(k)), rcut, n_channels, radial)
            cos_jik = dot_product(xyz(:, bond_entry(jb)), xyz(:, bond_entry(k))) / (rjs(bond_entry(jb)) * rjs(bond_entry(k)))
            cos_jik = max(-1.d0, min(1.d0, cos_jik))
            call legendre_polynomials(cos_jik, bond_lmax, P)
            do l = 1, bond_lmax + 1
                A(:, neighbor_species(bond_entry(k)), l) = A(:, neighbor_species(bond_entry(k)), l) + radial(:) * P(l)
            end do
        end do
        call radial_basis(rjs(bond_entry(jb)), rcut, n_channels, radial)
        idx = 0
        do jch = 1, n_channels
            do kch = 1, n_channels
                do kt = 1, n_species
                    do l = 1, bond_lmax+1
                        idx = idx + 1
                        b(idx, jb) = radial(jch) * A(kch, kt, l)
                    end do
                end do
            end do
        end do
        norm = dsqrt(dot_product(b(:, jb), b(:, jb)))
        if( norm > 0.d0)then
            b(:, jb) = b(:, jb) / norm
        end if
    end do
!   END YOUR CODE

  end subroutine
!**************************************************************************




!**************************************************************************
! 9. Geometry of ONE bond: what its scalars are multiplied by.
!
!    f = cosine_cutoff(r, rcut)        (already the squared cosine: smooth at
!                                       the long cutoff; do not square it again)
!
!    u = xyz / r, the UNIT bond vector, sign as stored. Unit vectors are used
!    everywhere in this module, so the bond models must be fitted with them too.
!
!    dipole          g(1:3, 1) = f * u
!    polarisability  g(1:6, 1) = f * (1, 1, 1, 0, 0, 0)
!                    g(1:6, 2) = f * (u u^T - I/3)    Voigt order
!                                                     xx yy zz xy yz zx as in routine 4
!
!    g(1:D, 1:K_b): K_b = 1 for a dipole, 2 for a polarisability.
  subroutine get_bond_geometry(r, xyz, rcut, model_type, g)

    implicit none

!   Input variables
    real*8, intent(in) :: r, xyz(1:3), rcut
    integer, intent(in) :: model_type
!   Output variables
    real*8, intent(out) :: g(:, :)
!   Internal variables
    real*8 :: r_unit(1:3), cut

!   YOUR CODE
    g = 0.d0
    cut = cosine_cutoff(r, rcut)
    r_unit(:) = xyz / r
    select case( model_type )
    case( model_dipole)
        g(:, 1) = cut * r_unit(:)
    case( model_polarisability)
        g(:, 1) = cut * [1.d0, 1.d0, 1.d0, 0.d0, 0.d0, 0.d0]
        g(:, 2) = cut * [r_unit(1)**2 - 1.d0/3.d0, r_unit(2)**2 - 1.d0/3.d0, r_unit(3)**2 - 1.d0/3.d0, &
                        r_unit(1) * r_unit(2), r_unit(2) * r_unit(3), r_unit(1) * r_unit(3)]
    end select
!   END YOUR CODE

  end subroutine
!**************************************************************************




!**************************************************************************
! 10. Bond scalars of one site_bond block: the two-ended kernel.
!
!      t(k, j) = delta**2 * sum_m [ (b_j . Qb_m) * (q_i . Qi_m) * (q_j . Qj_m) ]**zeta * alphas(k, m)
!
!      b(1:n_bond, 1:n_bonds)        bond descriptors of the bonds in this block
!      soap_i(1:n_soap)              SOAP of the centre atom (the same for all bonds)
!      soap_j(1:n_soap, 1:n_bonds)   SOAP of each bond's neighbour atom
!      Qb, Qi, Qj(:, 1:n_sparse)     the three parts of each sparse bond m
!      alphas(1:K_b, 1:n_sparse)
!      t(1:K_b, 1:n_bonds)
!
!     Three dot products MULTIPLIED, then the power: a sparse bond only counts
!     when the bond AND both end atoms resemble it. Like routine 5, this is
!     matrix products with an element-wise step in between. n_bonds can be 0.
  subroutine get_bond_scalars(b, soap_i, soap_j, Qb, Qi, Qj, alphas, delta, zeta, t)

    implicit none

!   Input variables
    real*8, intent(in) :: b(:, :), soap_i(:), soap_j(:, :), Qb(:, :), Qi(:, :), Qj(:, :), alphas(:, :), delta, zeta
!   Output variables
    real*8, intent(out) :: t(:, :)
!   Internal variables
    real*8 :: dot_b, dot_i, dot_j
    integer :: m, j, k

!   YOUR CODE
    t = 0.d0
    do m = 1, size(Qb, 2)
        dot_i = dot_product(soap_i(:), Qi(:, m))
        do j = 1, size(b, 2)
            dot_b = dot_product(b(:, j), Qb(:, m))
            dot_j = dot_product(soap_j(:, j), Qj(:, m))
            t(:, j) = t(:, j) + ((dot_b * dot_i * dot_j) ** nint(zeta)) * alphas(:, m)
        end do
    end do
    t(:, :) = t(:, :) * delta ** 2
!   END YOUR CODE

  end subroutine
!**************************************************************************

!**************************************************************************
! 11. Add the site_bond blocks to the frame total. Called by the main program
!     once per frame and MPI rank, after every soap_turbo block has run.
!
!     The neighbour arrays are this rank's slices, exactly as in routine 4:
!       n_neigh(i)            entries of atom i, the first being the atom itself
!       neighbors_list(k)     atom id of entry k in the SUPERCELL. The atom of
!                             the unit cell it is an image of is
!                               modulo(neighbors_list(k) - 1, n_total_sites) + 1
!       rjs(k), xyz(1:3, k)   distance and vector of entry k
!       neighbor_species(k)   species of entry k; for an atom's first entry this
!                             is the species of the atom itself
!     soap_store(1:n_soap, 1:n_total_sites)   SOAP vector of every atom of the
!                             unit cell, column = atom id (filled by the main program)
!     readout%bond(1:readout%n_bond_blocks)   the blocks (type bond_site_model,
!                             types.f90). All blocks share one rcut.
!     tensor(1:D)             the running frame total: ADD to it
!
!     What has to happen, for each atom i of the slice:
!       - its bonds and their descriptors: routine 8, once per atom, on the
!         atom's own part of the arrays
!       - for each block whose central_species is the species of atom i:
!           . keep the bonds whose neighbour has the block's neighbor_species
!           . collect their descriptors and the SOAP vector of each neighbour
!             (soap_store, through the modulo above); the centre's SOAP vector
!             is the column of atom i itself
!           . their scalars: routine 10, with the block's Qb, Qi, Qj, alphas,
!             delta and zeta
!           . for each kept bond: its geometry g(1:D, 1:K_b) from routine 9,
!             then  tensor = tensor + sum_k g(:, k) * t(k, bond)
!     K_b = D/3 (1 for a dipole, 2 for a polarisability); D = readout%n_dim.
!     The bond descriptor has C**2 * n_species * (bond_lmax + 1) entries, with
!     C = readout%bond_channels: pass that to routine 8 as its n_channels.
!
!     Things to watch: where atom i's entries start in the arrays (a running
!     offset, as k is in routine 4); an atom can have no bond of a block's
!     neighbour species; arrays whose size depends on the atom must be
!     allocated and deallocated inside the loop.
  subroutine add_bond_blocks(n_neigh, neighbors_list, rjs, xyz, neighbor_species, n_total_sites, n_species, &
                             readout, soap_store, tensor)

    implicit none

!   Input variables
    integer, intent(in) :: n_neigh(:), neighbors_list(:), neighbor_species(:), n_total_sites, n_species
    real*8, intent(in) :: rjs(:), xyz(:, :), soap_store(:, :)
    type(tensor_readout), intent(in) :: readout
!   In/out variables
    real*8, intent(inout) :: tensor(:)
!   Internal variables
    integer :: i, ib, m, jb, k, off, n, n_bonds, n_max
    integer, allocatable :: bond_entry(:), keep(:)
    real*8, allocatable :: b(:, :), t(:, :)
    real*8 :: g(1:readout%n_dim, 1:readout%n_dim/3)

!   YOUR CODE
    if( readout%n_bond_blocks == 0 )return
!   Sized once for the atom with the most neighbours, instead of once per atom
    n_max = maxval(n_neigh)
    allocate( bond_entry(1:n_max) )
    allocate( b(1:readout%bond_channels**2 * n_species * (bond_lmax + 1), 1:n_max) )
    allocate( t(1:size(g, 2), 1:n_max) )

    off = 0
    do i = 1, size(n_neigh)
        n = n_neigh(i)
!       Atom i owns entries off+1 .. off+n; entry off+1 is the atom itself
        call get_bond_descriptors(rjs(off+1:off+n), xyz(:, off+1:off+n), neighbor_species(off+1:off+n), n_species, &
                                  readout%bond(1)%rcut, readout%bond_channels, n_bonds, bond_entry, b)
        do ib = 1, readout%n_bond_blocks
            associate( blk => readout%bond(ib) )
            if( blk%central_species /= neighbor_species(off+1) )cycle
!           keep = which of this atom's bonds (1 .. n_bonds) end on the block's neighbour species
            keep = pack([(jb, jb = 1, n_bonds)], neighbor_species(off + bond_entry(1:n_bonds)) == blk%neighbor_species)
            call get_bond_scalars(b(:, keep), &
                                  soap_store(:, modulo(neighbors_list(off+1) - 1, n_total_sites) + 1), &
                                  soap_store(:, modulo(neighbors_list(off + bond_entry(keep)) - 1, n_total_sites) + 1), &
                                  blk%Qb, blk%Qi, blk%Qj, blk%alphas, blk%delta, blk%zeta, t(:, 1:size(keep)))
            do m = 1, size(keep)
                k = off + bond_entry(keep(m))
                call get_bond_geometry(rjs(k), xyz(:, k), blk%rcut, readout%model_type, g)
                tensor = tensor + matmul(g, t(:, m))
            end do
            end associate
        end do
        off = off + n
    end do
!   END YOUR CODE

  end subroutine
!**************************************************************************

end module
