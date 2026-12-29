! STAGED: stand-alone checks for the tensor routines: the kernels in
! tensor_methods.f90, get_readout_sizes (tensor_io.f90) and add_bond_blocks
! (turbogap_tensor.f90). One labelled check per feature.
!
!   make && bin/tensor_test
!
! Each check feeds a routine an input small enough to work out by hand and
! compares with the hand-computed answer. No model files or xyz files needed.
! The Makefile builds any src/<name>.f90 listed in PROGRAMS as a program linked
! against all modules, which is how this file gets access to tensor_methods.

program tensor_test

   use types
   use tensor_methods
   use tensor_io, only: get_readout_sizes
   use turbogap_tensor, only: add_bond_blocks

   implicit none

   type(tensor_readout) :: readout
   real*8 :: radial(1:3), tensor(1:3), expected(1:6)
   real*8 :: soap(1:2, 1:1), Qs(1:2, 1:2), alphas(1:2, 1:2), site_scalars(1:1, 1:2), v_small(1:3, 1:2, 1:1)
   real*8, allocatable :: v(:, :, :)
!  One atom of species 1 with one neighbour of species 2 at distance 2 along +x.
!  The first entry of the list is the atom itself, as TurboGAP stores it.
   integer :: n_neigh(1:1) = [2], neighbor_species(1:2) = [1, 2]
   real*8 :: rjs(1:2) = [0.d0, 2.d0]
   real*8 :: xyz(1:3, 1:2) = reshape([0.d0, 0.d0, 0.d0, 2.d0, 0.d0, 0.d0], [3, 2])
   integer :: n_failed = 0
!  Bond model: one atom of species 1 with two neighbours of species 2, both at
!  distance 2: one along +x and one along +y (so the angle between them is 90).
   integer :: nb_species(1:3) = [1, 2, 2], n_bonds, bond_entry(1:3)
   real*8 :: nb_rjs(1:3) = [0.d0, 2.d0, 2.d0]
   real*8 :: nb_xyz(1:3, 1:3) = reshape([0.d0, 0.d0, 0.d0, 2.d0, 0.d0, 0.d0, 0.d0, 2.d0, 0.d0], [3, 3])
   real*8 :: legendre(1:3), b(1:96, 1:3), norm, g1(1:3, 1:1), g2(1:6, 1:2)
   real*8 :: bb(1:2, 1:1), qi(1:2), qj(1:2, 1:1), Qb(1:2, 1:2), Qi2(1:2, 1:2), Qj2(1:2, 1:2), t(1:2, 1:1)
   integer :: nb_n_neigh(1:1) = [3], nb_list(1:3) = [1, 2, 3]
   real*8 :: soap_store(1:2, 1:3)
!  For the checks added after the first eleven (their comments give the inputs)
   real*8 :: radial1(1:1), radial2(1:2), pi, cut1, x1, s2, b_ref(1:96, 1:3), b6(1:6, 1:3), b_far(1:6, 1:2)
   real*8 :: v2(1:3, 1:4, 1:2), v7(1:6, 1:7, 1:1), tensor6(1:6), soap_store4(1:2, 1:4), t0(1:2, 1:0)
   real*8 :: kernel_ref(1:2, 1:2), soap0(1:2, 1:0), scalars0(1:0, 1:2), b_xz(1:96, 1:4)
   real*8, allocatable :: kernel(:, :)
   integer :: bond_entry4(1:4), atoms0(1:0)

   write (*, *) "Checks for tensor_methods.f90 (r = 2, rcut = 4 throughout)"
   write (*, *)

! 1. Sizes ---------------------------------------------------------------------
   readout%model_type = model_dipole
   readout%n_channels = 10
   readout%cross_channels = 0
   call get_readout_sizes(readout, 2)
   call check_int("1. sizes, dipole C=10 T=2: D", readout%n_dim, 3)
   call check_int("1. sizes, dipole C=10 T=2: K", readout%n_columns, 20)
   readout%model_type = model_polarisability
   readout%cross_channels = 4
   call get_readout_sizes(readout, 2)
   call check_int("1. sizes, pol C=10 C_x=4 T=2: D", readout%n_dim, 6)
   call check_int("1. sizes, pol C=10 C_x=4 T=2: K1", readout%n_cross, 8)
   call check_int("1. sizes, pol C=10 C_x=4 T=2: K", readout%n_columns, 76)

! 2. Cutoff --------------------------------------------------------------------
   call check_real("2. cutoff at r = 0", [cosine_cutoff(0.d0, 4.d0)], [1.d0])
! cosine_cutoff returns the SQUARED cosine: (0.5)**2 at half the cutoff
   call check_real("2. cutoff at r = rcut/2", [cosine_cutoff(2.d0, 4.d0)], [0.25d0])
   call check_real("2. cutoff at r = rcut", [cosine_cutoff(4.d0, 4.d0)], [0.d0])

! 3. Radial basis --------------------------------------------------------------
! x = 2*(0.5 - 1)**2 - 1 = -0.5, so T_0, T_1, T_2 = 1, -0.5, -0.5; the cutoff
! function returns 0.25 (squared cosine)
   call radial_basis(2.d0, 4.d0, 3, radial)
   call check_real("3. radial basis, 3 channels", radial, [0.25d0, -0.125d0, -0.125d0])

! 4. Geometry, dipole ----------------------------------------------------------
! C = 2, T = 2, so K = 4. The neighbour is species 2: only columns 2 and 4 are
! filled, with R_1 = 0.25 and R_2 = -0.125 times the unit vector (1, 0, 0).
   readout%model_type = model_dipole
   readout%rcut = 4.d0
   readout%n_channels = 2
   readout%cross_channels = 0
   call get_readout_sizes(readout, 2)
   if (readout%n_dim == 3 .and. readout%n_columns == 4) then
      allocate (v(1:3, 1:4, 1:1))
      call get_readout_geometry(n_neigh, rjs, xyz, neighbor_species, 2, readout%model_type, readout%rcut, &
                                readout%n_channels, readout%cross_channels, v)
      call check_real("4. dipole geometry, column 1 (empty)", v(:, 1, 1), [0.d0, 0.d0, 0.d0])
      call check_real("4. dipole geometry, column 2", v(:, 2, 1), [0.25d0, 0.d0, 0.d0])
      call check_real("4. dipole geometry, column 3 (empty)", v(:, 3, 1), [0.d0, 0.d0, 0.d0])
      call check_real("4. dipole geometry, column 4", v(:, 4, 1), [-0.125d0, 0.d0, 0.d0])
      deallocate (v)
   else
      call skipped("4. dipole geometry (needs check 1 to pass first)")
   end if

! 4. Geometry, polarisability --------------------------------------------------
! C = 2, C_x = 1, T = 2: K = 8 bond columns + 3 cross columns = 11.
! Voigt order xx yy zz xy yz zx; the unit vector is (1, 0, 0).
   readout%model_type = model_polarisability
   readout%cross_channels = 1
   call get_readout_sizes(readout, 2)
   if (readout%n_dim == 6 .and. readout%n_columns == 11) then
      allocate (v(1:6, 1:11, 1:1))
      call get_readout_geometry(n_neigh, rjs, xyz, neighbor_species, 2, readout%model_type, readout%rcut, &
                                readout%n_channels, readout%cross_channels, v)
!   isotropic group: R * (1,1,1,0,0,0)
      expected = [1.d0, 1.d0, 1.d0, 0.d0, 0.d0, 0.d0]
      call check_real("4. pol geometry, isotropic n=1 (column 2)", v(:, 2, 1), 0.25d0*expected)
      call check_real("4. pol geometry, isotropic n=2 (column 4)", v(:, 4, 1), -0.125d0*expected)
!   traceless group: R * (u u^T - I/3)
      expected = [2.d0/3.d0, -1.d0/3.d0, -1.d0/3.d0, 0.d0, 0.d0, 0.d0]
      call check_real("4. pol geometry, traceless n=1 (column 6)", v(:, 6, 1), 0.25d0*expected)
      call check_real("4. pol geometry, traceless n=2 (column 8)", v(:, 8, 1), -0.125d0*expected)
!   cross group: slots are k1 = 1 (species 1, empty) and k1 = 2, v = (0.25, 0, 0).
!   Pairs (1,1), (1,2), (2,2) -> columns 9, 10, 11; only (2,2) is non-zero.
      call check_real("4. pol geometry, cross (1,1) (column 9)", v(:, 9, 1), 0.d0*expected)
      call check_real("4. pol geometry, cross (1,2) (column 10)", v(:, 10, 1), 0.d0*expected)
      call check_real("4. pol geometry, cross (2,2) (column 11)", v(:, 11, 1), 0.0625d0*expected)
      call check_real("4. pol geometry, all species-1 bond columns empty", &
                      [maxval(dabs(v(:, 1:7:2, 1)))], [0.d0])
      deallocate (v)
   else
      call skipped("4. polarisability geometry (needs check 1 to pass first)")
   end if

! 5. Site scalars --------------------------------------------------------------
! One atom with descriptor (1, 0); sparse points (1, 0) and (0, 1), so the
! kernel row is (1, 0). delta = 2, zeta = 2: s = 4 * (first column of alphas).
   soap(:, 1) = [1.d0, 0.d0]
   Qs(:, 1) = [1.d0, 0.d0]
   Qs(:, 2) = [0.d0, 1.d0]
   alphas(:, 1) = [1.d0, 2.d0]
   alphas(:, 2) = [3.d0, 4.d0]
   call get_site_scalars(soap, Qs, alphas, 2.d0, 2.d0, site_scalars)
   call check_real("5. site scalars", site_scalars(1, :), [4.d0, 8.d0])

! 6. Contraction ---------------------------------------------------------------
! tensor = 4 * (1,0,0) + 8 * (0,1,0), added to a total that starts at (1,1,1).
   site_scalars(1, :) = [4.d0, 8.d0]
   v_small(:, 1, 1) = [1.d0, 0.d0, 0.d0]
   v_small(:, 2, 1) = [0.d0, 1.d0, 0.d0]
   tensor = 1.d0
   call contract_readout(site_scalars, v_small, tensor)
   call check_real("6. contraction (adds to the running total)", tensor, [5.d0, 9.d0, 1.d0])

! 7. Legendre polynomials ------------------------------------------------------
! P_0, P_1, P_2 at x = 0.5:  1, 0.5, (3*0.25 - 1)/2 = -0.125
   call legendre_polynomials(0.5d0, 2, legendre)
   call check_real("7. Legendre P_0..P_2 at x = 0.5", legendre, [1.d0, 0.5d0, -0.125d0])

! 8. Bond descriptors ----------------------------------------------------------
! C = 4, T = 2, L = 2: 4*4*2*3 = 96 entries per bond. Both bonds have r = 2, so
! R = 0.25 * (T_0..T_3 at x = -0.5) = (0.25, -0.125, -0.125, 0.25). Each bond has
! ONE other bond, of species 2, at 90 degrees: P_0, P_1, P_2 = 1, 0, -0.5.
! Before normalising, entry (a, c, t=2, l) = R_a * R_c * P_l and the t = 1
! entries are zero. Normalising removes the overall factor, so the expected
! numbers below are written with R/0.5: squared length 0.625 * 0.625 * 1.25.
   call get_bond_descriptors(nb_rjs, nb_xyz, nb_species, 2, 4.d0, 4, n_bonds, bond_entry, b)
   call check_int("8. bond descriptors: number of bonds", n_bonds, 2)
   call check_int("8. bond descriptors: first bond is list entry", bond_entry(1), 2)
   call check_int("8. bond descriptors: second bond is list entry", bond_entry(2), 3)
   norm = dsqrt(0.48828125d0)
!   index = (a-1)*24 + ((c-1)*2 + (t-1))*3 + l + 1
   call check_real("8. bond descriptors: species-1 slot is empty (a=1,c=1,t=1)", b(1:3, 1), [0.d0, 0.d0, 0.d0])
   call check_real("8. bond descriptors: a=1,c=1,t=2, l=0..2 (entries 4-6)", b(4:6, 1), [0.25d0, 0.d0, -0.125d0]/norm)
   call check_real("8. bond descriptors: a=2,c=4,t=2, l=0..2 (entries 46-48)", b(46:48, 1), &
                   [-0.125d0, 0.d0, 0.0625d0]/norm)
   call check_real("8. bond descriptors: unit length", [sum(b(:, 1)**2), sum(b(:, 2)**2)], [1.d0, 1.d0])
   call check_real("8. bond descriptors: the two bonds are equivalent", b(:, 2), b(:, 1))

! 9. Bond geometry -------------------------------------------------------------
! r = 2 along +x, rcut = 4: the cutoff function returns 0.25.
   call get_bond_geometry(2.d0, [2.d0, 0.d0, 0.d0], 4.d0, model_dipole, g1)
   call check_real("9. bond geometry, dipole (unit vector)", g1(:, 1), [0.25d0, 0.d0, 0.d0])
   call get_bond_geometry(2.d0, [2.d0, 0.d0, 0.d0], 4.d0, model_polarisability, g2)
   call check_real("9. bond geometry, pol isotropic", g2(:, 1), 0.25d0*[1.d0, 1.d0, 1.d0, 0.d0, 0.d0, 0.d0])
   call check_real("9. bond geometry, pol traceless", g2(:, 2), &
                   0.25d0*[2.d0/3.d0, -1.d0/3.d0, -1.d0/3.d0, 0.d0, 0.d0, 0.d0])

! 10. Bond scalars -------------------------------------------------------------
! One bond: b = (1, 0), centre SOAP (1, 0), neighbour SOAP (0.6, 0.8).
! Sparse bond 1 = ((1,0), (1,0), (1,0)): product 1 * 1 * 0.6 = 0.6.
! Sparse bond 2 = ((1,0), (0,1), (1,0)): the CENTRE does not match, product 0.
! delta = 2, zeta = 2: t = 4 * 0.36 * (first column of alphas) = (1.44, 2.88).
   bb(:, 1) = [1.d0, 0.d0]
   qi = [1.d0, 0.d0]
   qj(:, 1) = [0.6d0, 0.8d0]
   Qb(:, 1) = [1.d0, 0.d0]
   Qb(:, 2) = [1.d0, 0.d0]
   Qi2(:, 1) = [1.d0, 0.d0]
   Qi2(:, 2) = [0.d0, 1.d0]
   Qj2(:, 1) = [1.d0, 0.d0]
   Qj2(:, 2) = [1.d0, 0.d0]
   alphas(:, 1) = [1.d0, 2.d0]
   alphas(:, 2) = [3.d0, 4.d0]
! The routine takes the two SOAP dot products ready-made (routine 11 computes
! them once per frame): centre (1, 0), neighbour (0.6, 0.6).
   call get_bond_scalars(bb, matmul(transpose(Qi2), qi), matmul(transpose(Qj2), qj), Qb, alphas, 2.d0, 2.d0, t)
   call check_real("10. bond scalars (two-ended kernel)", t(:, 1), [1.44d0, 2.88d0])

! 11. Bond blocks, whole ---------------------------------------------------------
! The atom of check 8 again, as a dipole model with ONE block: centre species 1,
! neighbour species 2, one sparse bond that is exactly the bonds of this atom
! (their descriptor from routine 8, centre SOAP (1,0), neighbour SOAP (0,1)).
! Both bonds then have kernel 1, so t = delta**2 * alpha = 2 for each, and
! tensor = 2 * 0.25 * ( (1,0,0) + (0,1,0) ) = (0.5, 0.5, 0), added to (1, 1, 1).
! (unit bond vectors: both bonds have length 2, which does not enter)
   readout%model_type = model_dipole
   readout%n_dim = 3
   readout%n_bond_blocks = 1
   readout%bond_channels = 4
   allocate (readout%bond(1:1))
   readout%bond(1)%central_species = 1
   readout%bond(1)%neighbor_species = 2
   readout%bond(1)%n_sparse = 1
   readout%bond(1)%n_columns = 1
   readout%bond(1)%rcut = 4.d0
   readout%bond(1)%delta = 1.d0
   readout%bond(1)%zeta = 2.d0
   allocate (readout%bond(1)%Qb(1:96, 1:1), readout%bond(1)%Qi(1:2, 1:1), readout%bond(1)%Qj(1:2, 1:1), &
             readout%bond(1)%alphas(1:1, 1:1))
   call get_bond_descriptors(nb_rjs, nb_xyz, nb_species, 2, 4.d0, 4, n_bonds, bond_entry, b)
   readout%bond(1)%Qb(:, 1) = b(:, 1)
   readout%bond(1)%Qi(:, 1) = [1.d0, 0.d0]
   readout%bond(1)%Qj(:, 1) = [0.d0, 1.d0]
   readout%bond(1)%alphas(1, 1) = 2.d0
   soap_store(:, 1) = [1.d0, 0.d0]
   soap_store(:, 2) = [0.d0, 1.d0]
   soap_store(:, 3) = [0.d0, 1.d0]
   tensor = 1.d0
   call add_bond_blocks(nb_n_neigh, nb_list, nb_rjs, nb_xyz, nb_species, 3, 2, readout, soap_store, tensor)
   call check_real("11. bond blocks, whole (needs 8, 9 and 10)", tensor, [1.5d0, 1.5d0, 1.d0])

!==============================================================================
! One check per feature not covered above. Same conventions: r = 2 and
! rcut = 4 unless stated, so the cutoff function is 0.25 and the radial basis
! (C = 4) is 0.25 * (1, -0.5, -0.5, 1).
!==============================================================================

! 3. Radial basis, 1 and 2 channels: the recursion starts at n = 3, so these
! two take their own branches
   call radial_basis(2.d0, 4.d0, 1, radial1)
   call check_real("3. radial basis, 1 channel", radial1, [0.25d0])
   call radial_basis(2.d0, 4.d0, 2, radial2)
   call check_real("3. radial basis, 2 channels", radial2, [0.25d0, -0.125d0])
! r = 1: x = 2*(1/4 - 1)**2 - 1 = 0.125, so T_0..T_2 = 1, 0.125, 2*0.125**2 - 1;
! the cutoff function is ((1 + cos(pi/4))/2)**2
   pi = dacos(-1.d0)
   cut1 = (0.5d0*(1.d0 + dcos(pi/4.d0)))**2
   x1 = 0.125d0
   call radial_basis(1.d0, 4.d0, 3, radial)
   call check_real("3. radial basis, r = rcut/4", radial, cut1*[1.d0, x1, 2.d0*x1**2 - 1.d0])

! 4. Geometry: a neighbour beyond the readout cutoff adds nothing. The atom of
! check 4 with a second neighbour, species 1, at r = 5 along +y (outside
! rcut = 4, where the cutoff function would still give 0.02, not 0). Columns
! must be those of check 4: species-1 columns 1 and 3 stay empty.
   v2 = 9.d0
   call get_readout_geometry([3], [0.d0, 2.d0, 5.d0], &
                             reshape([0.d0, 0.d0, 0.d0, 2.d0, 0.d0, 0.d0, 0.d0, 5.d0, 0.d0], [3, 3]), [1, 2, 1], 2, &
                             model_dipole, 4.d0, 2, 0, v2(:, :, 1:1))
   call check_real("4. dipole geometry, neighbour beyond rcut skipped", &
                   reshape(v2(:, :, 1), [12]), [0.d0, 0.d0, 0.d0, 0.25d0, 0.d0, 0.d0, 0.d0, 0.d0, 0.d0, -0.125d0, 0.d0, 0.d0])

! 4. Geometry: two atoms in one slice. Atom 1 is the atom of check 4; atom 2 is
! species 2 with one species-1 neighbour at r = 2 along -z. The list index
! runs on across atoms: atom 2's entries are 3 and 4. Atom 2 fills columns 1
! and 3 (neighbour species 1) with 0.25 and -0.125 times (0, 0, -1).
   v2 = 9.d0
   call get_readout_geometry([2, 2], [0.d0, 2.d0, 0.d0, 2.d0], &
                             reshape([0.d0, 0.d0, 0.d0, 2.d0, 0.d0, 0.d0, 0.d0, 0.d0, 0.d0, 0.d0, 0.d0, -2.d0], [3, 4]), &
                             [1, 2, 2, 1], 2, model_dipole, 4.d0, 2, 0, v2)
   call check_real("4. dipole geometry, two atoms: atom 1 as in check 4", reshape(v2(:, :, 1), [12]), &
                   [0.d0, 0.d0, 0.d0, 0.25d0, 0.d0, 0.d0, 0.d0, 0.d0, 0.d0, -0.125d0, 0.d0, 0.d0])
   call check_real("4. dipole geometry, two atoms: atom 2", reshape(v2(:, :, 2), [12]), &
                   [0.d0, 0.d0, -0.25d0, 0.d0, 0.d0, 0.d0, 0.d0, 0.d0, 0.125d0, 0.d0, 0.d0, 0.d0])

! 4. Geometry, polarisability cross group with BOTH slots filled. One atom with
! a species-1 neighbour along +x and a species-2 neighbour along +y, both at
! r = 2. C = 1, C_x = 1, T = 2: K = 2*1*2 + 2*3/2 = 7, cross columns 5, 6, 7.
! Cross vectors a1 = 0.25*(1,0,0), a2 = 0.25*(0,1,0).
!   (1,1): a1 a1^T - |a1|**2/3   = 0.0625*(2/3, -1/3, -1/3, 0, 0, 0)
!   (1,2): sym(a1 a2^T), trace 0 = (0, 0, 0, 0.5*0.0625, 0, 0)
!   (2,2): a2 a2^T - |a2|**2/3   = 0.0625*(-1/3, 2/3, -1/3, 0, 0, 0)
   call get_readout_geometry([3], [0.d0, 2.d0, 2.d0], &
                             reshape([0.d0, 0.d0, 0.d0, 2.d0, 0.d0, 0.d0, 0.d0, 2.d0, 0.d0], [3, 3]), [1, 1, 2], 2, &
                             model_polarisability, 4.d0, 1, 1, v7)
   call check_real("4. pol geometry, cross (1,1), both slots filled", v7(:, 5, 1), &
                   0.0625d0*[2.d0/3.d0, -1.d0/3.d0, -1.d0/3.d0, 0.d0, 0.d0, 0.d0])
   call check_real("4. pol geometry, cross (1,2), off-diagonal pair", v7(:, 6, 1), &
                   [0.d0, 0.d0, 0.d0, 0.03125d0, 0.d0, 0.d0])
   call check_real("4. pol geometry, cross (2,2), both slots filled", v7(:, 7, 1), &
                   0.0625d0*[-1.d0/3.d0, 2.d0/3.d0, -1.d0/3.d0, 0.d0, 0.d0, 0.d0])
!   bond columns: isotropic group in 1 (species 1) and 2 (species 2); traceless
!   group in 3 (u = x) and 4 (u = y)
   call check_real("4. pol geometry, two species: isotropic columns", [v7(:, 1, 1), v7(:, 2, 1)], &
                   0.25d0*[1.d0, 1.d0, 1.d0, 0.d0, 0.d0, 0.d0, 1.d0, 1.d0, 1.d0, 0.d0, 0.d0, 0.d0])
   call check_real("4. pol geometry, two species: traceless columns", [v7(:, 3, 1), v7(:, 4, 1)], &
                   0.25d0*[2.d0/3.d0, -1.d0/3.d0, -1.d0/3.d0, 0.d0, 0.d0, 0.d0, &
                           -1.d0/3.d0, 2.d0/3.d0, -1.d0/3.d0, 0.d0, 0.d0, 0.d0])

! 5. Site scalars of a chunk with no atom of the block's species: no dgemm, no
! output, no crash
   call get_site_scalars(soap0, Qs, alphas, 2.d0, 2.d0, scalars0)
   call check_int("5. site scalars, zero atoms (returns)", size(scalars0), 0)

! 8. Bond descriptors, an atom with a single bond: no other bond, so the
! descriptor is a column of zeros
   b = 9.d0
   call get_bond_descriptors([0.d0, 2.d0], reshape([0.d0, 0.d0, 0.d0, 2.d0, 0.d0, 0.d0], [3, 2]), [1, 2], 2, 4.d0, 4, &
                             n_bonds, bond_entry, b)
   call check_int("8. bond descriptors, single bond: number of bonds", n_bonds, 1)
   call check_real("8. bond descriptors, single bond: column of zeros", [maxval(dabs(b(:, 1)))], [0.d0])

! 8. Bond descriptors, a neighbour beyond the bond cutoff: the atom of check 8
! with a third neighbour, species 1, at r = 5 along +z. Not a bond: two bonds,
! with the descriptors of check 8.
   call get_bond_descriptors(nb_rjs, nb_xyz, nb_species, 2, 4.d0, 4, n_bonds, bond_entry, b_ref)
   b = 9.d0
   call get_bond_descriptors([0.d0, 2.d0, 2.d0, 5.d0], &
                             reshape([0.d0, 0.d0, 0.d0, 2.d0, 0.d0, 0.d0, 0.d0, 2.d0, 0.d0, 0.d0, 0.d0, 5.d0], [3, 4]), &
                             [1, 2, 2, 1], 2, 4.d0, 4, n_bonds, bond_entry4, b)
   call check_int("8. bond descriptors, neighbour beyond rcut: number of bonds", n_bonds, 2)
   call check_int("8. bond descriptors, neighbour beyond rcut: bonds are entries 2, 3", &
                  bond_entry4(1)*10 + bond_entry4(2), 23)
   call check_real("8. bond descriptors, neighbour beyond rcut: as check 8", [b(:, 1), b(:, 2)], [b_ref(:, 1), b_ref(:, 2)])

! 8. Bond descriptors, other bonds of both species, at two angles. C = 1, so
! R = 0.25 for every bond and the descriptor has T*(L+1) = 6 entries: (t=1,
! l=0..2) then (t=2, l=0..2). Bonds: species 2 along +x, species 2 along +y,
! species 1 along (1,1,0)/sqrt(2). With s = 1/sqrt(2):
!   P(90 deg) = (1, 0, -0.5)    P(45 deg) = (1, s, 0.25)
!   bond x: t=1 gets the diagonal bond, t=2 the y bond
!           -> (1, s, 0.25, 1, 0, -0.5) / sqrt(2.8125); bond y the same
!   bond on the diagonal: both others are species 2 at 45 deg
!           -> (0, 0, 0, 2, 2s, 0.5) / sqrt(6.25)
   s2 = 1.d0/dsqrt(2.d0)
   call get_bond_descriptors([0.d0, 2.d0, 2.d0, 2.d0], &
                             reshape([0.d0, 0.d0, 0.d0, 2.d0, 0.d0, 0.d0, 0.d0, 2.d0, 0.d0, 2.d0*s2, 2.d0*s2, 0.d0], [3, 4]), &
                             [1, 2, 2, 1], 2, 4.d0, 1, n_bonds, bond_entry4, b6)
   call check_real("8. bond descriptors, two species: bond along x", b6(:, 1), &
                   [1.d0, s2, 0.25d0, 1.d0, 0.d0, -0.5d0]/dsqrt(2.8125d0))
   call check_real("8. bond descriptors, two species: bond along y", b6(:, 2), b6(:, 1))
   call check_real("8. bond descriptors, two species: bond on the diagonal", b6(:, 3), &
                   [0.d0, 0.d0, 0.d0, 2.d0, 2.d0*s2, 0.5d0]/dsqrt(6.25d0))

! 8. Bond descriptors, the direct-sum path. Bond 1 at r = 2 along +x; bond 2 at
! r = 3.99, 60 degrees away, where the radial basis is about 2e-10. For bond 1
! the moments then hold 0.25 + 2e-10, and taking bond 1's own 0.25 back out
! keeps only about 7 digits of the 2e-10: the routine must sum over the other
! bonds directly. (At 60 degrees the three Legendre orders lose DIFFERENT
! digits; at 90 they lose the same fraction, which normalising would hide.)
! C = 1, both species 2: normalising removes R, so both descriptors are
! (0, 0, 0, P_0, P_1, P_2) at cos = 0.5: (0, 0, 0, 1, 0.5, -0.125) / 1.125.
   call get_bond_descriptors([0.d0, 2.d0, 3.99d0], &
                             reshape([0.d0, 0.d0, 0.d0, 2.d0, 0.d0, 0.d0, 0.5d0*3.99d0, 0.5d0*dsqrt(3.d0)*3.99d0, 0.d0], &
                                     [3, 3]), [1, 2, 2], 2, 4.d0, 1, n_bonds, bond_entry, b_far)
   call check_real("8. bond descriptors, other bond at the cutoff (direct sum)", b_far(:, 1), &
                   [0.d0, 0.d0, 0.d0, 1.d0, 0.5d0, -0.125d0]/1.125d0)
   call check_real("8. bond descriptors, the bond at the cutoff itself", b_far(:, 2), &
                   [0.d0, 0.d0, 0.d0, 1.d0, 0.5d0, -0.125d0]/1.125d0)

! 10a. SOAP kernels: atoms 3 and 1 of a store with columns (1,0), (0,1),
! (0.6,0.8), against sparse points (1,0) and (0,1). Column a of the kernel is
! the SOAP vector of the a-th atom asked for, in the order asked.
   soap_store(:, 1) = [1.d0, 0.d0]
   soap_store(:, 2) = [0.d0, 1.d0]
   soap_store(:, 3) = [0.6d0, 0.8d0]
   kernel_ref = reshape([0.6d0, 0.8d0, 1.d0, 0.d0], [2, 2])
   call get_soap_kernels(soap_store, [3, 1], Qs, kernel)
   call check_real("10a. SOAP kernels, atoms 3 and 1", reshape(kernel, [4]), reshape(kernel_ref, [4]))
   call get_soap_kernels(soap_store, atoms0, Qs, kernel)
   call check_int("10a. SOAP kernels, zero atoms: no columns", size(kernel, 2), 0)

! 10. Bond scalars of a block with no bond on this atom: no dgemm, no crash
   call get_bond_scalars(bb(:, 1:0), qi, qj(:, 1:0), Qb, alphas, 2.d0, 2.d0, t0)
   call check_int("10. bond scalars, zero bonds (returns)", size(t0), 0)

! 11. Bond blocks, polarisability: the model of check 11 with two scalars per
! bond, alphas (2, 3). Both bonds have kernel 1, so t = (2, 3) for each, and
!   bond x: 0.25*(2*(1,1,1,0,0,0) + 3*(2/3,-1/3,-1/3,0,0,0)) = (1, 0.25, 0.25, 0, 0, 0)
!   bond y: 0.25*(2*(1,1,1,0,0,0) + 3*(-1/3,2/3,-1/3,0,0,0)) = (0.25, 1, 0.25, 0, 0, 0)
   readout%model_type = model_polarisability
   readout%n_dim = 6
   readout%bond(1)%n_columns = 2
   deallocate (readout%bond(1)%alphas)
   allocate (readout%bond(1)%alphas(1:2, 1:1))
   readout%bond(1)%alphas(:, 1) = [2.d0, 3.d0]
   soap_store(:, 1) = [1.d0, 0.d0]
   soap_store(:, 2) = [0.d0, 1.d0]
   soap_store(:, 3) = [0.d0, 1.d0]
   tensor6 = 0.d0
   call add_bond_blocks(nb_n_neigh, nb_list, nb_rjs, nb_xyz, nb_species, 3, 2, readout, soap_store, tensor6)
   call check_real("11. bond blocks, polarisability", tensor6, [1.25d0, 1.25d0, 0.5d0, 0.d0, 0.d0, 0.d0])

! 11. Bond blocks: two blocks, bonds sorted by neighbour species, a periodic
! image, and an atom with no block. Unit cell of 4 atoms: 1 and 2 species 1,
! 3 and 4 species 2; SOAP vectors (1,0) for species 1 and (0,1) for species 2.
! This rank owns two atoms:
!   atom 1: bonds at r = 2 to atom 3 (+x), atom 4 (+y), and an IMAGE of atom 2
!           (+z), listed as supercell id 6 = 2 + 4. (Not an image of the last
!           atom, whose id a wrong fold such as min(id, 4) would also give.)
!   atom 3: species 2, one bond to atom 1 (-x). No block has centre species 2:
!           it must add nothing
! Block 1, centre 1 / neighbour 2: sparse bond = descriptor of the x bond (the
! y bond's is the same), Qi = (1,0), Qj = (0,1), alpha 2 -> t = 2 per bond.
! Block 2, centre 1 / neighbour 1: sparse bond = descriptor of the z bond,
! Qi = Qj = (1,0), alpha 4 -> t = 4. delta = 1, zeta = 2 for both.
! Total: 2*0.25*((1,0,0) + (0,1,0)) + 4*0.25*(0,0,1) = (0.5, 0.5, 1). A block
! that took a bond of the other neighbour species, or a wrong image fold,
! would change it.
   call get_bond_descriptors([0.d0, 2.d0, 2.d0, 2.d0], &
                             reshape([0.d0, 0.d0, 0.d0, 2.d0, 0.d0, 0.d0, 0.d0, 2.d0, 0.d0, 0.d0, 0.d0, 2.d0], [3, 4]), &
                             [1, 2, 2, 1], 2, 4.d0, 4, n_bonds, bond_entry4, b_xz)
   deallocate (readout%bond)
   allocate (readout%bond(1:2))
   readout%model_type = model_dipole
   readout%n_dim = 3
   readout%n_bond_blocks = 2
   readout%bond_channels = 4
   readout%bond(:)%central_species = 1
   readout%bond(1)%neighbor_species = 2
   readout%bond(2)%neighbor_species = 1
   readout%bond(:)%n_sparse = 1
   readout%bond(:)%n_columns = 1
   readout%bond(:)%rcut = 4.d0
   readout%bond(:)%delta = 1.d0
   readout%bond(:)%zeta = 2.d0
   allocate (readout%bond(1)%Qb(1:96, 1:1), readout%bond(1)%Qi(1:2, 1:1), readout%bond(1)%Qj(1:2, 1:1), &
             readout%bond(1)%alphas(1:1, 1:1), readout%bond(2)%Qb(1:96, 1:1), readout%bond(2)%Qi(1:2, 1:1), &
             readout%bond(2)%Qj(1:2, 1:1), readout%bond(2)%alphas(1:1, 1:1))
   readout%bond(1)%Qb(:, 1) = b_xz(:, 1)
   readout%bond(1)%Qi(:, 1) = [1.d0, 0.d0]
   readout%bond(1)%Qj(:, 1) = [0.d0, 1.d0]
   readout%bond(1)%alphas(1, 1) = 2.d0
   readout%bond(2)%Qb(:, 1) = b_xz(:, 3)
   readout%bond(2)%Qi(:, 1) = [1.d0, 0.d0]
   readout%bond(2)%Qj(:, 1) = [1.d0, 0.d0]
   readout%bond(2)%alphas(1, 1) = 4.d0
   soap_store4(:, 1) = [1.d0, 0.d0]
   soap_store4(:, 2) = [1.d0, 0.d0]
   soap_store4(:, 3) = [0.d0, 1.d0]
   soap_store4(:, 4) = [0.d0, 1.d0]
   tensor = 0.d0
   call add_bond_blocks([4, 2], [1, 3, 4, 6, 3, 1], [0.d0, 2.d0, 2.d0, 2.d0, 0.d0, 2.d0], &
                        reshape([0.d0, 0.d0, 0.d0, 2.d0, 0.d0, 0.d0, 0.d0, 2.d0, 0.d0, 0.d0, 0.d0, 2.d0, &
                                 0.d0, 0.d0, 0.d0, -2.d0, 0.d0, 0.d0], [3, 6]), &
                        [1, 2, 2, 1, 2, 1], 4, 2, readout, soap_store4, tensor)
   call check_real("11. bond blocks, two blocks, image, atom with no block", tensor, [0.5d0, 0.5d0, 1.d0])

   write (*, *)
   if (n_failed == 0) then
      write (*, *) "All checks passed."
   else
      write (*, '(1X,I0,A)') n_failed, " check(s) not passing yet."
!     Non-zero exit, so that a script or CI step running this sees the failure
      error stop 1
   end if

contains

   subroutine check_int(label, got, want)
      character(len=*), intent(in) :: label
      integer, intent(in) :: got, want
      if (got == want) then
         write (*, '(1X,A,2X,A)') "PASS", label
      else
         write (*, '(1X,A,2X,A,A,I0,A,I0)') "FAIL", label, ": got ", got, ", expected ", want
         n_failed = n_failed + 1
      end if
   end subroutine

   subroutine check_real(label, got, want)
      character(len=*), intent(in) :: label
      real*8, intent(in) :: got(:), want(:)
      if (maxval(dabs(got - want)) < 1.d-12) then
         write (*, '(1X,A,2X,A)') "PASS", label
      else
         write (*, '(1X,A,2X,A)') "FAIL", label
         write (*, '(9X,A,*(F10.6))') "got     ", got
         write (*, '(9X,A,*(F10.6))') "expected", want
         n_failed = n_failed + 1
      end if
   end subroutine

   subroutine skipped(label)
      character(len=*), intent(in) :: label
      write (*, '(1X,A,2X,A)') "SKIP", label
      n_failed = n_failed + 1
   end subroutine

end program
