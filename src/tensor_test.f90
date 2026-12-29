! STAGED: stand-alone checks for the routines in tensor_methods.f90.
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

   write (*, *)
   if (n_failed == 0) then
      write (*, *) "All checks passed."
   else
      write (*, '(1X,I0,A)') n_failed, " check(s) not passing yet."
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
