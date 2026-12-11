! Driver for dipole/polarisability ("tensor") models.
!
! A tensor model runs ALONGSIDE the energy code path, not through it: the main
! program calls tensor_setup once and evaluate_tensor once per frame, and
! evaluate (turbogap_evaluate.f90) is never entered. This module holds only the
! plumbing: what is sent between MPI ranks, the loop over soap_turbo blocks and
! chunks of atoms, and the output. The maths is in tensor_methods.f90.
!
! Not supported, and refused in tensor_setup: MD and MC, domain decomposition
! (dd_type other than none), the GPU build, and a model file that also holds a
! soap_turbo dipole block of the energy code path (is_dipole_model).
module turbogap_tensor

   use kinds, only: dp
   use types, only: input_parameters, tensor_readout, model_energy, model_polarisability
   use turbogap_comm, only: comm_t, comm_bcast, comm_sum_all
   use turbogap_structure, only: state_t
   use turbogap_domain, only: domain_t, neighbors_t
   use turbogap_setup, only: model_t
   use turbogap_loop, only: loop_t
   use turbogap_md, only: dynamics_t
   use neighbors, only: get_number_of_atom_pairs
   use md, only: wrap_pbc
   use xyz_module, only: write_extxyz
   use error, only: turbogap_abort
   use tensor_methods, only: get_readout_sizes, get_readout_geometry, get_tensor_soap, add_bond_blocks

   implicit none

   private
   public :: tensor_setup
   public :: evaluate_tensor

contains

!  Once, after the model file was read on rank 0: give every rank the tensor
!  part of the model, then switch the energy code path off. Does nothing for
!  an ordinary energy model beyond telling every rank that it is one.
   subroutine tensor_setup(model, params, comm)
      type(model_t), intent(inout) :: model
      type(input_parameters), intent(inout) :: params
      type(comm_t), intent(in) :: comm
      integer :: i
      integer :: n_sparse
      integer :: n_rows
      integer :: n_soap

      associate (readout => model%readout)

!        Only what was read from the file is sent; the derived sizes are
!        recomputed on each rank.
         call comm_bcast(comm, readout%model_type)
         readout%is_tensor = (readout%model_type /= model_energy)
         if (.not. readout%is_tensor) return

!        Rank 0, before anything is sent: a soap_turbo block that came before
!        the tensor_readout block in the file was read as an energy block and
!        has no tensor weights. The other ranks are waiting on the broadcast
!        below, so rank 0 alone ends the run.
         if (comm%is_root) then
            do i = 1, model%n_soap_turbo
               if (model%soap_turbo_hypers(i)%n_columns /= readout%n_columns .or. &
                   .not. allocated(model%soap_turbo_hypers(i)%alphas_tensor)) then
                  call refuse("the tensor_readout block must come before every soap_turbo block, "// &
                              "and each of those needs n_columns")
               end if
            end do
         end if

         call comm_bcast(comm, readout%rcut)
         call comm_bcast(comm, readout%n_channels)
         call comm_bcast(comm, readout%cross_channels)
         call comm_bcast(comm, readout%bond_channels)
         call get_readout_sizes(readout, model%n_species)

!        Each soap_turbo block: Qs, delta and zeta were sent with the rest of
!        the block; only the K-column alphas are new.
         do i = 1, model%n_soap_turbo
            call comm_bcast(comm, model%soap_turbo_hypers(i)%n_columns)
            n_sparse = size(model%soap_turbo_hypers(i)%Qs, 2)
            if (.not. comm%is_root) then
               allocate (model%soap_turbo_hypers(i)%alphas_tensor(1:model%soap_turbo_hypers(i)%n_columns, 1:n_sparse))
            end if
            call comm_bcast(comm, model%soap_turbo_hypers(i)%alphas_tensor, &
                            model%soap_turbo_hypers(i)%n_columns*n_sparse)
         end do

!        The site_bond blocks. Sizes first, so that the other ranks can allocate.
         call comm_bcast(comm, readout%n_bond_blocks)
         if (readout%n_bond_blocks > 0 .and. .not. comm%is_root) allocate (readout%bond(1:readout%n_bond_blocks))
         do i = 1, readout%n_bond_blocks
            call comm_bcast(comm, readout%bond(i)%central_species)
            call comm_bcast(comm, readout%bond(i)%neighbor_species)
            call comm_bcast(comm, readout%bond(i)%n_sparse)
            call comm_bcast(comm, readout%bond(i)%n_columns)
            call comm_bcast(comm, readout%bond(i)%rcut)
            call comm_bcast(comm, readout%bond(i)%delta)
            call comm_bcast(comm, readout%bond(i)%zeta)
            if (comm%is_root) then
               n_rows = size(readout%bond(i)%Qb, 1)
               n_soap = size(readout%bond(i)%Qi, 1)
            end if
            call comm_bcast(comm, n_rows)
            call comm_bcast(comm, n_soap)
            n_sparse = readout%bond(i)%n_sparse
            if (.not. comm%is_root) then
               allocate (readout%bond(i)%Qb(1:n_rows, 1:n_sparse))
               allocate (readout%bond(i)%Qi(1:n_soap, 1:n_sparse))
               allocate (readout%bond(i)%Qj(1:n_soap, 1:n_sparse))
               allocate (readout%bond(i)%alphas(1:readout%bond(i)%n_columns, 1:n_sparse))
            end if
            call comm_bcast(comm, readout%bond(i)%Qb, n_rows*n_sparse)
            call comm_bcast(comm, readout%bond(i)%Qi, n_soap*n_sparse)
            call comm_bcast(comm, readout%bond(i)%Qj, n_soap*n_sparse)
            call comm_bcast(comm, readout%bond(i)%alphas, readout%bond(i)%n_columns*n_sparse)
         end do

!        What a tensor model cannot be combined with
#ifdef _GPU
         call refuse("tensor (dipole/polarisability) models are not available in the GPU build")
#endif
         if (params%do_md .or. params%do_mc) then
            call refuse("a dipole/polarisability .gap file cannot be used for MD or MC")
         end if
         if (trim(params%dd_type) /= "none") then
            call refuse("a dipole/polarisability .gap file needs dd_type = none")
         end if
         if (any(model%soap_turbo_hypers(1:model%n_soap_turbo)%is_dipole_model)) then
            call refuse("a tensor_readout block cannot be combined with a soap_turbo dipole block")
         end if
         do i = 1, readout%n_bond_blocks
            if (size(readout%bond(i)%Qi, 1) /= size(readout%bond(1)%Qi, 1) .or. readout%bond(i)%rcut /= readout%bond(1)%rcut) then
               call refuse("all site_bond blocks must share one SOAP length and one rcut")
            end if
         end do
         if (readout%n_bond_blocks > 0) then
            do i = 1, model%n_soap_turbo
               if (model%soap_turbo_hypers(i)%dim /= size(readout%bond(1)%Qi, 1)) then
                  call refuse("the SOAP length of the site_bond blocks differs from a soap_turbo block's")
               end if
!              The bond blocks use ONE SOAP vector per atom, the one of the
!              soap_turbo block of its species. Two blocks for the same atoms
!              would leave it open which of the two that is.
               if (model%soap_turbo_hypers(i)%central_species == 0 .or. &
                   count(model%soap_turbo_hypers(1:model%n_soap_turbo)%central_species == &
                         model%soap_turbo_hypers(i)%central_species) > 1) then
                  call refuse("with site_bond blocks, each soap_turbo block needs its own central_species")
               end if
            end do
         end if

!        A tensor model has no energies or forces: with these off, the energy
!        code path skips itself and nothing in it needs to know about tensors.
         params%do_prediction = .false.
         params%do_forces = .false.
         params%do_derivatives = .false.

      end associate

   contains

!     Rank 0 prints the reason and ends the run. The other ranks wait for a
!     broadcast that never comes: if they aborted too, one of them could bring
!     the run down before rank 0 has printed anything.
      subroutine refuse(why)
         character(len=*), intent(in) :: why
         integer :: never_sent
         if (comm%is_root) then
            write (*, *) "ERROR: ", why
            call turbogap_abort()
         end if
         never_sent = 0
         call comm_bcast(comm, never_sent)
      end subroutine refuse

   end subroutine tensor_setup

!  Once per frame, in place of evaluate: the frame's dipole or polarisability,
!  written to trajectory_out.xyz by rank 0.
   subroutine evaluate_tensor(state, nl, dom, model, params, loop, dyn, comm)
      type(state_t), intent(inout) :: state
      type(neighbors_t), intent(in) :: nl
      type(domain_t), intent(in) :: dom
      type(model_t), intent(in) :: model
      type(input_parameters), intent(in) :: params
      type(loop_t), intent(in) :: loop
      type(dynamics_t), intent(in) :: dyn
      type(comm_t), intent(in) :: comm

!     The frame total: 3 numbers (dipole) or 6 (polarisability, Voigt order
!     xx yy zz xy yz zx)
      real(dp) :: tensor(1:6)
!     Readout geometry v(1:D, 1:K, i) of this rank's atoms, i = i_beg .. i_end
      real(dp), allocatable :: v(:, :, :)
!     Bond model: SOAP vector of every atom of the frame, column = atom id
      real(dp), allocatable :: soap_store(:, :)
      integer, allocatable :: i_beg_list(:)
      integer, allocatable :: i_end_list(:)
      integer, allocatable :: j_beg_list(:)
      integer, allocatable :: j_end_list(:)
      integer :: i
      integer :: j
      integer :: n_dim
      integer :: this_i_beg
      integer :: this_i_end
      integer :: this_j_beg
      integer :: this_j_end
      logical :: has_atoms

      associate (readout => model%readout)

         n_dim = readout%n_dim
         tensor = 0.d0
         has_atoms = (dom%i_end >= dom%i_beg)

!        Geometry once per frame for this rank's atoms, shared by every block
         allocate (v(1:n_dim, 1:readout%n_columns, dom%i_beg:dom%i_end))
         if (has_atoms) then
            call get_readout_geometry(nl%n_neigh(dom%i_beg:dom%i_end), nl%rjs(dom%j_beg:dom%j_end), &
                                      nl%xyz(1:3, dom%j_beg:dom%j_end), nl%neighbor_species(dom%j_beg:dom%j_end), &
                                      model%n_species, readout, v)
         end if

!        Left unallocated for a model without site_bond blocks
         if (readout%n_bond_blocks > 0) then
            allocate (soap_store(1:size(readout%bond(1)%Qi, 1), 1:state%n_sites))
            soap_store = 0.d0
         end if

!        Every soap_turbo block, in chunks of atoms small enough for memory
         if (has_atoms) then
            do i = 1, model%n_soap_turbo
               call get_number_of_atom_pairs(nl%n_neigh(dom%i_beg:dom%i_end), nl%rjs(dom%j_beg:dom%j_end), &
                                             model%soap_turbo_hypers(i)%rcut_max, &
                                             model%soap_turbo_hypers(i)%l_max, model%soap_turbo_hypers(i)%n_max, &
                                             model%soap_turbo_hypers(i)%dim, model%soap_turbo_hypers(i)%n_species, &
                                             params%max_Gbytes_per_process, i_beg_list, i_end_list, j_beg_list, j_end_list)
               do j = 1, size(i_beg_list)
                  this_i_beg = dom%i_beg - 1 + i_beg_list(j)
                  this_i_end = dom%i_beg - 1 + i_end_list(j)
                  this_j_beg = dom%j_beg - 1 + j_beg_list(j)
                  this_j_end = dom%j_beg - 1 + j_end_list(j)
                  call get_tensor_soap(model%soap_turbo_hypers(i), state%n_sites, &
                                       nl%n_neigh(this_i_beg:this_i_end), nl%neighbors_list(this_j_beg:this_j_end), &
                                       nl%rjs(this_j_beg:this_j_end), nl%thetas(this_j_beg:this_j_end), &
                                       nl%phis(this_j_beg:this_j_end), state%xyz_species(this_i_beg:this_i_end), &
                                       state%xyz_species_supercell, params%all_atoms, params%which_atom, &
                                       state%indices, params%do_timing, v(:, :, this_i_beg:this_i_end), &
                                       tensor(1:n_dim), soap_store)
               end do
               deallocate (i_beg_list, i_end_list, j_beg_list, j_end_list)
            end do
         end if

!        Bond model. Every atom's SOAP vector was computed by exactly one rank,
!        so summing the stores over ranks gives each rank the complete one. Then
!        this rank adds the bond blocks of its own atoms.
         if (readout%n_bond_blocks > 0) then
            call comm_sum_all(comm, soap_store, size(soap_store))
            if (has_atoms) then
               call add_bond_blocks(nl%n_neigh(dom%i_beg:dom%i_end), nl%neighbors_list(dom%j_beg:dom%j_end), &
                                    nl%rjs(dom%j_beg:dom%j_end), nl%xyz(1:3, dom%j_beg:dom%j_end), &
                                    nl%neighbor_species(dom%j_beg:dom%j_end), state%n_sites, model%n_species, &
                                    readout, soap_store, tensor(1:n_dim))
            end if
         end if

!        Each rank summed its own atoms: add them up
         call comm_sum_all(comm, tensor, 6)

         if (comm%is_root) call write_frame(tensor(1:n_dim))

      end associate

   contains

!     One frame of trajectory_out.xyz: species and positions, with the tensor in
!     the header as dipole="..." or pol="...", the keys the TNEP Python reads.
      subroutine write_frame(t)
         real(dp), intent(in) :: t(:)
         character(len=256) :: header
         logical :: write_property(1:size(params%write_property))
         logical :: write_array_property(1:size(params%write_array_property))
!        write_extxyz takes these whether or not it writes them; none is written
         real(dp) :: no_sites(1:3, 1:1)
         real(dp) :: no_values(1:1)
         real(dp) :: no_virial(1:3, 1:3)
         logical :: no_fix(1:3, 1:1)
!        Left unallocated: write_extxyz then writes no local-property columns
         logical, allocatable :: no_local_properties(:)

         if (model%readout%model_type == model_polarisability) then
            write (header, '(A,*(ES24.15))') 'pol="', t
         else
            write (header, '(A,*(ES24.15))') 'dipole="', t
         end if
         header = trim(header)//'"'

!        No pressure, energy, virial or stress in the header; of the per-atom
!        columns only species and positions
         write_property = params%write_property
         write_property(4) = .false.
         write_property(7:9) = .false.
         write_array_property = .false.
         write_array_property(1:2) = params%write_array_property(1:2)
         no_sites = 0.d0
         no_values = 0.d0
         no_virial = 0.d0
         no_fix = .false.

         call wrap_pbc(state%positions(1:3, 1:state%n_sites), state%a_box/dfloat(state%indices(1)), &
                       state%b_box/dfloat(state%indices(2)), state%c_box/dfloat(state%indices(3)))
         call write_extxyz(state%n_sites, -loop%n_xyz, dyn%md_time, dyn%time_step, &
                           dyn%instant_temp, dyn%instant_pressure, state%a_box/dfloat(state%indices(1)), &
                           state%b_box/dfloat(state%indices(2)), state%c_box/dfloat(state%indices(3)), no_virial, &
                           state%xyz_species, state%positions(1:3, 1:state%n_sites), no_sites, no_sites, &
                           no_values, no_values, write_property, write_array_property, &
                           no_local_properties, model%local_property_labels, no_sites, &
                           no_fix, "trajectory_out.xyz", "", .false., extra_header=trim(header))
      end subroutine write_frame

   end subroutine evaluate_tensor

end module turbogap_tensor
