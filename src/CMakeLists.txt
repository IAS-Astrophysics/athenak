#=========================================================================================
# AthenaXXX astrophysical plasma code
# Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
# Licensed under the 3-clause BSD License (the "LICENSE")
#=========================================================================================

# list of files to be compiled into executable name
add_executable(
    athena
        main.cpp
        globals.cpp
        parameter_input.cpp

        bvals/bvals.cpp
        bvals/buffs_cc.cpp
        bvals/buffs_fc.cpp
        bvals/bvals_cc.cpp
        bvals/bvals_fc.cpp
        bvals/bvals_part.cpp
        bvals/bvals_tasks.cpp
        bvals/flux_correct_cc.cpp
        bvals/flux_correct_fc.cpp
        bvals/prolongation.cpp
        bvals/prolong_prims.cpp
        bvals/physics/hydro_bcs.cpp
        bvals/physics/bfield_bcs.cpp
        bvals/physics/radiation_bcs.cpp
        bvals/physics/z4c_bcs.cpp

        coordinates/adm.cpp
        coordinates/coordinates.cpp
        coordinates/excision.cpp

        cyclic_zoom/cyclic_zoom.cpp
        cyclic_zoom/zoom_criteria.cpp
        cyclic_zoom/zoom_data.cpp
        cyclic_zoom/zoom_datablock.cpp
        cyclic_zoom/zoom_fluxes.cpp
        cyclic_zoom/zoom_loadbalance.cpp
        cyclic_zoom/zoom_mesh.cpp
        cyclic_zoom/zoom_refinement.cpp
        cyclic_zoom/zoom_region.cpp
        cyclic_zoom/zoom_restart.cpp
        cyclic_zoom/zoom_srcterms.cpp

        diffusion/ambipolar.cpp
        diffusion/conduction.cpp
        diffusion/resistivity.cpp
        diffusion/sts_rkl2.cpp
        diffusion/viscosity.cpp

        driver/driver.cpp

        dyn_grmhd/dyn_grmhd.cpp
        dyn_grmhd/dyn_grmhd_fluxes.cpp
        dyn_grmhd/dyn_grmhd_fofc.cpp
        dyn_grmhd/efl/efl.cpp
        dyn_grmhd/efl/dyn_grmhd_efl.cpp
        dyn_grmhd/efl/efl_kernels.cpp
        dyn_grmhd/efl/efl_kernels_mhd.cpp

        eos/eos.cpp
        eos/ideal_hyd.cpp
        eos/ideal_mhd.cpp
        eos/isothermal_hyd.cpp
        eos/isothermal_mhd.cpp
        eos/ideal_srhyd.cpp
        eos/ideal_grhyd.cpp
        eos/ideal_srmhd.cpp
        eos/ideal_grmhd.cpp
        eos/noop_dyngrmhd.cpp
        eos/primitive-solver/eos_compose.cpp
        eos/primitive-solver/eos_helmholtz.cpp
        eos/primitive-solver/eos_transition.cpp
        eos/primitive-solver/eos_hybrid.cpp
        eos/primitive-solver/piecewise_polytrope.cpp
        eos/primitive-solver/unit_system.cpp

        geodesic-grid/geodesic_grid.cpp
        geodesic-grid/spherical_grid.cpp
        geodesic-grid/gauss_legendre.cpp

        gravity/gravity.cpp
        gravity/mg_gravity.cpp

        hydro/hydro.cpp
        hydro/hydro_fluxes.cpp
        hydro/hydro_fofc.cpp
        hydro/hydro_newdt.cpp
        hydro/hydro_sts.cpp
        hydro/hydro_tasks.cpp
        hydro/hydro_update.cpp

        ion-neutral/ion-neutral.cpp
        ion-neutral/ion-neutral_tasks.cpp

        mesh/build_tree.cpp
        mesh/load_balance.cpp
        mesh/mesh.cpp
        mesh/meshblock.cpp
        mesh/meshblock_pack.cpp
        mesh/meshblock_tree.cpp
        mesh/mesh_refinement.cpp
        mesh/refinement_criteria.cpp

        multigrid/multigrid.cpp
        multigrid/multigrid_bvals.cpp
        multigrid/multigrid_driver.cpp
        multigrid/multigrid_tasks.cpp

        mhd/mhd.cpp
        mhd/mhd_corner_e.cpp
        mhd/mhd_ct.cpp
        mhd/mhd_fluxes.cpp
        mhd/mhd_fofc.cpp
        mhd/mhd_newdt.cpp
        mhd/mhd_sts.cpp
        mhd/mhd_tasks.cpp
        mhd/mhd_update.cpp

        outputs/io_wrapper.cpp
        outputs/outputs.cpp
        outputs/output_type.cpp
        outputs/output_vars/output_vars.cpp
        outputs/output_vars/hydro_output.cpp
        outputs/output_vars/mhd_output.cpp
        outputs/output_vars/rad_output.cpp
        outputs/output_vars/adm_output.cpp
        outputs/output_vars/z4c_output.cpp
        outputs/output_vars/dyngr_output.cpp
        outputs/output_vars/grav_output.cpp
        outputs/output_vars/turb_output.cpp
        outputs/output_vars/particle_output.cpp
        outputs/output_vars/rad_m1_output.cpp
        outputs/output_vars/rhine_output.cpp
        outputs/output_vars/mesh_output.cpp
        outputs/cartgrid.cpp
        outputs/derived_variables.cpp
        outputs/binary.cpp
        outputs/eventlog.cpp
        outputs/formatted_table.cpp
        outputs/history.cpp
        outputs/restart.cpp
        outputs/spherical_surface.cpp
        outputs/coarsened_binary.cpp
        outputs/track_prtcl.cpp
        outputs/vtk_mesh.cpp
        outputs/vtk_prtcl.cpp

        particles/particles.cpp
        particles/particles_pushers.cpp
        particles/particles_tasks.cpp
        outputs/pdf.cpp

        pgen/pgen.cpp
        pgen/tests/advection.cpp
        pgen/tests/cpaw.cpp
        pgen/tests/cshock.cpp
        pgen/tests/divb_amr.cpp
        pgen/tests/diffusion.cpp
        pgen/tests/gr_bondi.cpp
        pgen/tests/gr_monopole.cpp
        pgen/tests/linear_wave.cpp
        pgen/tests/lw_implode.cpp
        pgen/tests/orszag_tang.cpp
        pgen/tests/mri3d.cpp
        pgen/tests/shock_tube.cpp
        pgen/tests/shwave.cpp
        pgen/tests/rad_beam.cpp
        pgen/tests/rad_linear_wave.cpp
        pgen/tests/z4c_boosted_puncture.cpp
        pgen/tests/rad_m1_diffusiontest.cpp
        pgen/tests/rad_m1_velocityjump.cpp
        pgen/tests/z4c_linear_wave.cpp
        pgen/tests/jeans_wave.cpp
        pgen/tests/binary_gravity.cpp
        pgen/tests/be_collapse.cpp

        pgen/unit_tests/eos_compose.cpp
        pgen/unit_tests/eos_transition.cpp
        pgen/unit_tests/gauss_legendre.cpp
        pgen/unit_tests/efl_eigen_grhd.cpp
        pgen/unit_tests/dyngr_frame.cpp
        pgen/unit_tests/rad_m1_core.cpp

        radiation/radiation.cpp
        radiation/radiation_fluxes.cpp
        radiation/radiation_newdt.cpp
        radiation/radiation_source.cpp
        radiation/radiation_tasks.cpp
        radiation/radiation_tetrad.cpp
        radiation/radiation_update.cpp

        shearing_box/orbital_advection.cpp
        shearing_box/orbital_advection_cc.cpp
        shearing_box/orbital_advection_fc.cpp
        shearing_box/orbital_advection_tasks.cpp
        shearing_box/shearing_box.cpp
        shearing_box/shearing_box_cc.cpp
        shearing_box/shearing_box_fc.cpp
        shearing_box/shearing_box_srcterms.cpp
        shearing_box/shearing_box_tasks.cpp

        rhine/rhine.cpp

        srcterms/srcterms.cpp
        srcterms/srcterms_newdt.cpp
        srcterms/turb_driver.cpp

        tasklist/numerical_relativity.cpp

        units/units.cpp
        utils/change_rundir.cpp
        utils/derived_vars.cpp
        utils/show_config.cpp
        utils/lagrange_interpolator.cpp
        utils/tov/tov.cpp
        utils/tr_table.cpp
        utils/cart_grid.cpp
        utils/watchdog.cpp
        utils/spherical_surface.cpp
        utils/arbitrary_grid_interpolator.cpp


        z4c/compact_object_tracker.cpp
        z4c/fastflow.cpp
	    z4c/horizon_dump.cpp
        z4c/tmunu.cpp
        z4c/z4c.cpp
        z4c/z4c_adm.cpp
        z4c/z4c_calcrhs.cpp
        z4c/z4c_newdt.cpp
        z4c/z4c_tasks.cpp
        z4c/z4c_update.cpp
        z4c/z4c_gauge.cpp
        z4c/z4c_Sbc.cpp
        z4c/z4c_calculate_weyl_scalars.cpp
        z4c/z4c_wave_extr.cpp
        z4c/z4c_amr.cpp
        z4c/cce/cce.cpp
        z4c/BHaHAHA_horizon_finder.cpp

        z4c/bhahaha/bah_KO_apply.c
        z4c/bhahaha/bah_MoL_free_memory_non_y_n_gfs.c
        z4c/bhahaha/bah_MoL_free_memory_y_n_gfs.c
        z4c/bhahaha/bah_MoL_malloc_non_y_n_gfs.c
        z4c/bhahaha/bah_MoL_malloc_y_n_gfs.c
        z4c/bhahaha/bah_MoL_step_forward_in_time.c
        z4c/bhahaha/bah_apply_bcs_inner_only.c
        z4c/bhahaha/bah_apply_bcs_r_maxmin_partial_r_hDD_upwinding.c
        z4c/bhahaha/bah_bcstruct_set_up.c
        z4c/bhahaha/bah_cfl_limited_timestep_based_on_h_equals_r.c
        z4c/bhahaha/bah_commondata_struct_set_to_default.c
        z4c/bhahaha/bah_diagnostics.c
        z4c/bhahaha/bah_diagnostics_area_centroid_and_Theta_norms.c
        z4c/bhahaha/bah_diagnostics_file_output.c
        z4c/bhahaha/bah_diagnostics_integration_weights.c
        z4c/bhahaha/bah_diagnostics_min_max_mean_radii_wrt_centroid.c
        z4c/bhahaha/bah_diagnostics_proper_circumferences.c
        z4c/bhahaha/bah_error_message.c
        z4c/bhahaha/bah_find_horizon.c
        z4c/bhahaha/bah_hDD_dD_and_W_dD_in_interp_src_grid_interior.c
        z4c/bhahaha/bah_initial_data.c
        z4c/bhahaha/bah_interpolation_1d_radial_spokes_on_3d_src_grid.c
        z4c/bhahaha/bah_interpolation_2d_external_input_to_interp_src_grid.c
        z4c/bhahaha/bah_interpolation_2d_general__uniform_src_grid.c
        z4c/bhahaha/bah_numgrid__evol_set_up.c
        z4c/bhahaha/bah_numgrid__external_input_set_up.c
        z4c/bhahaha/bah_numgrid__interp_src_set_up.c
        z4c/bhahaha/bah_over_relaxation.c
        z4c/bhahaha/bah_params_struct_set_to_default.c
        z4c/bhahaha/bah_poisoning_check_inputs.c
        z4c/bhahaha/bah_poisoning_set_inputs.c
        z4c/bhahaha/bah_quadratic_extrapolation.c
        z4c/bhahaha/bah_radial_grid_cell_centered_set_up.c
        z4c/bhahaha/bah_rfm_precompute_defines.c
        z4c/bhahaha/bah_rfm_precompute_free.c
        z4c/bhahaha/bah_rfm_precompute_malloc.c
        z4c/bhahaha/bah_rhs_eval.c
        z4c/bhahaha/bah_xx_to_Cart.c
        z4c/bhahaha/bah_xyz_center_r_minmax.c
        z4c/driftcontrol/driftcontrol.cpp

        radiation_m1/radiation_m1.cpp
        radiation_m1/radiation_m1_tasks.cpp
        radiation_m1/radiation_m1_update.cpp
        radiation_m1/radiation_m1_fluxes.cpp
        radiation_m1/radiation_m1_helpers.hpp
        radiation_m1/radiation_m1_newdt.cpp
        radiation_m1/radiation_m1_macro.hpp
        radiation_m1/radiation_m1_calc_closure.cpp
        radiation_m1/radiation_m1_tmunu.cpp
        bvals/physics/radiation_m1_bcs.cpp
        radiation_m1/radiation_m1_beams.cpp
        pgen/tests/rad_m1_beams.cpp
        pgen/tests/rad_m1_brent.cpp
        radiation_m1/radiation_m1_calc_opacities_toy.cpp
        pgen/tests/rad_m1_latticetest.cpp
        pgen/tests/rad_m1_spheretest.cpp
        pgen/tests/rad_m1_hybridsj.cpp
        radiation_m1/radiation_m1_toy.hpp
        radiation_m1/radiation_m1_calc_opacities_photons.cpp
)

# add bns_nurates
if (ENABLE_NURATES)
    target_compile_definitions(athena PUBLIC ENABLE_NURATES)
    target_sources(athena
        PRIVATE
            radiation_m1/radiation_m1_calc_opacities_nurates.cpp
            pgen/tests/rad_m1_singlezone.cpp
    )
endif()

# Selective large register file (256 reg) for the kernels that benefit; everything
# else keeps the default so simple memory-bound kernels do not lose occupancy.
if (DEFINED ATHENA_GRF_LARGE_FILES)
  message(STATUS "large-GRF (256 reg) files: ${ATHENA_GRF_LARGE_FILES}")
  set_source_files_properties(${ATHENA_GRF_LARGE_FILES}
      PROPERTIES COMPILE_OPTIONS
      "-Xsycl-target-backend=spir64_gen;-options -ze-opt-large-register-file")
endif()

# custom problem generator to be included in compile
# specify on command line using '-D PROBLEM=file' where 'file' is name of file in
# pgen/ directory (not including .cpp extension)

if (NOT ${PROBLEM} STREQUAL "built_in_pgens")
  target_sources(athena
      PRIVATE
          pgen/${PROBLEM}.cpp
  )
endif()

# enable include of header files with /src/ as root of path
target_include_directories(athena PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
