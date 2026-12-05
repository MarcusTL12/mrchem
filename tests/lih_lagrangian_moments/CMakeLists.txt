if(ENABLE_MPI)
    set(_lih_lagrangian_moments_launcher "${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 1")
endif()

add_integration_test(
  NAME "LIH_LAGRANGIAN_MOMENTS"
  LABELS "mrchem;LiH;lagrangian;mcscf;chemtensor;energy;dipole_moment;quadrupole_moment;short"
  COST 300
  LAUNCH_AGENT ${_lih_lagrangian_moments_launcher}
  INITIAL_GUESS ${CMAKE_CURRENT_LIST_DIR}/initial_guess
  )
