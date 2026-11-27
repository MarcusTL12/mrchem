if(ENABLE_MPI)
    set(_h2_lagrangian_complex_launcher "${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 1")
endif()

add_integration_test(
  NAME "H2_LAGRANGIAN_COMPLEX"
  LABELS "mrchem;H2;lagrangian;chemtensor;energy;short"
  COST 300
  LAUNCH_AGENT ${_h2_lagrangian_complex_launcher}
  INITIAL_GUESS ${CMAKE_CURRENT_LIST_DIR}/initial_guess
  )
