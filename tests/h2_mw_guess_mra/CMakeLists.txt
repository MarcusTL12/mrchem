if(ENABLE_MPI)
    set(_h2_mw_guess_mra_launcher "${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 1")
endif()

add_integration_test(
  NAME "H2_mw_guess_MRA"
  LABELS "mrchem;H2;scf;HF;energy;mw;short"
  COST 200
  LAUNCH_AGENT ${_h2_mw_guess_mra_launcher}
  INITIAL_GUESS ${CMAKE_CURRENT_LIST_DIR}/initial_guess
  )
