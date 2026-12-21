if(ENABLE_MPI)
    set(_h2o_scf_kain_scratch_launcher "${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 1")
endif()

add_integration_test(
  NAME "H2O_SCF_KAIN_scratch"
  LABELS "mrchem;H2O;scf;scratch;medium"
  COST 200
  LAUNCH_AGENT ${_h2o_scf_kain_scratch_launcher}
  INITIAL_GUESS ${CMAKE_CURRENT_LIST_DIR}/initial_guess
  )
