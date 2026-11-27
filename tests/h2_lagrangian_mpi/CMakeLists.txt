# 3 ranks = 2 workers + 1 bank: the smallest run of the distributed update
if(ENABLE_MPI)
  add_integration_test(
    NAME "H2_LAGRANGIAN_MPI"
    LABELS "mrchem;H2;lagrangian;chemtensor;energy;mpi;short"
    COST 300
    LAUNCH_AGENT "${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 3"
    INITIAL_GUESS ${CMAKE_CURRENT_LIST_DIR}/initial_guess
    )
endif()
