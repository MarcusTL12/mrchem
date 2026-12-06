# with MPI: 3 ranks = 2 workers + 1 bank, the smallest run of the distributed update
if(ENABLE_MPI)
    set(_lih_lagrangian_kain_launcher "${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 3")
endif()

add_integration_test(
  NAME "LIH_LAGRANGIAN_KAIN"
  LABELS "mrchem;LiH;lagrangian;mcscf;chemtensor;energy;kain;short"
  COST 300
  LAUNCH_AGENT ${_lih_lagrangian_kain_launcher}
  INITIAL_GUESS ${CMAKE_CURRENT_LIST_DIR}/initial_guess
  )
