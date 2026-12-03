target_sources(mrchem PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/CISolver.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ChemTensorSolver.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fiedler_utils.cpp
)
target_link_libraries(mrchem PRIVATE chemtensor_lib)