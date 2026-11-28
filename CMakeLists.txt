cmake_minimum_required(VERSION 3.21)
project(vMAR_MLP VERSION 0.1.2 LANGUAGES C)
set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

# The mathematical core is a sibling, not a copied implementation.
# Only the production mathematical library is required. Tests for the core
# belong to its own independent build; registering them here would make CTest
# search for targets intentionally excluded from the default build.
set(VMAR_BUILD_TESTS OFF)
set(VMAR_BUILD_EXPERIMENTAL_CURVATURE OFF)
# Keep the independently versioned vMAR core's tests and installation rules
# out of this nested MLP build. Install vMAR as a separate CMake package into
# the same prefix before installing vMAR.MLP (see README).
add_subdirectory(../vMAR "${CMAKE_CURRENT_BINARY_DIR}/vmar-core" EXCLUDE_FROM_ALL)
add_library(vmar_mlp STATIC src/mlp.c src/dynamics.c src/training.c src/recovery.c)
add_library(vmar::mlp ALIAS vmar_mlp)
option(VMAR_MLP_BUILD_SHARED "Build shared native library for Python and other FFI consumers" OFF)
if(VMAR_MLP_BUILD_SHARED)
  # Reuse the same original vMAR C23 static core; no duplicate integrator.
  set_target_properties(vmar_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
  add_library(vmar_mlp_shared SHARED src/mlp.c src/dynamics.c src/training.c src/recovery.c)
  target_include_directories(vmar_mlp_shared PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(vmar_mlp_shared PRIVATE vmar::core)
  set_target_properties(vmar_mlp_shared PROPERTIES OUTPUT_NAME vmar_mlp)
  if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(vmar_mlp_shared PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endif()
set_target_properties(vmar_mlp PROPERTIES EXPORT_NAME mlp)
target_include_directories(vmar_mlp PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(vmar_mlp PUBLIC vmar::core)
if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(vmar_mlp PRIVATE -Wall -Wextra -Wpedantic)
endif()
enable_testing()
add_executable(vmar_mlp_test tests/test_mlp.c)
target_link_libraries(vmar_mlp_test PRIVATE vmar::mlp)
add_test(NAME vmar_mlp_232_contracts COMMAND vmar_mlp_test)
add_executable(vmar_mlp_dynamics_test tests/test_dynamics.c)
target_link_libraries(vmar_mlp_dynamics_test PRIVATE vmar::mlp)
add_test(NAME vmar_mlp_dynamics_contracts COMMAND vmar_mlp_dynamics_test)
add_executable(vmar_mlp_training_test tests/test_training.c)
target_link_libraries(vmar_mlp_training_test PRIVATE vmar::mlp)
add_test(NAME vmar_mlp_training_contracts COMMAND vmar_mlp_training_test)
add_executable(vmar_mlp_recovery_test tests/test_recovery.c)
target_link_libraries(vmar_mlp_recovery_test PRIVATE vmar::mlp)
add_test(NAME vmar_mlp_recovery_contracts COMMAND vmar_mlp_recovery_test)
set(VMAR_MLP_RECOVERY_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/reference/vmar_mlp_recovery_parity.csv")
if(EXISTS "${VMAR_MLP_RECOVERY_FIXTURE}")
  add_executable(vmar_mlp_recovery_parity tests/test_recovery_parity.c)
  target_link_libraries(vmar_mlp_recovery_parity PRIVATE vmar::mlp)
  add_test(NAME vmar_mlp_g11r_r_c23_parity
           COMMAND vmar_mlp_recovery_parity "${VMAR_MLP_RECOVERY_FIXTURE}")
else()
  message(STATUS "G1.1-R R-C23 oracle absent; generate it from RStudio")
endif()
add_executable(vmar_mlp_value_study tests/run_value_study.c)
target_link_libraries(vmar_mlp_value_study PRIVATE vmar::mlp)

# Independent R-generated scientific oracle. Optional for normal builds;
# required only when the R reference fixture has actually been generated.
set(VMAR_MLP_PARITY_FIXTURE "${CMAKE_CURRENT_SOURCE_DIR}/reference/vmar_mlp_parity.csv")
if(EXISTS "${VMAR_MLP_PARITY_FIXTURE}")
  add_executable(vmar_mlp_parity tests/test_mlp_parity.c)
  target_link_libraries(vmar_mlp_parity PRIVATE vmar::mlp)
  add_test(NAME vmar_mlp_r_c23_parity COMMAND vmar_mlp_parity
           "${VMAR_MLP_PARITY_FIXTURE}")
else()
  message(STATUS "vMAR.MLP R-C23 parity fixture absent; generate it in R before scientific validation")
endif()

# Installs the MLP library and its dependency, the separately versioned vMAR
# core. Consumers need only find_package(vMARMLP CONFIG REQUIRED).
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
if(VMAR_MLP_BUILD_SHARED)
  install(TARGETS vmar_mlp_shared
          LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
          RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
install(TARGETS vmar_mlp EXPORT vMARMLPTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/vmar_mlp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT vMARMLPTargets NAMESPACE vmar::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vMARMLP)
configure_package_config_file(cmake/vMARMLPConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/vMARMLPConfig.cmake"
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vMARMLP)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/vMARMLPConfigVersion.cmake"
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/vMARMLPConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/vMARMLPConfigVersion.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vMARMLP)
