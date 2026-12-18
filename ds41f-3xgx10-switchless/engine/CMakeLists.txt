# The engine: C++20 + CUDA for GB10 (sm_121a) only.
# Each line of work owns one subdirectory with its own CMakeLists.txt; it is picked up when present.
cmake_minimum_required(VERSION 3.28)
if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS /usr/local/cuda-13.0/bin/nvcc)
  set(CMAKE_CUDA_COMPILER /usr/local/cuda-13.0/bin/nvcc)
endif()
# Block-scaled MMA needs the arch-specific target: compute_121a/sm_121a (see docs/findings.md#tensor-cores).
set(CMAKE_CUDA_ARCHITECTURES OFF)
project(dsgb10 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_121a,code=sm_121a --expt-relaxed-constexpr -lineinfo")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")

include_directories(${CMAKE_CURRENT_SOURCE_DIR})

foreach(dir common weights comm kernels attn dspark engram model server tests)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${dir}/CMakeLists.txt)
    add_subdirectory(${dir})
  endif()
endforeach()

# The hardware tests run explicitly under a GPU reservation. A normal CTest run
# only exercises host code, even on a machine that happens to have a free GPU.
set(K3_FLEET "" CACHE STRING "Optional fleet profile name under ../fleet/<name>.conf bundled beside rank binaries")
if(NOT K3_FLEET STREQUAL "")
  set(K3_FLEET_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../fleet/${K3_FLEET}.conf")
  if(NOT EXISTS "${K3_FLEET_PATH}")
    message(FATAL_ERROR "K3_FLEET='${K3_FLEET}' not found at ${K3_FLEET_PATH}")
  endif()
endif()
foreach(dir server comm model)
  if(K3_FLEET STREQUAL "")
    # Do not silently route a clean build, or a reconfigured build, to a live cluster.
    file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/${dir}/fleet.conf" CONTENT "# Select --fleet FILE or configure K3_FLEET.\n")
  else()
    configure_file("${K3_FLEET_PATH}" "${CMAKE_BINARY_DIR}/${dir}/fleet.conf" COPYONLY)
  endif()
endforeach()

enable_testing()
set(host_checks k3_plan kv_blocks seg_model peers_model dsw_rank_test spec_batch_test weave_model sample_exact_test)
foreach(check IN LISTS host_checks)
  add_test(NAME ${check} COMMAND ${check})
endforeach()
add_test(NAME dspark_geometry COMMAND dspark_tests --host)
add_test(NAME compact_validation COMMAND compact_up_test --host)
add_test(NAME dsw_patch_test COMMAND dsw_patch_test $<TARGET_FILE:dsw_patch> $<TARGET_FILE:dsw_verify>)
add_test(NAME race_model COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/comm/tests/race_model.py)
add_test(NAME k3_profiles COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/server/tests/k3_profiles.sh)
add_custom_target(k3_checks DEPENDS ${host_checks} kv_relocation dsw_patch dsw_verify dsw_patch_test k3_gate5_test k3_dmr_test compact_up_test coll_tests slot_tests dspark_tests lite_tests)
