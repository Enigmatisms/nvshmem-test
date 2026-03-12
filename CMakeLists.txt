cmake_minimum_required(VERSION 3.19)
project(nvshmem_tests CUDA CXX)

find_package(CUDAToolkit REQUIRED)
find_package(MPI REQUIRED)

# ============================================================
# GPU Architecture — 改为你的 GPU 架构
#   70 = V100, 80 = A100, 90 = H100/H200, 100 = B200
# ============================================================
set(GPU_ARCH "90" CACHE STRING "CUDA SM architecture (e.g. 80, 90)")

# ============================================================
# 选项: 使用本地 NVSHMEM 源码编译（默认开启）
# 也可以 -DNVSHMEM_HOME=/path/to/installed 跳过编译
# ============================================================
set(NVSHMEM_HOME "" CACHE PATH "Path to pre-installed NVSHMEM (skip source build if set)")
set(NVSHMEM_SRC_DIR "" CACHE PATH "Path to NVSHMEM source (default: ../nvshmem_src)")

# ============================================================
# NVSHMEM: 从源码编译 or 使用预装版本
# ============================================================
if(NVSHMEM_HOME AND EXISTS "${NVSHMEM_HOME}/include/nvshmem.h")
    message(STATUS "Using pre-installed NVSHMEM: ${NVSHMEM_HOME}")
    set(NVSHMEM_INCLUDE_DIR "${NVSHMEM_HOME}/include")
    set(NVSHMEM_LIB_DIR "${NVSHMEM_HOME}/lib")
else()
    # 从源码编译 NVSHMEM
    if(NOT NVSHMEM_SRC_DIR OR NOT EXISTS "${NVSHMEM_SRC_DIR}/CMakeLists.txt")
        # 默认查找 ../nvshmem_src
        set(NVSHMEM_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../nvshmem_src")
    endif()

    if(NOT EXISTS "${NVSHMEM_SRC_DIR}/CMakeLists.txt")
        message(FATAL_ERROR
            "NVSHMEM source not found at ${NVSHMEM_SRC_DIR}\n"
            "Please set -DNVSHMEM_SRC_DIR=/path/to/nvshmem_src or -DNVSHMEM_HOME=/path/to/installed")
    endif()

    message(STATUS "Building NVSHMEM from source: ${NVSHMEM_SRC_DIR}")

    include(ExternalProject)

    set(NVSHMEM_INSTALL_DIR "${CMAKE_BINARY_DIR}/nvshmem_install")

    # GDRCOPY (optional)
    set(GDRCOPY_HOME "$ENV{GDRCOPY_HOME}" CACHE PATH "Path to GDRCOPY")

    # 构建 NVSHMEM 的 cmake 参数
    set(NVSHMEM_CMAKE_ARGS
        -DCMAKE_INSTALL_PREFIX:PATH=${NVSHMEM_INSTALL_DIR}
        -DCMAKE_CUDA_ARCHITECTURES=${GPU_ARCH}
        -DNVSHMEM_MPI_SUPPORT=1
        -DNVSHMEM_IBRC_SUPPORT=1
        -DNVSHMEM_SHMEM_SUPPORT=0
        -DNVSHMEM_UCX_SUPPORT=0
        -DNVSHMEM_USE_NCCL=0
        -DNVSHMEM_PMIX_SUPPORT=0
        -DNVSHMEM_BUILD_TESTS=0
        -DNVSHMEM_BUILD_EXAMPLES=0
        -DNVSHMEM_ENABLE_ALL_DEVICE_INLINING=0
        -DNVSHMEM_TIMEOUT_DEVICE_POLLING=0
    )

    # 可选: GDRCOPY
    if(GDRCOPY_HOME AND EXISTS "${GDRCOPY_HOME}")
        list(APPEND NVSHMEM_CMAKE_ARGS
            -DNVSHMEM_USE_GDRCOPY=1
            -DGDRCOPY_HOME:PATH=${GDRCOPY_HOME})
    else()
        list(APPEND NVSHMEM_CMAKE_ARGS -DNVSHMEM_USE_GDRCOPY=0)
    endif()

    # 可选: IBGDA
    option(NVSHMEM_IBGDA "Enable IBGDA transport" OFF)
    if(NVSHMEM_IBGDA)
        list(APPEND NVSHMEM_CMAKE_ARGS -DNVSHMEM_IBGDA_SUPPORT=1)
    else()
        list(APPEND NVSHMEM_CMAKE_ARGS -DNVSHMEM_IBGDA_SUPPORT=0)
    endif()

    ExternalProject_Add(
        extern_nvshmem
        PREFIX "${CMAKE_BINARY_DIR}/nvshmem_build"
        SOURCE_DIR "${NVSHMEM_SRC_DIR}"
        CMAKE_ARGS ${NVSHMEM_CMAKE_ARGS}
        BUILD_ALWAYS OFF
        INSTALL_DIR "${NVSHMEM_INSTALL_DIR}"
        BUILD_BYPRODUCTS "${NVSHMEM_INSTALL_DIR}/lib/libnvshmem.a"
    )

    set(NVSHMEM_INCLUDE_DIR "${NVSHMEM_INSTALL_DIR}/include")
    set(NVSHMEM_LIB_DIR "${NVSHMEM_INSTALL_DIR}/lib")
endif()

# ============================================================
# NVSHMEM imported targets
# ============================================================
# NVSHMEM 3.x 产出:
#   libnvshmem.a       — 静态库，已包含 host 逻辑 + device RDC 对象
#   libnvshmem_host.so — 动态库（不用）
#   libnvshmem_device.a — 纯设备端（已被 libnvshmem.a 包含，不要重复链接）
# 只需链接 libnvshmem.a 即可
add_library(nvshmem_static STATIC IMPORTED)
set_target_properties(nvshmem_static PROPERTIES IMPORTED_LOCATION "${NVSHMEM_LIB_DIR}/libnvshmem.a")

if(TARGET extern_nvshmem)
    add_dependencies(nvshmem_static extern_nvshmem)
endif()

# ============================================================
# 公共编译选项
# ============================================================
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)

set(COMMON_CUDA_FLAGS
    -std=c++17
    -arch=sm_${GPU_ARCH}
    -rdc=true
    -Xcompiler=-fPIC
)

set(COMMON_LINK_LIBS
    nvshmem_static
    CUDA::cudart
    CUDA::cuda_driver
    MPI::MPI_CXX
    dl
    pthread
)

# ============================================================
# Test 1: test_multi_init
# ============================================================
add_executable(test_multi_init test_multi_init.cu)
target_include_directories(test_multi_init PRIVATE ${NVSHMEM_INCLUDE_DIR} ${MPI_CXX_INCLUDE_DIRS})
target_compile_options(test_multi_init PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${COMMON_CUDA_FLAGS}>)
target_link_libraries(test_multi_init PRIVATE ${COMMON_LINK_LIBS})
set_target_properties(test_multi_init PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES ${GPU_ARCH}
)

# ============================================================
# Test 2: test_team_buffer_visibility
# ============================================================
add_executable(test_team_buffer_visibility test_team_buffer_visibility.cu)
target_include_directories(test_team_buffer_visibility PRIVATE ${NVSHMEM_INCLUDE_DIR} ${MPI_CXX_INCLUDE_DIRS})
target_compile_options(test_team_buffer_visibility PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${COMMON_CUDA_FLAGS}>)
target_link_libraries(test_team_buffer_visibility PRIVATE ${COMMON_LINK_LIBS})
set_target_properties(test_team_buffer_visibility PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES ${GPU_ARCH}
)

# ============================================================
# Test 3: test_bootstrap_lock
# ============================================================
add_executable(test_bootstrap_lock test_bootstrap_lock.cu)
target_include_directories(test_bootstrap_lock PRIVATE ${NVSHMEM_INCLUDE_DIR} ${MPI_CXX_INCLUDE_DIRS})
target_compile_options(test_bootstrap_lock PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${COMMON_CUDA_FLAGS}>)
target_link_libraries(test_bootstrap_lock PRIVATE ${COMMON_LINK_LIBS})
set_target_properties(test_bootstrap_lock PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES ${GPU_ARCH}
)

# ============================================================
# Test 4: test_expand_failure (预期错误测试)
# ============================================================
add_executable(test_expand_failure test_expand_failure.cu)
target_include_directories(test_expand_failure PRIVATE ${NVSHMEM_INCLUDE_DIR} ${MPI_CXX_INCLUDE_DIRS})
target_compile_options(test_expand_failure PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${COMMON_CUDA_FLAGS}>)
target_link_libraries(test_expand_failure PRIVATE ${COMMON_LINK_LIBS})
set_target_properties(test_expand_failure PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES ${GPU_ARCH}
)

# ============================================================
# Test 5: test_multinode_team_comm (多 node team 通信测试)
# ============================================================
add_executable(test_multinode_team_comm test_multinode_team_comm.cu)
target_include_directories(test_multinode_team_comm PRIVATE ${NVSHMEM_INCLUDE_DIR} ${MPI_CXX_INCLUDE_DIRS})
target_compile_options(test_multinode_team_comm PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${COMMON_CUDA_FLAGS}>)
target_link_libraries(test_multinode_team_comm PRIVATE ${COMMON_LINK_LIBS})
set_target_properties(test_multinode_team_comm PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES ${GPU_ARCH}
)

# ============================================================
# 运行目标（便捷）
# ============================================================
set(NP "4" CACHE STRING "Number of MPI processes for test runs")

add_custom_target(run_test1
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${NP} $<TARGET_FILE:test_multi_init>
    DEPENDS test_multi_init
    COMMENT "Running test_multi_init with ${NP} processes"
)

add_custom_target(run_test2
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${NP} $<TARGET_FILE:test_team_buffer_visibility>
    DEPENDS test_team_buffer_visibility
    COMMENT "Running test_team_buffer_visibility with ${NP} processes"
)

add_custom_target(run_test3
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 8 $<TARGET_FILE:test_bootstrap_lock>
    DEPENDS test_bootstrap_lock
    COMMENT "Running test_bootstrap_lock with 8 processes"
)

add_custom_target(run_test4
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 16 $<TARGET_FILE:test_expand_failure>
    DEPENDS test_expand_failure
    COMMENT "Running test_expand_failure with 16 processes (2 nodes)"
)

add_custom_target(run_test5
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 16 $<TARGET_FILE:test_multinode_team_comm>
    DEPENDS test_multinode_team_comm
    COMMENT "Running test_multinode_team_comm with 16 processes"
)

add_custom_target(run_all DEPENDS run_test1 run_test2 run_test3 run_test4 run_test5)

# ============================================================
# Dual-Library 共存测试（模拟 FlashMask + DeepEP 场景）
# ============================================================
add_subdirectory(dual_lib_test)
