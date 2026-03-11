# ============================================================
# dual_lib_test/CMakeLists.txt
#
# 构建两个独立 .so（各自静态链接 libnvshmem.a），然后链接到一个测试可执行文件。
# 模拟 Paddle 中 libpaddle.so (DeepEP) + libflashmaskv2.so (FlashMask) 共存场景。
#
# 符号隔离三层防护：
#   1. -Wl,--version-script=lib_X.map  : 精确控制导出符号白名单，其余全部 local
#   2. -Wl,-Bsymbolic                  : .so 内部符号引用优先解析到本 .so 的定义
#   3. -Wl,--exclude-libs,ALL          : 防止静态库符号被 re-export（兜底）
#
# 关键：仅靠 -Bsymbolic + --exclude-libs 不够！
# 原因：NVSHMEM IBRC transport 中的 pthread_mutex_t 等是 non-static file-scope globals
#       (ibrc.cpp:174-175)，作为 data symbols 可能不受 -Bsymbolic 保护（-Bsymbolic
#       主要影响 PLT/函数调用，data symbols 通过 GOT 解析，某些 toolchain 版本下
#       仍然会被 interpose）。version script 的 "local: *" 才是终极保障。
# ============================================================

# 使用从父级 CMakeLists.txt 继承的变量：
#   NVSHMEM_INCLUDE_DIR, NVSHMEM_LIB_DIR, GPU_ARCH,
#   COMMON_CUDA_FLAGS, nvshmem_static

# ============================================================
# 公共设置
# ============================================================

# .so 内部编译选项：隐藏所有符号，仅显式导出 API
set(DUAL_LIB_CUDA_FLAGS
    ${COMMON_CUDA_FLAGS}
    -Xcompiler=-fvisibility=hidden
)

# .so 的链接依赖（每个 .so 独立链接 libnvshmem.a）
set(DUAL_LIB_LINK_LIBS
    nvshmem_static
    CUDA::cudart
    CUDA::cuda_driver
    MPI::MPI_CXX
    dl
    pthread
)

# ============================================================
# lib_a.so (FlashMask-like)
# ============================================================
add_library(lib_a SHARED lib_a.cu)

target_include_directories(lib_a PRIVATE
    ${NVSHMEM_INCLUDE_DIR}
    ${MPI_CXX_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_options(lib_a PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${DUAL_LIB_CUDA_FLAGS}>
)

target_link_libraries(lib_a PRIVATE ${DUAL_LIB_LINK_LIBS})

# 符号隔离：version script (核心) + -Bsymbolic + --exclude-libs (兜底)
target_link_options(lib_a PRIVATE
    -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/lib_a.map
    -Wl,-Bsymbolic
    -Wl,--exclude-libs,ALL
)

set_target_properties(lib_a PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES ${GPU_ARCH}
    POSITION_INDEPENDENT_CODE ON
    # 输出到 build/dual_lib_test/
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
)

if(TARGET extern_nvshmem)
    add_dependencies(lib_a extern_nvshmem)
endif()

# ============================================================
# lib_b.so (DeepEP-like)
# ============================================================
add_library(lib_b SHARED lib_b.cu)

target_include_directories(lib_b PRIVATE
    ${NVSHMEM_INCLUDE_DIR}
    ${MPI_CXX_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_options(lib_b PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${DUAL_LIB_CUDA_FLAGS}>
)

target_link_libraries(lib_b PRIVATE ${DUAL_LIB_LINK_LIBS})

target_link_options(lib_b PRIVATE
    -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/lib_b.map
    -Wl,-Bsymbolic
    -Wl,--exclude-libs,ALL
)

set_target_properties(lib_b PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES ${GPU_ARCH}
    POSITION_INDEPENDENT_CODE ON
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
)

if(TARGET extern_nvshmem)
    add_dependencies(lib_b extern_nvshmem)
endif()

# ============================================================
# test_dual_lib 可执行文件
# ============================================================
# 注意：可执行文件不直接链接 libnvshmem.a，
# 而是通过 lib_a.so 和 lib_b.so 间接使用 NVSHMEM。
add_executable(test_dual_lib test_dual_lib.cu)

target_include_directories(test_dual_lib PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${MPI_CXX_INCLUDE_DIRS}
)

target_compile_options(test_dual_lib PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        -std=c++17
        -arch=sm_${GPU_ARCH}
    >
)

target_link_libraries(test_dual_lib PRIVATE
    lib_a
    lib_b
    MPI::MPI_CXX
    CUDA::cudart
)

set_target_properties(test_dual_lib PROPERTIES
    CUDA_ARCHITECTURES ${GPU_ARCH}
    # RPATH 设置：确保运行时能找到同目录下的 lib_a.so / lib_b.so
    BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}"
    INSTALL_RPATH "${CMAKE_CURRENT_BINARY_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
)

# ============================================================
# 运行目标（便捷）
# ============================================================
add_custom_target(run_dual_lib
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${NP}
            $<TARGET_FILE:test_dual_lib>
    DEPENDS test_dual_lib
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    COMMENT "Running dual-lib coexistence test with ${NP} processes"
)

# ============================================================
# 验证目标：用 nm 检查符号隔离
# ============================================================
add_custom_target(verify_symbols
    COMMAND echo "=== lib_a.so: total dynamic symbols containing 'nvshmem' ==="
    COMMAND sh -c "nm -gD $<TARGET_FILE:lib_a> | grep -c nvshmem || echo 0"
    COMMAND echo "  (MUST be 0 with version script)"
    COMMAND echo ""
    COMMAND echo "=== lib_b.so: total dynamic symbols containing 'nvshmem' ==="
    COMMAND sh -c "nm -gD $<TARGET_FILE:lib_b> | grep -c nvshmem || echo 0"
    COMMAND echo "  (MUST be 0 with version script)"
    COMMAND echo ""
    COMMAND echo "=== lib_a.so: total dynamic symbols containing 'ibrc_mutex' ==="
    COMMAND sh -c "nm -gD $<TARGET_FILE:lib_a> | grep -c ibrc_mutex || echo 0"
    COMMAND echo "  (MUST be 0 — this was the root cause of EBUSY)"
    COMMAND echo ""
    COMMAND echo "=== lib_a.so exported API ==="
    COMMAND sh -c "nm -gD $<TARGET_FILE:lib_a> | grep ' T ' || true"
    COMMAND echo ""
    COMMAND echo "=== lib_b.so exported API ==="
    COMMAND sh -c "nm -gD $<TARGET_FILE:lib_b> | grep ' T ' || true"
    DEPENDS lib_a lib_b
    COMMENT "Verifying NVSHMEM symbol isolation in lib_a.so and lib_b.so"
)
