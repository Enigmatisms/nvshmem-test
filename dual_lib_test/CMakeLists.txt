# ============================================================
# dual_lib_test/CMakeLists.txt
#
# 构建两个独立 .so（各自静态链接 libnvshmem.a），然后链接到一个测试可执行文件。
# 模拟 Paddle 中 libpaddle.so (DeepEP) + libflashmaskv2.so (FlashMask) 共存场景。
#
# 符号隔离三层防护（默认开启）：
#   1. -Wl,--version-script=lib_X.map  : 精确控制导出符号白名单，其余全部 local
#   2. -Wl,-Bsymbolic                  : .so 内部符号引用优先解析到本 .so 的定义
#   3. -Wl,--exclude-libs,ALL          : 防止静态库符号被 re-export（兜底）
#
# 关键：仅靠 -Bsymbolic + --exclude-libs 不够！
# 原因：NVSHMEM IBRC transport 中的 pthread_mutex_t 等是 non-static file-scope globals
#       (ibrc.cpp:174-175)，作为 data symbols 可能不受 -Bsymbolic 保护（-Bsymbolic
#       主要影响 PLT/函数调用，data symbols 通过 GOT 解析，某些 toolchain 版本下
#       仍然会被 interpose）。version script 的 "local: *" 才是终极保障。
#
# LEAK_SYMBOLS=ON 模式：
#   去掉全部 4 层符号隔离，NVSHMEM 符号以 GLOBAL 导出。
#   模拟生产环境中 libpaddle.so / libflashmaskv2.so 没有做符号隔离时的情况。
#   动态链接器会将两个 .so 的同名 NVSHMEM 符号解析到先加载的那份，
#   导致第二个 nvshmemx_init_attr 实际操作的是第一个 .so 的全局单例 → hang。
#   用法: cmake .. -DLEAK_SYMBOLS=ON
# ============================================================

# 使用从父级 CMakeLists.txt 继承的变量：
#   NVSHMEM_INCLUDE_DIR, NVSHMEM_LIB_DIR, GPU_ARCH,
#   COMMON_CUDA_FLAGS, nvshmem_static

option(LEAK_SYMBOLS "Disable symbol isolation to simulate production symbol leakage (reproduces hang)" OFF)

# ============================================================
# 公共设置
# ============================================================

if(LEAK_SYMBOLS)
    message(WARNING "LEAK_SYMBOLS=ON: all NVSHMEM symbols will be GLOBAL — "
                    "this simulates production symbol leakage and is expected to hang "
                    "when two libs init with different topologies")
    # 不隐藏符号，让 nvshmem 符号以 default visibility 导出
    set(DUAL_LIB_CUDA_FLAGS 
        ${COMMON_CUDA_FLAGS}
        -g                     # CUDA 调试信息
        -Xcompiler=-g          # 传递给 GCC 的调试信息
        -Xcompiler=-fvisibility=default
    )
else()
    # .so 内部编译选项：隐藏所有符号，仅显式导出 API
    set(DUAL_LIB_CUDA_FLAGS
        ${COMMON_CUDA_FLAGS}
        -Xcompiler=-fvisibility=hidden
    )
endif()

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
if(LEAK_SYMBOLS)
    # LEAK 模式：用 leak map，只导出 nvshmem 符号（模拟生产泄漏），
    # CUDA 内部符号保持 LOCAL（避免 fatbin 注册冲突导致 dlopen crash）。
    # 不加 -Bsymbolic，让 PLT 调用可以被 interpose。
    target_link_options(lib_a PRIVATE
        -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/lib_a_leak.map
    )
else()
    target_link_options(lib_a PRIVATE
        -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/lib_a.map
        -Wl,-Bsymbolic
        # -Wl,--exclude-libs,ALL
    )
endif()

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

if(LEAK_SYMBOLS)
    target_link_options(lib_b PRIVATE
        -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/lib_b_leak.map
    )
else()
    target_link_options(lib_b PRIVATE
        -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/lib_b.map
        -Wl,-Bsymbolic
        # -Wl,--exclude-libs,ALL
    )
endif()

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
        -g
        -Xcompiler=-g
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
# test_dlopen 可执行文件（dlopen 符号泄漏复现测试）
# ============================================================
# 关键区别：不链接 lib_a / lib_b，运行时用 dlopen(RTLD_GLOBAL) 加载。
# 这模拟了 Python 加载 .so 扩展的行为，能产生"部分 interpose"。
# 配合 LEAK_SYMBOLS=ON 构建的 .so 使用，预期第二个 init 会 hang。
#
# 用法：
#   cmake .. -DGPU_ARCH=80 -DLEAK_SYMBOLS=ON && make -j
#   cd build/dual_lib_test
#   mpirun -np 8 ./test_dlopen                     # 预期 hang
#   LIB_A_MODE=stride mpirun -np 8 ./test_dlopen   # 换拓扑试试
add_executable(test_dlopen test_dlopen.cpp)

target_include_directories(test_dlopen PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${MPI_CXX_INCLUDE_DIRS}
)

target_compile_options(test_dlopen PRIVATE
    -std=c++17 -g
)

# 只链接 MPI + CUDA + dl，不链接 lib_a / lib_b
target_link_libraries(test_dlopen PRIVATE
    MPI::MPI_CXX
    CUDA::cudart
    dl
)

set_target_properties(test_dlopen PROPERTIES
    # RPATH：确保 dlopen 能找到同目录的 .so
    BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}"
    INSTALL_RPATH "${CMAKE_CURRENT_BINARY_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
)

# test_dlopen 依赖 .so 的构建（但不链接它们）
add_dependencies(test_dlopen lib_a lib_b)

# ============================================================
# 运行目标（便捷）
# ============================================================
add_custom_target(run_dlopen
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${NP}
            $<TARGET_FILE:test_dlopen>
    DEPENDS test_dlopen
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    COMMENT "Running dlopen symbol-leak hang test with ${NP} processes"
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
