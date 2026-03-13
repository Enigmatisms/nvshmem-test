/*
 * test_dlopen.cpp — 用 dlopen 复现 NVSHMEM 符号泄漏导致的 Hang
 *
 * 核心思路：模拟线上 Python 加载 .so 的真实时序：
 *
 *   1. dlopen lib_b.so (DeepEP / libpaddle.so)
 *   2. lib_b init — 此时只有一个 .so，CUDA 注册表干净 → 成功
 *   3. dlopen lib_a.so (FlashMask / libflashmaskv2.so)
 *      → 如果 LEAK_SYMBOLS=ON，nvshmem 符号 interpose，CUDA device shadow 冲突
 *   4. lib_a init — CUDA device state 被污染 → HANG 或 crash
 *
 * 这与线上一致：
 *   import paddle → DeepEP init OK → flashmaskv2 加载 → FlashMask init HANG
 *
 * 前提：
 *   LEAK_SYMBOLS=ON 构建复现 hang；LEAK_SYMBOLS=OFF 构建验证修复。
 *   cmake .. -DGPU_ARCH=80 -DLEAK_SYMBOLS=ON
 *
 * 运行：
 *   mpirun -np 8  ./test_dlopen              # 单机 8 GPU
 *   mpirun -np 16 -H n0:8,n1:8 ./test_dlopen # 双机
 *
 * 预期结果 (LEAK_SYMBOLS=ON):
 *   lib_b init 正常完成
 *   lib_a init hang（或 crash）—— 证明符号泄漏是根因
 *
 * 预期结果 (LEAK_SYMBOLS=OFF):
 *   lib_b init 正常，lib_a init 正常，ring test 全部通过
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mpi.h>
#include <cuda_runtime.h>

#define LIB_A_MODE_STRIDE 0
#define LIB_A_MODE_FULL   1

// 函数指针类型（与 lib_a.h / lib_b.h 的 extern "C" 签名对应）
typedef int  (*lib_a_init_fn)(int, int, int, MPI_Comm, int);
typedef int  (*lib_a_ring_test_fn)(int, int);
typedef int  (*lib_a_hang_test_fn)(int, int);
typedef void (*lib_a_query_fn)(int*, int*);
typedef int  (*lib_a_finalize_fn)(void);

typedef int  (*lib_b_init_fn)(int, int, int, MPI_Comm);
typedef int  (*lib_b_ring_test_fn)(int, int);
typedef void (*lib_b_query_fn)(int*, int*);
typedef int  (*lib_b_finalize_fn)(void);

#define MPI_CHECK(stmt) do {                                \
    int _err = (stmt);                                      \
    if (_err != MPI_SUCCESS) {                              \
        fprintf(stderr, "[%s:%d] MPI error: %d\n",          \
                __FILE__, __LINE__, _err);                  \
        MPI_Abort(MPI_COMM_WORLD, 1);                      \
    }                                                       \
} while(0)

static void *load_lib(const char *path, int flags) {
    void *handle = dlopen(path, flags);
    if (!handle) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", path, dlerror());
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return handle;
}

template<typename T>
static T load_sym(void *handle, const char *name) {
    dlerror();  // clear
    T fn = (T)dlsym(handle, name);
    const char *err = dlerror();
    if (err) {
        fprintf(stderr, "dlsym(%s) failed: %s\n", name, err);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return fn;
}

int main(int argc, char *argv[]) {
    printf("Main starts...\n");
    MPI_CHECK(MPI_Init(&argc, &argv));
    int mpi_rank, mpi_size;
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &mpi_size));

    int num_devices;
    cudaGetDeviceCount(&num_devices);
    cudaSetDevice(mpi_rank % num_devices);

    int gpus_per_node = num_devices;

    if (mpi_size < 8) {
        if (mpi_rank == 0)
            printf("ERROR: need >= 8 PEs. Got %d.\n", mpi_size);
        MPI_Finalize();
        return 1;
    }

    // lib_a 默认 FULL 模式（全量 PE），可通过 LIB_A_MODE=stride 切换
    int lib_a_mode = LIB_A_MODE_FULL;
    const char *mode_env = getenv("LIB_A_MODE");
    if (mode_env && strcmp(mode_env, "stride") == 0)
        lib_a_mode = LIB_A_MODE_STRIDE;

    int lib_b_group_size = 4;
    if (mpi_size % lib_b_group_size != 0) {
        lib_b_group_size = gpus_per_node / 2;
        if (lib_b_group_size < 2) lib_b_group_size = 2;
    }

    // .so 路径：优先使用 LIB_DIR 环境变量，否则用硬编码路径
    const char *lib_dir = getenv("LIB_DIR");
    char lib_a_path[512], lib_b_path[512];
    if (lib_dir) {
        snprintf(lib_a_path, sizeof(lib_a_path), "%s/liblib_a.so", lib_dir);
        snprintf(lib_b_path, sizeof(lib_b_path), "%s/liblib_b.so", lib_dir);
    } else {
        snprintf(lib_a_path, sizeof(lib_a_path), "/root/paddlejob/share-storage/gpfs/system-public/heqianyue/test_shmem/nvshmem_tests/build/dual_lib_test/liblib_a.so");
        snprintf(lib_b_path, sizeof(lib_b_path), "/root/paddlejob/share-storage/gpfs/system-public/heqianyue/test_shmem/nvshmem_tests/build/dual_lib_test/liblib_b.so");
    }

    if (mpi_rank == 0) {
        const char *mode_str = (lib_a_mode == LIB_A_MODE_FULL) ? "FULL" : "STRIDE";
        printf("==================================================\n");
        printf("  dlopen Symbol-Leak Hang Reproduction Test\n");
        printf("==================================================\n");
        printf("  MPI size:        %d\n", mpi_size);
        printf("  GPUs per node:   %d\n", gpus_per_node);
        printf("  lib_a mode:      %s\n", mode_str);
        printf("  lib_b group:     %d PEs per group\n", lib_b_group_size);
        printf("  lib_a path:      %s\n", lib_a_path);
        printf("  lib_b path:      %s\n", lib_b_path);
        printf("  Timeline:        lib_b LOAD+INIT first, then lib_a LOAD+INIT\n");
        printf("==================================================\n\n");
        fflush(stdout);
    }
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // ================================================================
    // Step 1: dlopen lib_b ONLY（模拟 import paddle）
    //   此时进程中只有一个含 nvshmem 的 .so，CUDA 注册表干净
    // ================================================================
    if (mpi_rank == 0) {
        printf("[Step 1] dlopen lib_b.so (DeepEP) with RTLD_GLOBAL | RTLD_NOW ...\n");
        fflush(stdout);
    }
    void *hb = load_lib(lib_b_path, RTLD_GLOBAL | RTLD_NOW);

    auto fn_b_init      = load_sym<lib_b_init_fn>(hb, "lib_b_init");
    auto fn_b_ring_test = load_sym<lib_b_ring_test_fn>(hb, "lib_b_ring_test");
    auto fn_b_query     = load_sym<lib_b_query_fn>(hb, "lib_b_query");
    auto fn_b_finalize  = load_sym<lib_b_finalize_fn>(hb, "lib_b_finalize");

    if (mpi_rank == 0) {
        printf("[Step 1] lib_b.so loaded OK, symbols resolved.\n");
        fflush(stdout);
    }

    // ================================================================
    // Step 2: lib_b init（模拟 DeepEP 先初始化）
    //   lib_a 还没加载，不存在符号冲突，预期成功
    // ================================================================
    if (mpi_rank == 0) {
        printf("\n[Step 2] lib_b init (DeepEP-like, group_size=%d) ...\n",
               lib_b_group_size);
        printf("  (lib_a not loaded yet — no symbol conflict possible)\n");
        fflush(stdout);
    }
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    int rc = fn_b_init(mpi_rank, mpi_size, lib_b_group_size, MPI_COMM_WORLD);
    int global_rc;
    MPI_CHECK(MPI_Allreduce(&rc, &global_rc, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
    if (global_rc != 0) {
        if (mpi_rank == 0) printf("  FAIL: lib_b init (rc=%d)\n", global_rc);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (mpi_rank == 0) {
        printf("  PASS: lib_b init\n");
        fflush(stdout);
    }

    // lib_b ring test — 验证 lib_b 自身通信正常
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    rc = fn_b_ring_test(mpi_rank, 1);
    MPI_CHECK(MPI_Allreduce(&rc, &global_rc, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
    if (mpi_rank == 0)
        printf("  lib_b ring_test: %s\n", global_rc == 0 ? "PASS" : "FAIL");

    // ================================================================
    // Step 3: dlopen lib_a（模拟 FlashMask .so 加载）
    //   如果 LEAK_SYMBOLS=ON:
    //     lib_a 的 nvshmem GLOBAL 符号与 lib_b 的冲突
    //     __cudaRegisterVar 用相同 host shadow 注册第二个 fatbin → 污染
    //   如果 LEAK_SYMBOLS=OFF:
    //     lib_a 的 nvshmem 符号全部 LOCAL，无冲突
    // ================================================================
    if (mpi_rank == 0) {
        printf("\n[Step 3] dlopen lib_a.so (FlashMask) with RTLD_GLOBAL | RTLD_NOW ...\n");
        printf("  >>> If LEAK_SYMBOLS=ON, CUDA device var registration will conflict <<<\n");
        fflush(stdout);
    }
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    void *ha = load_lib(lib_a_path, RTLD_GLOBAL | RTLD_NOW);

    auto fn_a_init      = load_sym<lib_a_init_fn>(ha, "lib_a_init");
    auto fn_a_ring_test = load_sym<lib_a_ring_test_fn>(ha, "lib_a_ring_test");
    auto fn_a_hang_test = load_sym<lib_a_hang_test_fn>(ha, "lib_a_hang_test");
    auto fn_a_query     = load_sym<lib_a_query_fn>(ha, "lib_a_query");
    auto fn_a_finalize  = load_sym<lib_a_finalize_fn>(ha, "lib_a_finalize");

    if (mpi_rank == 0) {
        printf("[Step 3] lib_a.so loaded OK, symbols resolved.\n");
        fflush(stdout);
    }

    // ================================================================
    // Step 4: lib_a init（模拟 FlashMask 后初始化）
    //   LEAK_SYMBOLS=ON: 预期 HANG 或 crash（CUDA device state 被污染）
    //   LEAK_SYMBOLS=OFF: 预期成功
    // ================================================================
    if (mpi_rank == 0) {
        const char *mode_str = (lib_a_mode == LIB_A_MODE_FULL) ? "FULL" : "STRIDE";
        printf("\n[Step 4] lib_a init (FlashMask-like, mode=%s) ...\n", mode_str);
        printf("  >>> If symbols are leaked, this will HANG or crash <<<\n");
        fflush(stdout);
    }
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    rc = fn_a_init(mpi_rank, mpi_size, gpus_per_node, MPI_COMM_WORLD, lib_a_mode);
    MPI_CHECK(MPI_Allreduce(&rc, &global_rc, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
    if (global_rc != 0) {
        if (mpi_rank == 0) printf("  FAIL: lib_a init (rc=%d)\n", global_rc);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (mpi_rank == 0) {
        printf("  PASS: lib_a init\n");
        fflush(stdout);
    }

    // ================================================================
    // Step 5: 验证两个 lib 的 world 状态
    // ================================================================
    int a_pe, a_npes, b_pe, b_npes;
    fn_a_query(&a_pe, &a_npes);
    fn_b_query(&b_pe, &b_npes);
    if (mpi_rank == 0) {
        printf("\n[Step 5] Query results:\n");
        printf("  lib_a: my_pe=%d, n_pes=%d\n", a_pe, a_npes);
        printf("  lib_b: my_pe=%d, n_pes=%d\n", b_pe, b_npes);
        printf("  Isolation: %s\n",
               (a_npes != b_npes) ? "OK (different world sizes)"
                                  : "BROKEN (same world size — symbols shared!)");
        fflush(stdout);
    }

    // ================================================================
    // Step 6: Hang reproduction test
    //   lib_a 用 expected_npes = mpi_size（来自 MPI，不受 interpose 影响）
    //   如果符号泄漏导致实际 NVSHMEM world 只有 lib_b 的子组大小，
    //   lib_a 向不存在的 PE 做 put → HANG
    //
    //   LEAK_SYMBOLS=ON:  expected(16) > actual(4) → HANG
    //   LEAK_SYMBOLS=OFF: expected(16) == actual(16) → PASS
    // ================================================================
    int lib_a_expected_npes = (lib_a_mode == LIB_A_MODE_FULL) ? mpi_size : mpi_size / gpus_per_node;
    if (mpi_rank == 0) {
        printf("\n[Step 6] Hang test: lib_a communicates with expected_npes=%d ...\n",
               lib_a_expected_npes);
        printf("  actual n_pes=%d (from query)\n", a_npes);
        if (a_npes < lib_a_expected_npes)
            printf("  >>> MISMATCH: actual(%d) < expected(%d) → will HANG <<<\n",
                   a_npes, lib_a_expected_npes);
        else
            printf("  OK: actual(%d) >= expected(%d) → should pass\n",
                   a_npes, lib_a_expected_npes);
        fflush(stdout);
    }
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    rc = fn_a_hang_test(mpi_rank, lib_a_expected_npes);
    MPI_CHECK(MPI_Allreduce(&rc, &global_rc, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
    if (mpi_rank == 0)
        printf("  lib_a hang_test: %s\n", global_rc == 0 ? "PASS (no hang)" : "FAIL");

    // ================================================================
    // Step 7: ring test 验证通信
    // ================================================================
    if (mpi_rank == 0) {
        printf("\n[Step 7] Ring test ...\n");
        fflush(stdout);
    }
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    rc = fn_b_ring_test(mpi_rank, 1);
    MPI_CHECK(MPI_Allreduce(&rc, &global_rc, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
    if (mpi_rank == 0)
        printf("  lib_b ring_test: %s\n", global_rc == 0 ? "PASS" : "FAIL");

    rc = fn_a_ring_test(mpi_rank, 1);
    MPI_CHECK(MPI_Allreduce(&rc, &global_rc, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
    if (mpi_rank == 0)
        printf("  lib_a ring_test: %s\n", global_rc == 0 ? "PASS" : "FAIL");

    // ================================================================
    // Summary
    // ================================================================
    if (mpi_rank == 0) {
        printf("\n==================================================\n");
        printf("  TEST COMPLETED (no hang)\n");
        printf("==================================================\n");
        printf("  If LEAK_SYMBOLS=ON and you reached here,\n");
        printf("  the symbol leak did NOT cause a hang in this config.\n");
        printf("  Try different group topologies or loading orders.\n");
        printf("==================================================\n");
        fflush(stdout);
    }

    // 不做 finalize 和 dlclose — 见 SKILL.md Section 4 说明:
    // nvshmem 的 atexit(bootstrap_finalize) 指向 .so 代码段，
    // dlclose 后变成 dangling pointer → segfault。
    // 让进程退出自行清理，与线上 Python 行为一致。

    MPI_CHECK(MPI_Finalize());
    return 0;
}
