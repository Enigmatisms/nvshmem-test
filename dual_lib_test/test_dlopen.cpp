/*
 * test_dlopen.cpp — 用 dlopen 复现 NVSHMEM 符号泄漏导致的 Hang
 *
 * 核心思路：
 *   test_dual_lib 直接链接 lib_a.so / lib_b.so（ELF 直接链接），
 *   动态链接器在 main() 之前就把所有同名符号一致地解析到先加载的 .so，
 *   导致第二个 init 被直接跳过（看到 already initialized）→ segfault 而非 hang。
 *
 *   本测试用 dlopen(RTLD_GLOBAL) 模拟 Python 加载 .so 的行为：
 *   - 先 dlopen lib_b.so (DeepEP)，RTLD_GLOBAL 让符号全局可见
 *   - 再 dlopen lib_a.so (FlashMask)，部分符号被 interpose
 *   - lib_b init 成功（子组拓扑）
 *   - lib_a init 时由于部分 interpose 导致状态混乱 → HANG
 *
 * 前提：
 *   两个 .so 必须以 LEAK_SYMBOLS=ON 构建（不做符号隔离）。
 *   cmake .. -DGPU_ARCH=80 -DLEAK_SYMBOLS=ON
 *
 * 运行：
 *   mpirun -np 8  ./test_dlopen              # 单机 8 GPU
 *   mpirun -np 16 -H n0:8,n1:8 ./test_dlopen # 双机
 *
 * 预期结果：
 *   lib_b init 正常完成
 *   lib_a init hang（或 segfault/异常）—— 证明符号泄漏是根因
 *
 * 对比：
 *   如果两个 .so 用默认构建（符号隔离），本测试也能跑通，两个 init 都正常。
 *   这进一步验证：加上符号隔离就能修复问题。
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

    // .so 路径：默认同目录，可通过 LIB_DIR 环境变量指定
    const char *lib_dir = getenv("LIB_DIR");
    char lib_a_path[512], lib_b_path[512];
    snprintf(lib_a_path, sizeof(lib_a_path), "/root/paddlejob/share-storage/gpfs/system-public/heqianyue/test_shmem/nvshmem_tests/build/dual_lib_test/liblib_a.so");
    snprintf(lib_b_path, sizeof(lib_b_path), "/root/paddlejob/share-storage/gpfs/system-public/heqianyue/test_shmem/nvshmem_tests/build/dual_lib_test/liblib_b.so");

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
        printf("  Loading order:   lib_b FIRST (DeepEP), lib_a SECOND (FlashMask)\n");
        printf("==================================================\n\n");
        fflush(stdout);
    }
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // ================================================================
    // Step 1: dlopen — 模拟 Python 的 import 顺序
    //   先加载 lib_b (DeepEP/libpaddle.so)，用 RTLD_GLOBAL
    //   再加载 lib_a (FlashMask/libflashmaskv2.so)，用 RTLD_GLOBAL
    //   RTLD_GLOBAL 让 .so 的 GLOBAL 符号进入全局符号表
    // ================================================================
    if (mpi_rank == 0) {
        printf("[Step 1] dlopen lib_b.so with RTLD_GLOBAL | RTLD_NOW ...\n");
        fflush(stdout);
    }
    void *hb = load_lib(lib_b_path, RTLD_GLOBAL | RTLD_NOW);

    if (mpi_rank == 0) {
        printf("[Step 1] dlopen lib_a.so with RTLD_GLOBAL | RTLD_NOW ...\n");
        fflush(stdout);
    }
    void *ha = load_lib(lib_a_path, RTLD_GLOBAL | RTLD_NOW);

    if (mpi_rank == 0) {
        printf("[Step 1] dlopen OK. Resolving symbols ...\n");
        fflush(stdout);
    }

    // ================================================================
    // Step 2: dlsym — 获取函数指针
    // ================================================================
    auto fn_b_init      = load_sym<lib_b_init_fn>(hb, "lib_b_init");
    auto fn_b_ring_test = load_sym<lib_b_ring_test_fn>(hb, "lib_b_ring_test");
    auto fn_b_query     = load_sym<lib_b_query_fn>(hb, "lib_b_query");
    auto fn_b_finalize  = load_sym<lib_b_finalize_fn>(hb, "lib_b_finalize");

    auto fn_a_init      = load_sym<lib_a_init_fn>(ha, "lib_a_init");
    auto fn_a_ring_test = load_sym<lib_a_ring_test_fn>(ha, "lib_a_ring_test");
    auto fn_a_hang_test = load_sym<lib_a_hang_test_fn>(ha, "lib_a_hang_test");
    auto fn_a_query     = load_sym<lib_a_query_fn>(ha, "lib_a_query");
    auto fn_a_finalize  = load_sym<lib_a_finalize_fn>(ha, "lib_a_finalize");

    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // ================================================================
    // Step 3: lib_b init FIRST（模拟 DeepEP 先初始化）
    // ================================================================
    if (mpi_rank == 0) {
        printf("\n[Step 3] lib_b init (DeepEP-like, group_size=%d) ...\n",
               lib_b_group_size);
        fflush(stdout);
    }
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    int rc = fn_b_init(mpi_rank, mpi_size, lib_b_group_size, MPI_COMM_WORLD);
    int global_rc;
    MPI_CHECK(MPI_Allreduce(&rc, &global_rc, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
    if (global_rc != 0) {
        if (mpi_rank == 0) printf("  FAIL: lib_b init\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (mpi_rank == 0) {
        printf("  PASS: lib_b init\n");
        fflush(stdout);
    }

    // ================================================================
    // Step 4: lib_a init SECOND（模拟 FlashMask 后初始化）
    //   如果符号泄漏，这里预期 HANG 或异常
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
        if (mpi_rank == 0) printf("  FAIL: lib_a init\n");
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
    // Step 5b: Hang reproduction test
    //   lib_a 用 expected_npes = mpi_size（lib_a 期望的 world size）做通信。
    //   如果符号泄漏导致实际 NVSHMEM world 只有 lib_b 的子组大小，
    //   lib_a 向不存在的 PE 做 put → HANG。
    //
    //   LEAK_SYMBOLS=ON:  expected(16) > actual(4) → HANG（复现生产问题）
    //   LEAK_SYMBOLS=OFF: expected(16) == actual(16) → PASS
    // ================================================================
    int lib_a_expected_npes = (lib_a_mode == LIB_A_MODE_FULL) ? mpi_size : mpi_size / gpus_per_node;
    if (mpi_rank == 0) {
        printf("\n[Step 5b] Hang test: lib_a communicates with expected_npes=%d ...\n",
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
    // Step 6: ring test 验证通信
    // ================================================================
    if (mpi_rank == 0) {
        printf("\n[Step 6] Ring test ...\n");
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

    static constexpr bool should_finalize_and_close = false;
    if constexpr (should_finalize_and_close) {
        // ================================================================
        // Cleanup: finalize BEFORE dlclose
        //   nvshmem 内部有 atexit(bootstrap_finalize) 回调指向 .so 代码段。
        //   如果不先 finalize 就 dlclose，.so text/data 被 munmap 后
        //   atexit handler 变成 dangling pointer → 进程退出时 segfault。
        //   finalize 顺序：先 init 的后 finalize（栈式清理）。
        //   不过我发现, finalize 会直接报错 crash。与 FlashMask 一样，我们貌似无法手动
        // ================================================================
        MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
        fn_a_finalize();
        MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
        fn_b_finalize();
        MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

        dlclose(ha);
        dlclose(hb);

    }


    MPI_CHECK(MPI_Finalize());
    return 0;
}


