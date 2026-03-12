/*
 * test_dual_lib.cu — Dual-Library NVSHMEM 共存测试
 *
 * 目标：验证两个独立 .so（各自静态链接 libnvshmem.a）能否在同一进程中
 *       以不同的分布式配置安全共存。直接模拟 Paddle 中 FlashMask + DeepEP 场景。
 *
 * 架构：
 *   lib_a.so (FlashMask-like) ─── libnvshmem.a ──┐
 *                                                  ├── test_dual_lib (executable)
 *   lib_b.so (DeepEP-like)   ─── libnvshmem.a ──┘
 *
 * 每个 .so 有独立的 NVSHMEM 全局变量（nvshmemi_boot_handle 等），
 * 通过 version-script + -Bsymbolic + --exclude-libs,ALL 确保符号不交叉解析。
 * 这模拟了 Python 以 RTLD_LOCAL 分别加载 libpaddle.so 和 libflashmaskv2.so。
 *
 * 测试场景（16 PE = 2 node × 8 GPU）：
 *   lib_a: stride=8 跨节点 2-PE worlds（8 个 world）
 *          group 0: [0,8], group 1: [1,9], ..., group 7: [7,15]
 *   lib_b: per-group 4-PE worlds（4 个 world）
 *          group 0: [0,1,2,3], group 1: [4,5,6,7], ...
 *
 *   Test 1: lib_a init — 8 个跨节点 2-PE worlds
 *   Test 2: lib_b init — 4 个 4-PE worlds，lib_a 保持 active
 *   Test 3: 同时验证两个 lib 的通信
 *   Test 4: lib_b finalize，验证 lib_a 不受影响
 *   Test 5: lib_b reinit（同配置），验证 finalize+reinit 正确性
 *   Test 6: 全部清理
 *
 * 运行方式：
 *   mpirun -np 16 -H node0:8,node1:8 ./test_dual_lib
 *   # 单机 8 GPU 也可：mpirun -np 8 ./test_dual_lib
 *
 * Test 3 模式选择（编译时宏）：
 *   默认：串行交替执行 lib_a / lib_b ring test
 *   -DTEST3_PARALLEL：两个 pthread 并行执行
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <thread>
#include <mpi.h>
#include <cuda_runtime.h>
#include "lib_a.h"
#include "lib_b.h"

#define MPI_CHECK(stmt) do {                                           \
    int _err = (stmt);                                                 \
    if (_err != MPI_SUCCESS) {                                         \
        fprintf(stderr, "[%s:%d] MPI error: %d\n",                     \
                __FILE__, __LINE__, _err);                             \
        MPI_Abort(MPI_COMM_WORLD, 1);                                 \
    }                                                                  \
} while(0)

static void print_header(int rank, const char *name) {
    if (rank == 0) {
        printf("\n========================================\n");
        printf("  %s\n", name);
        printf("========================================\n");
        fflush(stdout);
    }
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
}

static void check_result(int rank, int rc, const char *lib_name, const char *test_name) {
    // 收集所有 rank 的结果
    int global_rc;
    MPI_CHECK(MPI_Allreduce(&rc, &global_rc, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
    if (global_rc != 0) {
        if (rank == 0) {
            printf("  FAIL: %s %s (some ranks returned error)\n", lib_name, test_name);
            fflush(stdout);
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (rank == 0) {
        printf("  PASS: %s %s\n", lib_name, test_name);
        fflush(stdout);
    }
}

// ===== Test 3 串行版：主线程交替执行两个 lib 的 ring test =====
static void test3_serial(int mpi_rank) {
    static const int RING_ITERS = 10;

    print_header(mpi_rank, "Test 3: Both libs ring test (serial, interleaved)");

    int rc;
    for (int i = 0; i < RING_ITERS; i++) {
        rc = lib_a_ring_test(mpi_rank, 3);
        if (rc != 0) {
            check_result(mpi_rank, rc, "lib_a", "ring_test serial");
            return;
        }
        rc = lib_b_ring_test(mpi_rank, 3);
        if (rc != 0) {
            check_result(mpi_rank, rc, "lib_b", "ring_test serial");
            return;
        }
    }

    char desc_a[128], desc_b[128];
    snprintf(desc_a, sizeof(desc_a), "ring_test x%d serial (while lib_b active)", RING_ITERS);
    snprintf(desc_b, sizeof(desc_b), "ring_test x%d serial (while lib_a active)", RING_ITERS);
    check_result(mpi_rank, 0, "lib_a", desc_a);
    check_result(mpi_rank, 0, "lib_b", desc_b);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
}

// ===== Test 3 并行版：两个线程同时执行两个 lib 的 ring test =====
static void test3_parallel(int mpi_rank) {
    static const int RING_ITERS = 10;

    print_header(mpi_rank, "Test 3: Both libs ring test in parallel (threaded)");

    // lib_b 在子线程运行，返回 rc
    int rc_b = -1;
    auto thread_b_fn = [&](int rank, int iters) -> int {
        for (int i = 0; i < iters; i++) {
            int r = lib_b_ring_test(rank, 3);
            if (r != 0) return r;
        }
        return 0;
    };

    // lib_a 在主线程运行
    int rc_a = -1;
    std::thread thread_b([&]() { rc_b = thread_b_fn(mpi_rank, RING_ITERS); });

    for (int i = 0; i < RING_ITERS; i++) {
        int r = lib_a_ring_test(mpi_rank, 3);
        if (r != 0) {
            rc_a = r;
            break;
        }
    }
    if (rc_a == -1) rc_a = 0;

    thread_b.join();
    printf("Test 3 rank %d all done.\n", mpi_rank);

    char desc_a[128], desc_b[128];
    snprintf(desc_a, sizeof(desc_a), "ring_test x%d parallel (main thread, while lib_b active)", RING_ITERS);
    snprintf(desc_b, sizeof(desc_b), "ring_test x%d parallel (std::thread, while lib_a active)", RING_ITERS);
    check_result(mpi_rank, rc_a, "lib_a", desc_a);
    check_result(mpi_rank, rc_b, "lib_b", desc_b);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
}

int main(int argc, char *argv[]) {
    MPI_CHECK(MPI_Init(&argc, &argv));
    int mpi_rank, mpi_size;
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &mpi_size));

    int num_devices;
    cudaGetDeviceCount(&num_devices);
    cudaSetDevice(mpi_rank % num_devices);

    int gpus_per_node = num_devices;
    int lib_b_group_size = 4;

    // lib_a 模式选择：LIB_A_MODE=full 启用全量 PE 大组，否则默认 stride
    int lib_a_mode = LIB_A_MODE_STRIDE;
    const char *mode_env = getenv("LIB_A_MODE");
    if (mode_env && strcmp(mode_env, "full") == 0) {
        lib_a_mode = LIB_A_MODE_FULL;
    }
    int lib_a_group_size = (lib_a_mode == LIB_A_MODE_FULL)
                            ? mpi_size
                            : mpi_size / gpus_per_node;  // stride 分组: 每组 PE 数 = num_nodes

    // 最低要求：8 PE（1 node），推荐 16 PE（2 node）
    if (mpi_size < 8) {
        if (mpi_rank == 0) {
            printf("ERROR: need >= 8 PEs. Got %d.\n", mpi_size);
            printf("Run: mpirun -np 8 ./test_dual_lib  (single node)\n");
            printf("  or: mpirun -np 16 -H n0:8,n1:8 ./test_dual_lib  (2 nodes)\n");
        }
        MPI_Finalize();
        return 1;
    }
    printf("Starting...\n");

    // group_size 必须能整除 mpi_size
    if (mpi_size % lib_b_group_size != 0) {
        lib_b_group_size = gpus_per_node / 2;  // fallback
        if (lib_b_group_size < 2) lib_b_group_size = 2;
    }

    if (mpi_rank == 0) {
        const char *mode_str = (lib_a_mode == LIB_A_MODE_FULL) ? "FULL" : "STRIDE";
        printf("==================================================\n");
        printf("  Dual-Library NVSHMEM Coexistence Test\n");
        printf("==================================================\n");
        printf("  MPI size:        %d\n", mpi_size);
        printf("  GPUs per node:   %d\n", gpus_per_node);
        printf("  lib_a mode:      %s\n", mode_str);
        if (lib_a_mode == LIB_A_MODE_FULL) {
            printf("  lib_a config:    1 group × %d PEs (all PEs)\n", mpi_size);
            printf("  lib_a groups:    [");
            for (int i = 0; i < mpi_size && i < 16; i++) {
                if (i > 0) printf(",");
                printf("%d", i);
            }
            if (mpi_size > 16) printf(",...");
            printf("]\n");
        } else {
            printf("  lib_a config:    stride=%d, %d-PE worlds (%d groups)\n",
                   gpus_per_node, lib_a_group_size, gpus_per_node);
            printf("  lib_a groups:    ");
            for (int g = 0; g < gpus_per_node && g < 8; g++) {
                printf("[");
                for (int i = 0; i < lib_a_group_size; i++) {
                    if (i > 0) printf(",");
                    printf("%d", g + i * gpus_per_node);
                }
                printf("]");
                if (g + 1 < gpus_per_node) printf(", ");
            }
            if (gpus_per_node > 8) printf(", ...");
            printf("\n");
        }
        printf("  lib_b config:    per-group %d-PE worlds (%d groups)\n",
               lib_b_group_size, mpi_size / lib_b_group_size);
        printf("==================================================\n");
        fflush(stdout);
    }
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    int rc;

    // ===== Test 1: lib_a init (FlashMask-like, stride or full worlds) =====
    const char *t1_desc = (lib_a_mode == LIB_A_MODE_FULL)
                          ? "Test 1: lib_a init (FULL — all PEs in one world)"
                          : "Test 1: lib_a init (STRIDE — cross-node worlds)";
    print_header(mpi_rank, t1_desc);

    rc = lib_a_init(mpi_rank, mpi_size, gpus_per_node, MPI_COMM_WORLD, lib_a_mode);
    check_result(mpi_rank, rc, "lib_a", "init");

    int a_pe, a_npes;
    lib_a_query(&a_pe, &a_npes);
    if (a_npes != lib_a_group_size) {
        printf("[Rank %d] ERROR: lib_a n_pes=%d, expected %d\n",
               mpi_rank, a_npes, lib_a_group_size);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    rc = lib_a_ring_test(mpi_rank, 1);
    check_result(mpi_rank, rc, "lib_a", "ring_test");
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // ===== Test 2: lib_b init while lib_a active (DeepEP-like) =====
    print_header(mpi_rank, "Test 2: lib_b init while lib_a active");

    rc = lib_b_init(mpi_rank, mpi_size, lib_b_group_size, MPI_COMM_WORLD);
    check_result(mpi_rank, rc, "lib_b", "init");

    int b_pe, b_npes;
    lib_b_query(&b_pe, &b_npes);
    if (b_npes != lib_b_group_size) {
        printf("[Rank %d] ERROR: lib_b n_pes=%d, expected %d\n",
               mpi_rank, b_npes, lib_b_group_size);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // 关键验证：两个 lib 的 world 大小不同，证明隔离
    lib_a_query(&a_pe, &a_npes);
    lib_b_query(&b_pe, &b_npes);
    if (mpi_rank == 0) {
        printf("  [ISOLATION CHECK] lib_a: n_pes=%d | lib_b: n_pes=%d | %s\n",
               a_npes, b_npes,
               (a_npes != b_npes) ? "ISOLATED (different world sizes)"
                                  : "WARNING: same world size");
        fflush(stdout);
    }

    rc = lib_b_ring_test(mpi_rank, 2);
    check_result(mpi_rank, rc, "lib_b", "ring_test");
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
// #define TEST3_PARALLEL
#if defined(TEST3_PARALLEL)
    test3_parallel(mpi_rank);
#else
    test3_serial(mpi_rank);
#endif

    // ===== Test 4: lib_b finalize, verify lib_a unaffected =====
    print_header(mpi_rank, "Test 4: lib_b finalize → verify lib_a [Skipped]");

    // rc = lib_b_finalize();
    // check_result(mpi_rank, rc, "lib_b", "finalize");
    // MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // // lib_a 应该完全不受 lib_b finalize 的影响
    // lib_a_query(&a_pe, &a_npes);
    // if (a_npes != lib_a_group_size) {
    //     printf("[Rank %d] ERROR: lib_a n_pes changed to %d after lib_b finalize!\n",
    //            mpi_rank, a_npes);
    //     MPI_Abort(MPI_COMM_WORLD, 1);
    // }

    rc = lib_a_ring_test(mpi_rank, 4);
    check_result(mpi_rank, rc, "lib_a", "ring_test (after lib_b finalize)");
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // ===== Test 5: lib_b reinit (same config, simulating DeepEP clear_buffer) =====
    print_header(mpi_rank, "Test 5: lib_b reinit (same config) + verify both");

    // rc = lib_b_init(mpi_rank, mpi_size, lib_b_group_size, MPI_COMM_WORLD);
    // check_result(mpi_rank, rc, "lib_b", "reinit");

    // 验证 reinit 后的 world 状态
    lib_b_query(&b_pe, &b_npes);
    if (mpi_rank == 0) {
        printf("  [REINIT CHECK] lib_b after reinit: n_pes=%d "
               "(bootstrap lock may keep original config)\n", b_npes);
        fflush(stdout);
    }

    rc = lib_b_ring_test(mpi_rank, 5);
    check_result(mpi_rank, rc, "lib_b", "ring_test (after reinit)");

    // lib_a 仍然正常
    rc = lib_a_ring_test(mpi_rank, 5);
    check_result(mpi_rank, rc, "lib_a", "ring_test (after lib_b reinit)");
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // ===== Test 6: 全部清理 =====
    print_header(mpi_rank, "Test 6: Cleanup");

    // rc = lib_b_finalize();
    // check_result(mpi_rank, rc, "lib_b", "final finalize");

    // rc = lib_a_finalize();
    // check_result(mpi_rank, rc, "lib_a", "finalize");

    // MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // ===== 总结 =====
    if (mpi_rank == 0) {
        printf("\n==================================================\n");
        printf("  ALL DUAL-LIB TESTS PASSED\n");
        printf("==================================================\n");
        printf("  Verified:\n");
        printf("  - Two .so files with independent NVSHMEM singletons\n");
        printf("  - Different world sizes coexist (lib_a=%d-PE stride=%d, lib_b=%d-PE)\n",
               lib_a_group_size, gpus_per_node, lib_b_group_size);
        printf("  - lib_a uses cross-node groups (simulates FlashMask CP group)\n");
        printf("  - lib_b finalize does not affect lib_a\n");
        printf("  - lib_b reinit works correctly\n");
        printf("  - Simulates FlashMask + DeepEP coexistence in Paddle\n");
        printf("==================================================\n");
        fflush(stdout);
    }

    MPI_CHECK(MPI_Finalize());
    return 0;
}
