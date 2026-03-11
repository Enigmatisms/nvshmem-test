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
 * 通过 -Bsymbolic + --exclude-libs,ALL 确保符号不交叉解析。
 * 这模拟了 Python 以 RTLD_LOCAL 分别加载 libpaddle.so 和 libflashmaskv2.so。
 *
 * 测试场景（16 PE = 2 node × 8 GPU）：
 *   Test 1: lib_a init — per-node 8-PE worlds（2 个 world）
 *   Test 2: lib_b init — per-group 4-PE worlds（4 个 world），lib_a 保持 active
 *   Test 3: 同时验证两个 lib 的通信
 *   Test 4: lib_b finalize，验证 lib_a 不受影响
 *   Test 5: lib_b reinit（同配置），验证 bootstrap lock 下的 reinit 正确性
 *   Test 6: 全部清理
 *
 * 运行方式：
 *   mpirun -np 16 -H node0:8,node1:8 ./test_dual_lib
 *   # 单机 8 GPU 也可：mpirun -np 8 ./test_dual_lib
 */

#include <cstdio>
#include <cstdlib>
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

    // group_size 必须能整除 mpi_size
    if (mpi_size % lib_b_group_size != 0) {
        lib_b_group_size = gpus_per_node / 2;  // fallback
        if (lib_b_group_size < 2) lib_b_group_size = 2;
    }

    if (mpi_rank == 0) {
        printf("==================================================\n");
        printf("  Dual-Library NVSHMEM Coexistence Test\n");
        printf("==================================================\n");
        printf("  MPI size:        %d\n", mpi_size);
        printf("  GPUs per node:   %d\n", gpus_per_node);
        printf("  lib_a config:    per-node %d-PE worlds\n", gpus_per_node);
        printf("  lib_b config:    per-group %d-PE worlds\n", lib_b_group_size);
        printf("  Total worlds:    lib_a=%d, lib_b=%d\n",
               mpi_size / gpus_per_node, mpi_size / lib_b_group_size);
        printf("==================================================\n");
        fflush(stdout);
    }
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    int rc;

    // ===== Test 1: lib_a init (FlashMask-like, per-node worlds) =====
    print_header(mpi_rank, "Test 1: lib_a init (per-node worlds)");

    rc = lib_a_init(mpi_rank, mpi_size, gpus_per_node, MPI_COMM_WORLD);
    check_result(mpi_rank, rc, "lib_a", "init");

    int a_pe, a_npes;
    lib_a_query(&a_pe, &a_npes);
    if (a_npes != gpus_per_node) {
        printf("[Rank %d] ERROR: lib_a n_pes=%d, expected %d\n",
               mpi_rank, a_npes, gpus_per_node);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    rc = lib_a_ring_test(mpi_rank);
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

    rc = lib_b_ring_test(mpi_rank);
    check_result(mpi_rank, rc, "lib_b", "ring_test");
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // ===== Test 3: 同时验证两个 lib 的通信 =====
    print_header(mpi_rank, "Test 3: Both libs ring test simultaneously");

    rc = lib_a_ring_test(mpi_rank);
    check_result(mpi_rank, rc, "lib_a", "ring_test (while lib_b active)");

    rc = lib_b_ring_test(mpi_rank);
    check_result(mpi_rank, rc, "lib_b", "ring_test (while lib_a active)");
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // ===== Test 4: lib_b finalize, verify lib_a unaffected =====
    print_header(mpi_rank, "Test 4: lib_b finalize → verify lib_a");

    rc = lib_b_finalize();
    check_result(mpi_rank, rc, "lib_b", "finalize");
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // lib_a 应该完全不受 lib_b finalize 的影响
    lib_a_query(&a_pe, &a_npes);
    if (a_npes != gpus_per_node) {
        printf("[Rank %d] ERROR: lib_a n_pes changed to %d after lib_b finalize!\n",
               mpi_rank, a_npes);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    rc = lib_a_ring_test(mpi_rank);
    check_result(mpi_rank, rc, "lib_a", "ring_test (after lib_b finalize)");
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // ===== Test 5: lib_b reinit (same config, simulating DeepEP clear_buffer) =====
    print_header(mpi_rank, "Test 5: lib_b reinit (same config) + verify both");

    rc = lib_b_init(mpi_rank, mpi_size, lib_b_group_size, MPI_COMM_WORLD);
    check_result(mpi_rank, rc, "lib_b", "reinit");

    // 验证 reinit 后的 world 状态
    lib_b_query(&b_pe, &b_npes);
    if (mpi_rank == 0) {
        printf("  [REINIT CHECK] lib_b after reinit: n_pes=%d "
               "(bootstrap lock may keep original config)\n", b_npes);
        fflush(stdout);
    }

    rc = lib_b_ring_test(mpi_rank);
    check_result(mpi_rank, rc, "lib_b", "ring_test (after reinit)");

    // lib_a 仍然正常
    rc = lib_a_ring_test(mpi_rank);
    check_result(mpi_rank, rc, "lib_a", "ring_test (after lib_b reinit)");
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // ===== Test 6: 全部清理 =====
    print_header(mpi_rank, "Test 6: Cleanup");

    rc = lib_b_finalize();
    check_result(mpi_rank, rc, "lib_b", "final finalize");

    rc = lib_a_finalize();
    check_result(mpi_rank, rc, "lib_a", "finalize");

    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // ===== 总结 =====
    if (mpi_rank == 0) {
        printf("\n==================================================\n");
        printf("  ALL DUAL-LIB TESTS PASSED\n");
        printf("==================================================\n");
        printf("  Verified:\n");
        printf("  - Two .so files with independent NVSHMEM singletons\n");
        printf("  - Different world sizes coexist (lib_a=%d-PE, lib_b=%d-PE)\n",
               gpus_per_node, lib_b_group_size);
        printf("  - lib_b finalize does not affect lib_a\n");
        printf("  - lib_b reinit works with bootstrap lock\n");
        printf("  - Simulates FlashMask + DeepEP coexistence in Paddle\n");
        printf("==================================================\n");
        fflush(stdout);
    }

    MPI_CHECK(MPI_Finalize());
    return 0;
}
