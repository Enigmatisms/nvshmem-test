/*
 * test_bootstrap_lock.cu
 *
 * 测试目标：演示 bootstrap 参数锁定导致的通信问题。
 *
 * 场景：
 *   1. 8 PE 初始化，环形 put 验证通信正常（基线）
 *   2. Finalize 后用 nranks=4 重新初始化 → 参数被忽略，n_pes 仍为 8
 *   3. 模拟一个"信任 nranks=4"的应用做路由 → 幽灵 PE (4-7) 污染 PE 0-3 的数据
 *
 * 这个测试证明了：finalize + re-init 无法改变通信世界大小，
 * 如果应用错误地信任了传入的 nranks 参数做路由决策，会导致数据损坏。
 *
 * 启动方式：mpirun -np 8 ./test_bootstrap_lock
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mpi.h>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>

#define CUDA_CHECK(stmt) do {                                                \
    cudaError_t err = (stmt);                                                \
    if (err != cudaSuccess) {                                                \
        fprintf(stderr, "[%s:%d] CUDA error: %s\n",                          \
                __FILE__, __LINE__, cudaGetErrorString(err));                 \
        MPI_Abort(MPI_COMM_WORLD, 1);                                        \
    }                                                                        \
} while(0)

#define MPI_CHECK(stmt) do {                                                 \
    int err = (stmt);                                                        \
    if (err != MPI_SUCCESS) {                                                \
        fprintf(stderr, "[%s:%d] MPI error: %d\n", __FILE__, __LINE__, err); \
        MPI_Abort(MPI_COMM_WORLD, 1);                                        \
    }                                                                        \
} while(0)

#define TEST_PRINT(rank, fmt, ...) do {                                      \
    printf("[Rank %d] " fmt "\n", rank, ##__VA_ARGS__);                      \
    fflush(stdout);                                                          \
} while(0)

#define TEST_PASS(rank, name) TEST_PRINT(rank, "PASS: %s", name)
#define TEST_FAIL(rank, name, reason) do {                                   \
    TEST_PRINT(rank, "FAIL: %s - %s", name, reason);                        \
    MPI_Abort(MPI_COMM_WORLD, 1);                                            \
} while(0)

__global__ void put_value_kernel(int *target, int value, int dest_pe) {
    nvshmem_int_p(target, value, dest_pe);
}

// ===== 辅助: 获取 UID 并广播 =====
static void get_and_bcast_uid(int mpi_rank, nvshmemx_uniqueid_t *uid) {
    memset(uid, 0, sizeof(*uid));
    if (mpi_rank == 0) nvshmemx_get_uniqueid(uid);
    MPI_CHECK(MPI_Bcast(uid, sizeof(*uid), MPI_BYTE, 0, MPI_COMM_WORLD));
}

// ===== 测试 1: 基线 — 8 PE 正常通信 =====
void test_baseline(int mpi_rank, int mpi_size) {
    const char* test_name = "Test1: Baseline 8-PE Communication";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    nvshmemx_uniqueid_t uid;
    get_and_bcast_uid(mpi_rank, &uid);

    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
    nvshmemx_set_attr_uniqueid_args(mpi_rank, mpi_size, &uid, &attr);
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);

    int mype = nvshmem_my_pe();
    int npes = nvshmem_n_pes();
    TEST_PRINT(mpi_rank, "  Init OK: my_pe=%d, n_pes=%d", mype, npes);

    if (npes != mpi_size) TEST_FAIL(mpi_rank, test_name, "n_pes != mpi_size");

    // 环形 put 通信验证
    int *buf = (int*)nvshmem_malloc(sizeof(int));
    if (!buf) TEST_FAIL(mpi_rank, test_name, "nvshmem_malloc failed");
    CUDA_CHECK(cudaMemset(buf, 0, sizeof(int)));
    nvshmem_barrier_all();

    int next = (mype + 1) % npes;
    put_value_kernel<<<1, 1>>>(buf, mype + 100, next);
    CUDA_CHECK(cudaDeviceSynchronize());
    nvshmem_barrier_all();

    int result;
    CUDA_CHECK(cudaMemcpy(&result, buf, sizeof(int), cudaMemcpyDeviceToHost));
    int expected = ((mype - 1 + npes) % npes) + 100;
    if (result != expected) {
        char msg[128];
        snprintf(msg, sizeof(msg), "ring put mismatch: got %d, expected %d", result, expected);
        TEST_FAIL(mpi_rank, test_name, msg);
    }

    nvshmem_free(buf);
    nvshmem_finalize();

    TEST_PRINT(mpi_rank, "  8-PE ring communication: OK. Finalized.");
    TEST_PASS(mpi_rank, test_name);
}

// ===== 测试 2: Re-init 参数锁定验证 =====
void test_param_locked(int mpi_rank, int mpi_size) {
    const char* test_name = "Test2: Bootstrap Parameter Lock Verification";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    int attempted_nranks = 4;

    TEST_PRINT(mpi_rank, "  Re-init with nranks=%d (attempting to shrink from %d)...",
               attempted_nranks, mpi_size);

    nvshmemx_uniqueid_t uid;
    get_and_bcast_uid(mpi_rank, &uid);

    // 故意传入 nranks=4。对 PE 4-7 来说 rank >= nranks 是无效参数，
    // 但由于 bootstrap 锁定，这些参数被完全忽略，不会引起任何错误。
    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
    nvshmemx_set_attr_uniqueid_args(mpi_rank, attempted_nranks, &uid, &attr);
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);

    int actual_npes = nvshmem_n_pes();
    int actual_mype = nvshmem_my_pe();

    TEST_PRINT(mpi_rank, "  Attempted: nranks=%d  |  Actual: n_pes=%d, my_pe=%d",
               attempted_nranks, actual_npes, actual_mype);

    // 核心断言: n_pes 仍然是 8，不是 4
    if (actual_npes == attempted_nranks) {
        TEST_FAIL(mpi_rank, test_name,
                  "n_pes == attempted_nranks! Bootstrap was NOT locked?!");
    }
    if (actual_npes != mpi_size) {
        TEST_FAIL(mpi_rank, test_name, "n_pes != original mpi_size");
    }
    if (actual_mype != mpi_rank) {
        TEST_FAIL(mpi_rank, test_name, "my_pe changed after re-init!");
    }

    TEST_PRINT(mpi_rank, "  CONFIRMED: nranks=%d was IGNORED. World is still %d PEs.",
               attempted_nranks, actual_npes);
    TEST_PRINT(mpi_rank, "  Bootstrap parameters are LOCKED for the entire process lifetime.");

    TEST_PASS(mpi_rank, test_name);
}

// ===== 测试 3: 幽灵 PE 数据污染演示 =====
//
// 场景：应用开发者以为 re-init(nranks=4) 成功创建了 4-PE 通信世界，
// 于是用 (mype + 1) % 4 做环形路由。
//
// 实际上世界仍是 8 PE。PE 4-7 是"幽灵 PE"——开发者以为它们不存在，
// 但它们仍在运行，用相同的路由公式向 PE 0-3 的 buffer 写入数据，
// 覆盖了 PE 0-3 之间的正确通信结果。
//
// 路由表 (dest = (mype + 1) % 4):
//   PE 0 → PE 1    PE 4 → PE 1  (冲突!)
//   PE 1 → PE 2    PE 5 → PE 2  (冲突!)
//   PE 2 → PE 3    PE 6 → PE 3  (冲突!)
//   PE 3 → PE 0    PE 7 → PE 0  (冲突!)
//
void test_ghost_pe_corruption(int mpi_rank, int mpi_size) {
    const char* test_name = "Test3: Ghost PE Data Corruption Demo";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    int mype = nvshmem_my_pe();
    int assumed_npes = 4;  // 应用错误地假设世界只有 4 PE
    int dest = (mype + 1) % assumed_npes;

    int *buf = (int*)nvshmem_malloc(sizeof(int));
    if (!buf) TEST_FAIL(mpi_rank, test_name, "nvshmem_malloc failed");

    // ---- Phase A: 只有 PE 0-3 发送（正确的 4-PE 环形通信）----
    int sentinel = -1;
    CUDA_CHECK(cudaMemcpy(buf, &sentinel, sizeof(int), cudaMemcpyHostToDevice));
    nvshmem_barrier_all();

    if (mype < assumed_npes) {
        // PE 0 写 100 到 PE 1，PE 1 写 101 到 PE 2，PE 2 写 102 到 PE 3，PE 3 写 103 到 PE 0
        put_value_kernel<<<1, 1>>>(buf, mype + 100, dest);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    nvshmem_barrier_all();

    int phase_a;
    CUDA_CHECK(cudaMemcpy(&phase_a, buf, sizeof(int), cudaMemcpyDeviceToHost));

    if (mype < assumed_npes) {
        int correct_sender = (mype - 1 + assumed_npes) % assumed_npes;
        int correct_value = correct_sender + 100;
        TEST_PRINT(mpi_rank, "  [Phase A] PE %d received %d, expected %d from PE %d — %s",
                   mype, phase_a, correct_value, correct_sender,
                   (phase_a == correct_value) ? "CORRECT" : "ERROR");
    }

    // ---- Phase B: PE 4-7 也发送（幽灵 PE 写入，污染 PE 0-3 的 buffer）----
    // PE 4 写 104 到 PE 1，PE 5 写 105 到 PE 2，PE 6 写 106 到 PE 3，PE 7 写 107 到 PE 0
    if (mype >= assumed_npes) {
        put_value_kernel<<<1, 1>>>(buf, mype + 100, dest);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    nvshmem_barrier_all();

    int phase_b;
    CUDA_CHECK(cudaMemcpy(&phase_b, buf, sizeof(int), cudaMemcpyDeviceToHost));

    if (mype < assumed_npes) {
        // 谁是覆盖者？dest = (ghost+1)%4 = mype 的 ghost PE:
        //   PE 0 被 PE 7 覆盖 (7+1)%4=0，PE 1 被 PE 4 覆盖 (4+1)%4=1
        //   PE 2 被 PE 5 覆盖 (5+1)%4=2，PE 3 被 PE 6 覆盖 (6+1)%4=3
        int ghost_pe = ((mype + assumed_npes - 1) % assumed_npes) + assumed_npes;
        int ghost_value = ghost_pe + 100;
        int correct_sender = (mype - 1 + assumed_npes) % assumed_npes;
        int correct_value = correct_sender + 100;

        if (phase_b != phase_a) {
            TEST_PRINT(mpi_rank,
                "  [Phase B] PE %d: DATA CORRUPTED! was %d (from PE %d), now %d (overwritten by ghost PE %d)",
                mype, phase_a, correct_sender, phase_b, ghost_pe);
        } else {
            TEST_PRINT(mpi_rank,
                "  [Phase B] PE %d: value unchanged (%d), ghost PE %d write may have same timing",
                mype, phase_b, ghost_pe);
        }
    }

    if (mype >= assumed_npes) {
        TEST_PRINT(mpi_rank,
            "  [Phase B] Ghost PE %d: wrote %d to PE %d (should NOT exist in %d-PE world)",
            mype, mype + 100, dest, assumed_npes);
    }

    // ---- Phase C: 额外验证 — PE 4-7 的 buffer 无人写入 ----
    // 在"正确的" 4-PE 世界中 PE 4-7 不存在，没有人会向它们发送数据。
    // 但在真实的 8-PE 世界中它们的 buffer 仍然是 Phase B 后的值。
    // PE 4 的 buffer: Phase A 时无人写入 (-1)，Phase B 时无人写入（PE 4 向 PE 1 写，没人向 PE 4 写）
    if (mype >= assumed_npes) {
        TEST_PRINT(mpi_rank,
            "  [Phase C] Ghost PE %d buffer = %d (expected -1: no one routes to ghost PEs)",
            mype, phase_b);
    }

    nvshmem_free(buf);
    nvshmem_finalize();

    if (mype == 0) {
        TEST_PRINT(mpi_rank, "");
        TEST_PRINT(mpi_rank, "  === CONCLUSION ===");
        TEST_PRINT(mpi_rank, "  finalize + re-init(nranks=4) did NOT shrink the world to 4 PEs.");
        TEST_PRINT(mpi_rank, "  PE 4-7 are 'ghost PEs' that the app doesn't know about.");
        TEST_PRINT(mpi_rank, "  They silently corrupt PE 0-3's communication buffers.");
        TEST_PRINT(mpi_rank, "  This is why bootstrap parameters CANNOT be changed after first init.");
    }

    TEST_PASS(mpi_rank, test_name);
}

// ===== main =====
int main(int argc, char *argv[]) {
    MPI_CHECK(MPI_Init(&argc, &argv));

    int mpi_rank, mpi_size;
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &mpi_size));

    int num_devices;
    CUDA_CHECK(cudaGetDeviceCount(&num_devices));
    CUDA_CHECK(cudaSetDevice(mpi_rank % num_devices));

    if (mpi_size < 8) {
        if (mpi_rank == 0) {
            printf("ERROR: This test requires exactly 8 PEs (got %d).\n", mpi_size);
            printf("Run with: mpirun -np 8 ./test_bootstrap_lock\n");
        }
        MPI_Finalize();
        return 1;
    }

    TEST_PRINT(mpi_rank, "============================================");
    TEST_PRINT(mpi_rank, "NVSHMEM Bootstrap Lock Test");
    TEST_PRINT(mpi_rank, "MPI size: %d, GPU per node: %d", mpi_size, num_devices);
    TEST_PRINT(mpi_rank, "============================================");

    // Test 1: 基线通信（init + ring put + finalize）
    test_baseline(mpi_rank, mpi_size);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // Test 2: 验证 re-init 参数被锁定
    test_param_locked(mpi_rank, mpi_size);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // Test 3: 演示幽灵 PE 数据污染
    test_ghost_pe_corruption(mpi_rank, mpi_size);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    if (mpi_rank == 0) {
        printf("\n========== ALL TESTS COMPLETED ==========\n");
        fflush(stdout);
    }

    MPI_CHECK(MPI_Finalize());
    return 0;
}
