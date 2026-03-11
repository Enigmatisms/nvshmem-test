/*
 * test_expand_failure.cu
 *
 * 测试目标：在 2 机 16 PE 环境下，验证 NVSHMEM bootstrap 锁定行为。
 *
 * 环境要求：
 *   mpirun -np 16 ./test_expand_failure   （2 node × 8 GPU）
 *
 * 测试场景：
 *   Test1: 基线 — Node 0 和 Node 1 各自建立独立的 8-PE world，
 *          验证 intra-world ring communication。
 *   Test2: 缩减尝试 — finalize 后，按 4-PE 一组（quarter）分配新 UID，
 *          尝试 reinit(nranks=4)。预期被 bootstrap 锁定，n_pes 仍为 8。
 *   Test3: 合并尝试 — finalize 后，16 PE 共享同一 UID，
 *          尝试 reinit(nranks=16)。预期被 bootstrap 锁定，n_pes 仍为 8。
 *   Test4: 跨 world 通信 — 合并失败后，PE 尝试向 world 外的 PE 发送数据。
 *          由于 world 只有 8 PE，访问 PE 8+ 属于越界。预期 CUDA 错误或崩溃。
 *   Test5: finalize 后裸调 API — 不 reinit，直接调用 nvshmem API。
 *          预期返回过期值或崩溃。
 */

#include "test_common.cuh"

// 每 node 8 GPU
static const int GPUS_PER_NODE = 8;

// ===== 辅助：用指定 communicator 初始化 NVSHMEM =====
static inline void init_nvshmem_with_comm(int comm_rank, int comm_size, MPI_Comm comm) {
    nvshmemx_uniqueid_t uid;
    get_and_bcast_uid_comm(comm_rank, &uid, comm);

    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
    nvshmemx_set_attr_uniqueid_args(comm_rank, comm_size, &uid, &attr);
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);
}

// ===== Test 1: 基线 — 两个独立 8-PE world =====
//
// Node 0 (mpi_rank 0-7) → World A (nvshmem pe 0-7)
// Node 1 (mpi_rank 8-15) → World B (nvshmem pe 0-7)
// 每个 world 内做 ring put 验证。
//
void test_baseline_two_worlds(int mpi_rank, int mpi_size) {
    const char* test_name = "Test1: Baseline — Two Independent 8-PE Worlds";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    int node_id = mpi_rank / GPUS_PER_NODE;

    // 按 node 切分 communicator
    MPI_Comm node_comm;
    MPI_CHECK(MPI_Comm_split(MPI_COMM_WORLD, node_id, mpi_rank, &node_comm));

    int node_rank, node_size;
    MPI_CHECK(MPI_Comm_rank(node_comm, &node_rank));
    MPI_CHECK(MPI_Comm_size(node_comm, &node_size));

    TEST_PRINT(mpi_rank, "  node_id=%d, node_rank=%d, node_size=%d",
               node_id, node_rank, node_size);

    // 每个 node 独立生成 UID + 初始化 NVSHMEM（8-PE world）
    init_nvshmem_with_comm(node_rank, node_size, node_comm);

    int mype = nvshmem_my_pe();
    int npes = nvshmem_n_pes();
    TEST_PRINT(mpi_rank, "  NVSHMEM init OK: my_pe=%d, n_pes=%d (World %c)",
               mype, npes, (node_id == 0) ? 'A' : 'B');

    if (npes != node_size) TEST_FAIL(mpi_rank, test_name, "n_pes != node_size!");
    if (mype != node_rank) TEST_FAIL(mpi_rank, test_name, "my_pe != node_rank!");

    // Ring put: PE i → PE (i+1)%npes, value = mype + 100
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

    TEST_PRINT(mpi_rank, "  Ring put OK: PE %d received %d from PE %d (World %c)",
               mype, result, (mype - 1 + npes) % npes, (node_id == 0) ? 'A' : 'B');

    nvshmem_free(buf);
    nvshmem_finalize();

    MPI_CHECK(MPI_Comm_free(&node_comm));
    TEST_PASS(mpi_rank, test_name);
}

// ===== Test 2: 缩减尝试 — finalize 后 reinit(nranks=4) =====
//
// bootstrap 已锁定为 8-PE world。
// 现在按 quarter（每 4 个 MPI rank 一组）分配新 UID，尝试 reinit(nranks=4)。
// 预期：参数被忽略，n_pes 仍为 8。
//
void test_shrink_attempt(int mpi_rank, int mpi_size) {
    const char* test_name = "Test2: Shrink Attempt (8 → 4) After Finalize";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    int node_id = mpi_rank / GPUS_PER_NODE;

    // 按 quarter 切分：mpi_rank 0-3, 4-7, 8-11, 12-15
    int quarter_id = mpi_rank / 4;
    MPI_Comm quarter_comm;
    MPI_CHECK(MPI_Comm_split(MPI_COMM_WORLD, quarter_id, mpi_rank, &quarter_comm));

    int quarter_rank, quarter_size;
    MPI_CHECK(MPI_Comm_rank(quarter_comm, &quarter_rank));
    MPI_CHECK(MPI_Comm_size(quarter_comm, &quarter_size));

    TEST_PRINT(mpi_rank, "  quarter_id=%d, quarter_rank=%d, quarter_size=%d",
               quarter_id, quarter_rank, quarter_size);

    // 用 quarter communicator 的 UID 初始化 — 尝试 nranks=4
    nvshmemx_uniqueid_t uid;
    get_and_bcast_uid_comm(quarter_rank, &uid, quarter_comm);

    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
    nvshmemx_set_attr_uniqueid_args(quarter_rank, quarter_size, &uid, &attr);
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);

    int mype = nvshmem_my_pe();
    int npes = nvshmem_n_pes();

    TEST_PRINT(mpi_rank, "  Attempted nranks=%d | Actual: my_pe=%d, n_pes=%d | %s",
               quarter_size, mype, npes,
               (npes == GPUS_PER_NODE) ? "LOCKED to 8 (expected)" :
               (npes == quarter_size) ? "SHRUNK to 4 (unexpected!)" : "OTHER (unexpected!)");

    if (npes == GPUS_PER_NODE) {
        TEST_PRINT(mpi_rank, "  CONFIRMED: bootstrap lock prevented shrink. World still has %d PEs.", npes);
    } else if (npes == quarter_size) {
        // 如果真的缩减成功了（理论上不应该），做个简单验证
        TEST_PRINT(mpi_rank, "  WARNING: Shrink succeeded! This contradicts bootstrap lock theory.");
        TEST_PRINT(mpi_rank, "  Verifying 4-PE communication...");

        int *buf = (int*)nvshmem_malloc(sizeof(int));
        if (buf) {
            CUDA_CHECK(cudaMemset(buf, 0, sizeof(int)));
            nvshmem_barrier_all();
            int next = (mype + 1) % npes;
            put_value_kernel<<<1, 1>>>(buf, mype + 200, next);
            CUDA_CHECK(cudaDeviceSynchronize());
            nvshmem_barrier_all();
            int result;
            CUDA_CHECK(cudaMemcpy(&result, buf, sizeof(int), cudaMemcpyDeviceToHost));
            TEST_PRINT(mpi_rank, "  4-PE ring: PE %d got %d", mype, result);
            nvshmem_free(buf);
        }
    } else {
        char msg[128];
        snprintf(msg, sizeof(msg), "Unexpected n_pes=%d (expected 8 or 4)", npes);
        TEST_FAIL(mpi_rank, test_name, msg);
    }

    nvshmem_finalize();
    MPI_CHECK(MPI_Comm_free(&quarter_comm));
    TEST_PASS(mpi_rank, test_name);
}

// ===== Test 3: 合并尝试 — finalize 后 reinit(nranks=16) =====
//
// bootstrap 已锁定为 8-PE world（每 node 独立）。
// 现在 16 PE 共享同一 UID，尝试 reinit(nranks=16) 合并为一个 world。
// 预期：参数被忽略，n_pes 仍为 8。
//
void test_merge_attempt(int mpi_rank, int mpi_size) {
    const char* test_name = "Test3: Merge Attempt (two 8-PE → one 16-PE) After Finalize";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    // 所有 16 PE 用 MPI_COMM_WORLD 共享一个 UID
    nvshmemx_uniqueid_t uid;
    get_and_bcast_uid_comm(mpi_rank, &uid, MPI_COMM_WORLD);

    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
    nvshmemx_set_attr_uniqueid_args(mpi_rank, mpi_size, &uid, &attr);
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);

    int mype = nvshmem_my_pe();
    int npes = nvshmem_n_pes();

    int node_id = mpi_rank / GPUS_PER_NODE;
    int node_rank = mpi_rank % GPUS_PER_NODE;

    TEST_PRINT(mpi_rank, "  Attempted nranks=%d | Actual: my_pe=%d, n_pes=%d | %s",
               mpi_size, mype, npes,
               (npes == GPUS_PER_NODE) ? "LOCKED to 8 (expected)" :
               (npes == mpi_size) ? "MERGED to 16 (unexpected!)" : "OTHER (unexpected!)");

    if (npes == GPUS_PER_NODE) {
        TEST_PRINT(mpi_rank, "  CONFIRMED: bootstrap lock prevented merge. World still has %d PEs.", npes);
        TEST_PRINT(mpi_rank, "  my_pe=%d (should == node_rank=%d, mpi_rank=%d)",
                   mype, node_rank, mpi_rank);

        if (mype != node_rank) {
            TEST_PRINT(mpi_rank, "  WARNING: my_pe != node_rank. Bootstrap assigned a different mapping.");
        }
    } else if (npes == mpi_size) {
        TEST_PRINT(mpi_rank, "  WARNING: Merge succeeded! This contradicts bootstrap lock theory.");
        TEST_PRINT(mpi_rank, "  Verifying 16-PE communication...");

        int *buf = (int*)nvshmem_malloc(sizeof(int));
        if (buf) {
            CUDA_CHECK(cudaMemset(buf, 0, sizeof(int)));
            nvshmem_barrier_all();
            int next = (mype + 1) % npes;
            put_value_kernel<<<1, 1>>>(buf, mype + 300, next);
            CUDA_CHECK(cudaDeviceSynchronize());
            nvshmem_barrier_all();
            int result;
            CUDA_CHECK(cudaMemcpy(&result, buf, sizeof(int), cudaMemcpyDeviceToHost));
            TEST_PRINT(mpi_rank, "  16-PE ring: PE %d got %d", mype, result);
            nvshmem_free(buf);
        }
    }

    // 不 finalize — 留给 Test4 使用当前状态
    TEST_PASS(mpi_rank, test_name);
}

// ===== Test 4: 跨 world 越界通信 =====
//
// 合并失败后，world 仍然只有 8 PE。
// 尝试从 PE 0 向 "PE 8" 发送数据。由于 world 只有 8 PE，PE 8 不存在。
// 预期：CUDA 非法内存访问、崩溃、或者静默越界。
//
// 注意：此测试在 npes==8 时才有意义。如果上一步合并成功了（npes==16），
//       则 PE 8 合法，这个测试退化为正常通信。
//
void test_cross_world_oob(int mpi_rank, int mpi_size) {
    const char* test_name = "Test4: Cross-World OOB Communication";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    int mype = nvshmem_my_pe();
    int npes = nvshmem_n_pes();

    if (npes != GPUS_PER_NODE) {
        TEST_PRINT(mpi_rank, "  SKIP: n_pes=%d (merge succeeded?), OOB test not applicable.", npes);
        nvshmem_finalize();
        TEST_PASS(mpi_rank, test_name);
        return;
    }

    int *buf = (int*)nvshmem_malloc(sizeof(int));
    if (!buf) TEST_FAIL(mpi_rank, test_name, "nvshmem_malloc failed");
    CUDA_CHECK(cudaMemset(buf, 0, sizeof(int)));
    nvshmem_barrier_all();

    // 只让 PE 0 尝试向 PE 8 写入（PE 8 在 8-PE world 中不存在）
    if (mype == 0) {
        int oob_dest = GPUS_PER_NODE;  // = 8, 越界
        TEST_PRINT(mpi_rank, "  PE %d: attempting put to PE %d (n_pes=%d) — OUT OF BOUND!",
                   mype, oob_dest, npes);

        put_value_kernel<<<1, 1>>>(buf, 999, oob_dest);
        cudaError_t cuda_err = cudaDeviceSynchronize();

        if (cuda_err != cudaSuccess) {
            TEST_PRINT(mpi_rank, "  PE %d: CUDA ERROR: %s",
                       mype, cudaGetErrorString(cuda_err));
            TEST_PRINT(mpi_rank, "  ^^ EXPECTED — PE %d does not exist in %d-PE world.",
                       oob_dest, npes);
            cudaGetLastError();  // 重置 error state
        } else {
            TEST_PRINT(mpi_rank, "  PE %d: NO CUDA error! Silent OOB write (memory corruption risk).",
                       mype);
        }
    } else {
        TEST_PRINT(mpi_rank, "  PE %d: waiting (only PE 0 does OOB put).", mype);
    }

    // barrier 可能因 CUDA context 损坏而卡死 — 加一个 MPI barrier 作为超时机制
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // 尝试清理
    nvshmem_free(buf);
    nvshmem_finalize();

    TEST_PASS(mpi_rank, test_name);
}

// ===== Test 5: finalize 后裸调 NVSHMEM API =====
//
// 完全 finalize 后（不 re-init），直接调用 nvshmem_my_pe() 等 API。
// 预期：返回过期值、崩溃、或者 sentinel 值。
//
void test_api_after_finalize(int mpi_rank, int mpi_size) {
    const char* test_name = "Test5: API Calls After Full Finalize";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    int node_id = mpi_rank / GPUS_PER_NODE;

    // 重新 init 一次（因为前面的测试已 finalize）
    MPI_Comm node_comm;
    MPI_CHECK(MPI_Comm_split(MPI_COMM_WORLD, node_id, mpi_rank, &node_comm));
    int node_rank, node_size;
    MPI_CHECK(MPI_Comm_rank(node_comm, &node_rank));
    MPI_CHECK(MPI_Comm_size(node_comm, &node_size));

    init_nvshmem_with_comm(node_rank, node_size, node_comm);

    int mype_before = nvshmem_my_pe();
    int npes_before = nvshmem_n_pes();
    TEST_PRINT(mpi_rank, "  Before finalize: my_pe=%d, n_pes=%d", mype_before, npes_before);

    nvshmem_finalize();

    int status = nvshmemx_init_status();
    TEST_PRINT(mpi_rank, "  After finalize: init_status=%d (1=BOOTSTRAPPED, 0=UNINITIALIZED)", status);

    // 裸调 API
    int mype_after = nvshmem_my_pe();
    int npes_after = nvshmem_n_pes();
    TEST_PRINT(mpi_rank, "  Bare API: my_pe=%d, n_pes=%d", mype_after, npes_after);

    if (mype_after == mype_before && npes_after == npes_before) {
        TEST_PRINT(mpi_rank, "  OBSERVATION: Stale values returned (not cleared).");
    } else if (npes_after == 0 || mype_after < 0) {
        TEST_PRINT(mpi_rank, "  OBSERVATION: Invalid/sentinel values returned.");
    } else {
        TEST_PRINT(mpi_rank, "  OBSERVATION: Unexpected values (%d, %d).", mype_after, npes_after);
    }

    // 尝试 nvshmem_malloc
    int *ptr = (int*)nvshmem_malloc(sizeof(int));
    if (ptr != NULL) {
        TEST_PRINT(mpi_rank, "  nvshmem_malloc after finalize: returned %p (UNEXPECTED!)", ptr);
    } else {
        TEST_PRINT(mpi_rank, "  nvshmem_malloc after finalize: NULL (expected).");
    }

    MPI_CHECK(MPI_Comm_free(&node_comm));
    TEST_PASS(mpi_rank, test_name);
}

// ===== main =====
int main(int argc, char *argv[]) {
    int mpi_rank, mpi_size;
    test_init_mpi_cuda(&argc, &argv, &mpi_rank, &mpi_size);

    int num_devices;
    CUDA_CHECK(cudaGetDeviceCount(&num_devices));

    if (mpi_size < 16) {
        if (mpi_rank == 0) {
            printf("ERROR: This test requires 16 PEs (2 nodes × 8 GPUs). Got %d.\n", mpi_size);
            printf("Run with: mpirun -np 16 -H node0:8,node1:8 ./test_expand_failure\n");
        }
        MPI_Finalize();
        return 1;
    }

    TEST_PRINT(mpi_rank, "==============================================");
    TEST_PRINT(mpi_rank, "NVSHMEM Bootstrap Lock Tests (2-node, 16-PE)");
    TEST_PRINT(mpi_rank, "MPI size: %d, GPU per node: %d", mpi_size, num_devices);
    TEST_PRINT(mpi_rank, "==============================================");

    // --- Test 1: 基线 — 两个独立 8-PE world ---
    test_baseline_two_worlds(mpi_rank, mpi_size);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // --- Test 2: 缩减尝试 8 → 4 ---
    test_shrink_attempt(mpi_rank, mpi_size);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // --- Test 3: 合并尝试 two 8 → one 16 ---
    test_merge_attempt(mpi_rank, mpi_size);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // --- Test 4: 跨 world 越界通信（依赖 Test3 的状态，不要在 Test3 中 finalize）---
    test_cross_world_oob(mpi_rank, mpi_size);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // --- Test 5: finalize 后裸调 API ---
    // Test4 可能导致 CUDA context 损坏。先同步再跑。
    if (mpi_rank == 0) {
        printf("\n[Rank 0] Test4 done. Running Test5 (API after finalize)...\n\n");
        fflush(stdout);
    }
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    test_api_after_finalize(mpi_rank, mpi_size);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // --- 总结 ---
    if (mpi_rank == 0) {
        printf("\n");
        printf("=== EXPECTED BEHAVIOR SUMMARY ===\n");
        printf("Test1: Two independent 8-PE worlds — PASS (baseline)\n");
        printf("Test2: Shrink 8→4 — LOCKED (bootstrap ignores nranks=4)\n");
        printf("Test3: Merge two 8→one 16 — LOCKED (bootstrap ignores nranks=16)\n");
        printf("Test4: OOB put after failed merge — CUDA error or silent corruption\n");
        printf("Test5: API after finalize — stale values / undefined behavior\n");
        printf("=================================\n");
        fflush(stdout);
    }

    if (mpi_rank == 0) {
        printf("\n========== ALL TESTS COMPLETED ==========\n");
        fflush(stdout);
    }

    MPI_CHECK(MPI_Finalize());
    return 0;
}
