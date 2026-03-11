/*
 * test_expand_failure.cu
 *
 * 测试目标：覆盖各种 "预期应该出错" 的 NVSHMEM 场景。
 *            所有测试都是故意触发错误行为，用于验证我们对 NVSHMEM 限制的理解。
 *
 * 测试场景：
 *   Test1: 基线 — 正常通信后 finalize（对照组）
 *   Test2: 4→8 扩展被锁定 — re-init(nranks=8) 参数被忽略
 *   Test3: 越界 PE 写入 — 应用按 8-PE 路由，PE 3 写入不存在的 PE 4
 *   Test4: finalize 后裸调 NVSHMEM API（不 re-init）— 预期崩溃或返回无效值
 *   Test5: 8→4 缩减 + 幽灵 PE 数据污染（与 test_bootstrap_lock 互补）
 *
 * 启动方式：
 *   mpirun -np 8 ./test_expand_failure
 *
 * 注意：Test3/4/5 会故意触发错误，预期会看到 CUDA 错误、进程崩溃或数据错乱。
 */

#include "test_common.cuh"

// ===== 测试 1: 基线 — 8 PE 正常通信 + finalize =====
void test_baseline(int mpi_rank, int mpi_size) {
    const char* test_name = "Test1: Baseline 8-PE Communication";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    test_init_nvshmem(mpi_rank, mpi_size);

    int mype = nvshmem_my_pe();
    int npes = nvshmem_n_pes();
    TEST_PRINT(mpi_rank, "  Init OK: my_pe=%d, n_pes=%d", mype, npes);

    if (npes != mpi_size) TEST_FAIL(mpi_rank, test_name, "n_pes != mpi_size");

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

// ===== 测试 2: 4→8 扩展被 bootstrap 锁定 =====
//
// 先用 nranks=4 做 re-init（注意：只传 nranks=4，rank >= 4 的进程传入无效参数）。
// 由于 bootstrap 锁定，所有参数被忽略，世界仍为 8 PE。
//
void test_expand_or_shrink_blocked(int mpi_rank, int mpi_size) {
    const char* test_name = "Test2: Re-init Parameter Lock (Both Directions)";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    // --- 2a: 尝试缩减到 4 ---
    {
        int attempted = 4;
        TEST_PRINT(mpi_rank, "  [2a] Re-init with nranks=%d (shrink attempt)...", attempted);

        nvshmemx_uniqueid_t uid;
        get_and_bcast_uid(mpi_rank, &uid);

        nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
        nvshmemx_set_attr_uniqueid_args(mpi_rank, attempted, &uid, &attr);
        nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);

        int actual_npes = nvshmem_n_pes();
        TEST_PRINT(mpi_rank, "  [2a] Attempted nranks=%d | Actual n_pes=%d | %s",
                   attempted, actual_npes,
                   (actual_npes == mpi_size) ? "LOCKED (correct)" : "UNEXPECTED!");

        if (actual_npes != mpi_size) {
            TEST_FAIL(mpi_rank, test_name, "shrink was NOT blocked!");
        }

        nvshmem_finalize();
    }

    // --- 2b: 尝试扩展到 16 ---
    {
        int attempted = 16;
        TEST_PRINT(mpi_rank, "  [2b] Re-init with nranks=%d (expand attempt)...", attempted);

        nvshmemx_uniqueid_t uid;
        get_and_bcast_uid(mpi_rank, &uid);

        nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
        nvshmemx_set_attr_uniqueid_args(mpi_rank, attempted, &uid, &attr);
        nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);

        int actual_npes = nvshmem_n_pes();
        TEST_PRINT(mpi_rank, "  [2b] Attempted nranks=%d | Actual n_pes=%d | %s",
                   attempted, actual_npes,
                   (actual_npes == mpi_size) ? "LOCKED (correct)" : "UNEXPECTED!");

        if (actual_npes != mpi_size) {
            TEST_FAIL(mpi_rank, test_name, "expand was NOT blocked!");
        }

        // 不 finalize — 留给 Test3 继续使用
    }

    TEST_PRINT(mpi_rank, "  CONFIRMED: Both shrink (4) and expand (16) were IGNORED.");
    TEST_PASS(mpi_rank, test_name);
}

// ===== 测试 3: 越界 PE 写入 =====
//
// 世界实际是 8 PE，但应用错误地按 nranks=16 做路由。
// dest = (mype + 8)，每个 PE 都路由到不存在的 PE。
//
// 预期：CUDA 非法内存访问 或 进程崩溃 或 静默内存越界。
//
void test_oob_pe_access(int mpi_rank, int mpi_size) {
    const char* test_name = "Test3: Out-of-Bound PE Access (Expected Error)";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    int mype = nvshmem_my_pe();
    int actual_npes = nvshmem_n_pes();
    int assumed_npes = 16;

    int *buf = (int*)nvshmem_malloc(sizeof(int));
    if (!buf) TEST_FAIL(mpi_rank, test_name, "nvshmem_malloc failed");
    CUDA_CHECK(cudaMemset(buf, 0, sizeof(int)));
    nvshmem_barrier_all();

    // 每个 PE 路由到自己 +8 的位置（全部越界）
    int dest = mype + 8;

    TEST_PRINT(mpi_rank, "  PE %d: routing to dest=%d (actual n_pes=%d) -- OUT OF RANGE!",
               mype, dest, actual_npes);

    nvshmem_barrier_all();

    // 故意向越界 PE 写入
    put_value_kernel<<<1, 1>>>(buf, mype + 100, dest);
    cudaError_t cuda_err = cudaDeviceSynchronize();

    if (cuda_err != cudaSuccess) {
        TEST_PRINT(mpi_rank,
            "  PE %d: CUDA ERROR after put to PE %d: %s",
            mype, dest, cudaGetErrorString(cuda_err));
        TEST_PRINT(mpi_rank,
            "  ^^ EXPECTED — PE %d does not exist in a %d-PE world.",
            dest, actual_npes);
        // 重置 CUDA error state 以便后续操作
        cudaGetLastError();
    } else {
        TEST_PRINT(mpi_rank,
            "  PE %d: NO CUDA error after put to non-existent PE %d!",
            mype, dest);
        TEST_PRINT(mpi_rank,
            "  WARNING: This means a SILENT out-of-bound write (memory corruption risk).");
    }

    if (mype == 0) {
        TEST_PRINT(mpi_rank, "  --- Observation ---");
        TEST_PRINT(mpi_rank, "  If CUDA error: NVSHMEM/driver caught the illegal access.");
        TEST_PRINT(mpi_rank, "  If no error: silent memory corruption — the most dangerous case.");
    }

    // 尝试清理 — 可能因为 CUDA context 损坏而失败
    nvshmem_barrier_all();
    nvshmem_free(buf);
    nvshmem_finalize();

    TEST_PASS(mpi_rank, test_name);
}

// ===== 测试 4: finalize 后裸调 NVSHMEM API =====
//
// 完全 finalize 后（不 re-init），直接调用 nvshmem_my_pe() 等 API。
// 预期：返回无效值、崩溃、或者返回上次的缓存值。
//
void test_api_after_finalize(int mpi_rank, int mpi_size) {
    const char* test_name = "Test4: API Calls After Full Finalize";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    // 先正常 init
    test_init_nvshmem(mpi_rank, mpi_size);
    int mype_before = nvshmem_my_pe();
    int npes_before = nvshmem_n_pes();
    TEST_PRINT(mpi_rank, "  Before finalize: my_pe=%d, n_pes=%d", mype_before, npes_before);

    // 完全 finalize
    nvshmem_finalize();
    int status = nvshmemx_init_status();
    TEST_PRINT(mpi_rank, "  After finalize: init_status=%d (1=BOOTSTRAPPED, 0=UNINITIALIZED)", status);

    // 裸调 API — 这些行为是未定义的
    int mype_after = nvshmem_my_pe();
    int npes_after = nvshmem_n_pes();

    TEST_PRINT(mpi_rank, "  Bare API call: my_pe=%d, n_pes=%d (may be stale/invalid)",
               mype_after, npes_after);

    if (mype_after == mype_before && npes_after == npes_before) {
        TEST_PRINT(mpi_rank, "  OBSERVATION: API returned STALE values (not cleared after finalize).");
    } else if (npes_after == 0 || mype_after < 0) {
        TEST_PRINT(mpi_rank, "  OBSERVATION: API returned invalid/sentinel values.");
    } else {
        TEST_PRINT(mpi_rank, "  OBSERVATION: API returned unexpected values (%d, %d).",
                   mype_after, npes_after);
    }

    // 尝试 nvshmem_malloc — 在 finalize 后应该失败
    int *ptr = (int*)nvshmem_malloc(sizeof(int));
    if (ptr != NULL) {
        TEST_PRINT(mpi_rank, "  nvshmem_malloc after finalize: returned %p (UNEXPECTED — should fail!)", ptr);
        // 不敢 free，状态未知
    } else {
        TEST_PRINT(mpi_rank, "  nvshmem_malloc after finalize: returned NULL (expected).");
    }

    TEST_PRINT(mpi_rank, "  CONCLUSION: Calling NVSHMEM API after full finalize is undefined behavior.");
    TEST_PASS(mpi_rank, test_name);
}

// ===== 测试 5: 幽灵 PE 路由冲突 =====
//
// 8 PE 世界，应用错误地按 4 PE 路由。
// PE 0 和 PE 4 都路由到 PE 1，产生写入冲突。
//
void test_ghost_pe_routing_conflict(int mpi_rank, int mpi_size) {
    const char* test_name = "Test5: Ghost PE Routing Conflict";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    test_init_nvshmem(mpi_rank, mpi_size);

    int mype = nvshmem_my_pe();
    int npes = nvshmem_n_pes();
    int assumed_npes = 4;

    // 路由: dest = (mype + 1) % 4
    //   PE 0 → 1, PE 1 → 2, PE 2 → 3, PE 3 → 0
    //   PE 4 → 1, PE 5 → 2, PE 6 → 3, PE 7 → 0  ← 冲突!
    int dest = (mype + 1) % assumed_npes;

    int *buf = (int*)nvshmem_malloc(sizeof(int));
    if (!buf) TEST_FAIL(mpi_rank, test_name, "nvshmem_malloc failed");

    // 初始化为 sentinel
    int sentinel = -1;
    CUDA_CHECK(cudaMemcpy(buf, &sentinel, sizeof(int), cudaMemcpyHostToDevice));
    nvshmem_barrier_all();

    // Phase A: 仅 PE 0-3 发送（正确的 4-PE 通信）
    if (mype < assumed_npes) {
        put_value_kernel<<<1, 1>>>(buf, mype + 100, dest);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    nvshmem_barrier_all();

    int phase_a;
    CUDA_CHECK(cudaMemcpy(&phase_a, buf, sizeof(int), cudaMemcpyDeviceToHost));

    if (mype < assumed_npes) {
        int correct_sender = (mype - 1 + assumed_npes) % assumed_npes;
        TEST_PRINT(mpi_rank, "  [Phase A] PE %d received %d, expected %d -- %s",
                   mype, phase_a, correct_sender + 100,
                   (phase_a == correct_sender + 100) ? "CORRECT" : "ERROR");
    }

    // Phase B: PE 4-7 也按同一路由发送（覆盖 PE 0-3 的 buffer）
    if (mype >= assumed_npes) {
        put_value_kernel<<<1, 1>>>(buf, mype + 100, dest);
        CUDA_CHECK(cudaDeviceSynchronize());
        TEST_PRINT(mpi_rank,
            "  [Phase B] Ghost PE %d: wrote %d to PE %d (route collision!)",
            mype, mype + 100, dest);
    }
    nvshmem_barrier_all();

    int phase_b;
    CUDA_CHECK(cudaMemcpy(&phase_b, buf, sizeof(int), cudaMemcpyDeviceToHost));

    if (mype < assumed_npes) {
        int ghost_pe = mype - 1 + assumed_npes;
        if (ghost_pe < 0) ghost_pe += npes;

        if (phase_b != phase_a) {
            TEST_PRINT(mpi_rank,
                "  [Phase B] PE %d: DATA CORRUPTED! was %d, now %d (overwritten by ghost PE)",
                mype, phase_a, phase_b);
        } else {
            TEST_PRINT(mpi_rank,
                "  [Phase B] PE %d: value unchanged (%d) — ghost write may have same timing or not yet visible",
                mype, phase_b);
        }
    }

    nvshmem_free(buf);
    nvshmem_finalize();

    if (mype == 0) {
        TEST_PRINT(mpi_rank, "");
        TEST_PRINT(mpi_rank, "  === SUMMARY OF ALL FAILURE MODES ===");
        TEST_PRINT(mpi_rank, "  Test2: re-init params IGNORED (both shrink & expand)");
        TEST_PRINT(mpi_rank, "  Test3: OOB PE access -> CUDA error or silent corruption");
        TEST_PRINT(mpi_rank, "  Test4: API after finalize -> stale values / undefined behavior");
        TEST_PRINT(mpi_rank, "  Test5: Ghost PE routing -> data corruption on target PEs");
    }

    TEST_PASS(mpi_rank, test_name);
}

// ===== main =====
int main(int argc, char *argv[]) {
    int mpi_rank, mpi_size;
    test_init_mpi_cuda(&argc, &argv, &mpi_rank, &mpi_size);

    int num_devices;
    CUDA_CHECK(cudaGetDeviceCount(&num_devices));

    if (mpi_size < 8) {
        if (mpi_rank == 0) {
            printf("ERROR: This test requires at least 8 PEs (got %d).\n", mpi_size);
            printf("Run with: mpirun -np 8 ./test_expand_failure\n");
        }
        MPI_Finalize();
        return 1;
    }

    TEST_PRINT(mpi_rank, "==============================================");
    TEST_PRINT(mpi_rank, "NVSHMEM Expected Failure Tests");
    TEST_PRINT(mpi_rank, "MPI size: %d, GPU per node: %d", mpi_size, num_devices);
    TEST_PRINT(mpi_rank, "Tests 3/4/5 intentionally trigger errors.");
    TEST_PRINT(mpi_rank, "==============================================");

    test_baseline(mpi_rank, mpi_size);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    test_expand_or_shrink_blocked(mpi_rank, mpi_size);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // Test3 可能导致 CUDA context 损坏，后续测试可能无法继续。
    // 所以把相对安全的 Test4 放在 Test3 前面。
    test_api_after_finalize(mpi_rank, mpi_size);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    test_ghost_pe_routing_conflict(mpi_rank, mpi_size);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // Test3 放最后 — 越界访问可能导致进程崩溃
    if (mpi_rank == 0) {
        printf("\n[Rank 0] WARNING: Test3 will access non-existent PEs. Expect errors.\n\n");
        fflush(stdout);
    }
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    test_oob_pe_access(mpi_rank, mpi_size);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    if (mpi_rank == 0) {
        printf("\n========== ALL TESTS COMPLETED ==========\n");
        fflush(stdout);
    }

    MPI_CHECK(MPI_Finalize());
    return 0;
}
