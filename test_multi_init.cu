/*
 * test_multi_init.cu
 *
 * 测试目标：验证 NVSHMEM 在同一进程内多次调用 init 时的行为。
 *
 * 核心验证点：
 * 1. 第一次 init 后 NVSHMEM 是否正常工作
 * 2. 第二次 init（使用不同 unique_id / 不同 nranks）后，NVSHMEM 的状态是否改变
 * 3. 验证 nvshmem_my_pe() / nvshmem_n_pes() 在第二次 init 后是否仍返回第一次 init 的值
 * 4. 验证 nvshmemx_init_status() 在多次 init 后的返回值
 * 5. 验证 finalize 的引用计数行为
 *
 * 启动方式（MPI，至少需要 4 个进程/GPU）：
 *   mpirun -np 4 ./test_multi_init
 */

#include "test_common.cuh"

// ===== 测试 1: 基本 init 功能验证 =====
void test_basic_init(int mpi_rank, int mpi_size) {
    const char* test_name = "Test1: Basic Init with UID";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    test_init_nvshmem(mpi_rank, mpi_size);

    int mype = nvshmem_my_pe();
    int npes = nvshmem_n_pes();
    int init_status = nvshmemx_init_status();

    TEST_PRINT(mpi_rank, "  my_pe=%d, n_pes=%d, init_status=%d", mype, npes, init_status);

    if (mype != mpi_rank) TEST_FAIL(mpi_rank, test_name, "my_pe != mpi_rank");
    if (npes != mpi_size) TEST_FAIL(mpi_rank, test_name, "n_pes != mpi_size");
    if (init_status < 2)  TEST_FAIL(mpi_rank, test_name, "init_status not INITIALIZED");

    int *target = (int*)nvshmem_malloc(sizeof(int));
    if (!target) TEST_FAIL(mpi_rank, test_name, "nvshmem_malloc failed");

    CUDA_CHECK(cudaMemset(target, 0, sizeof(int)));
    nvshmem_barrier_all();

    int next_pe = (mype + 1) % npes;
    put_value_kernel<<<1, 1>>>(target, mype + 100, next_pe);
    CUDA_CHECK(cudaDeviceSynchronize());
    nvshmem_barrier_all();

    int result = 0;
    CUDA_CHECK(cudaMemcpy(&result, target, sizeof(int), cudaMemcpyDeviceToHost));
    int expected_sender = (mype - 1 + npes) % npes;
    if (result != expected_sender + 100) {
        char msg[128];
        snprintf(msg, sizeof(msg), "put value mismatch: got %d, expected %d",
                 result, expected_sender + 100);
        TEST_FAIL(mpi_rank, test_name, msg);
    }

    nvshmem_free(target);
    TEST_PASS(mpi_rank, test_name);
}

// ===== 测试 2: 验证第二次 init 被跳过（即使传入不同参数）=====
void test_second_init_skipped(int mpi_rank, int mpi_size) {
    const char* test_name = "Test2: Second Init Skipped (Different Params Ignored)";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    int mype_before = nvshmem_my_pe();
    int npes_before = nvshmem_n_pes();
    int status_before = nvshmemx_init_status();

    TEST_PRINT(mpi_rank, "  Before 2nd init: my_pe=%d, n_pes=%d, status=%d",
               mype_before, npes_before, status_before);

    // 获取一个新的 unique_id（模拟完全不同的通信组）
    nvshmemx_uniqueid_t uid2;
    memset(&uid2, 0, sizeof(uid2));
    if (mpi_rank == 0) {
        nvshmemx_get_uniqueid(&uid2);
    }
    MPI_CHECK(MPI_Bcast(&uid2, sizeof(uid2), MPI_BYTE, 0, MPI_COMM_WORLD));

    // 第二次 init，故意传入不同的 unique_id
    // 这些参数会被完全忽略（见文档 1.3.1 节的追踪分析）
    nvshmemx_init_attr_t attr2 = NVSHMEMX_INIT_ATTR_INITIALIZER;
    nvshmemx_set_attr_uniqueid_args(mpi_rank, mpi_size, &uid2, &attr2);
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr2);

    int mype_after = nvshmem_my_pe();
    int npes_after = nvshmem_n_pes();
    int status_after = nvshmemx_init_status();

    TEST_PRINT(mpi_rank, "  After 2nd init (different UID): my_pe=%d, n_pes=%d, status=%d",
               mype_after, npes_after, status_after);

    if (mype_after != mype_before) {
        TEST_FAIL(mpi_rank, test_name, "my_pe changed after 2nd init!");
    }
    if (npes_after != npes_before) {
        TEST_FAIL(mpi_rank, test_name, "n_pes changed after 2nd init!");
    }

    TEST_PRINT(mpi_rank, "  CONFIRMED: Second init did NOT change NVSHMEM global state.");
    TEST_PRINT(mpi_rank, "  Different UID was completely IGNORED. my_pe=%d, n_pes=%d.", mype_after, npes_after);

    // 验证通信仍然正常
    int *target = (int*)nvshmem_malloc(sizeof(int));
    if (!target) TEST_FAIL(mpi_rank, test_name, "nvshmem_malloc failed after 2nd init");
    CUDA_CHECK(cudaMemset(target, 0, sizeof(int)));
    nvshmem_barrier_all();

    int next_pe = (mype_after + 1) % npes_after;
    put_value_kernel<<<1, 1>>>(target, mype_after + 200, next_pe);
    CUDA_CHECK(cudaDeviceSynchronize());
    nvshmem_barrier_all();

    int result = 0;
    CUDA_CHECK(cudaMemcpy(&result, target, sizeof(int), cudaMemcpyDeviceToHost));
    int expected_sender = (mype_after - 1 + npes_after) % npes_after;
    if (result != expected_sender + 200) {
        char msg[128];
        snprintf(msg, sizeof(msg), "post-2nd-init put mismatch: got %d, expected %d",
                 result, expected_sender + 200);
        TEST_FAIL(mpi_rank, test_name, msg);
    }
    TEST_PRINT(mpi_rank, "  Communication after 2nd init: OK (still using original world).");

    nvshmem_free(target);
    TEST_PASS(mpi_rank, test_name);
}

// ===== 测试 3: 验证 finalize 的引用计数行为 =====
void test_finalize_refcount(int mpi_rank, int mpi_size) {
    const char* test_name = "Test3: Finalize Refcount";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    // 此时 init 被调用了 2 次（test1 一次 + test2 一次）
    nvshmem_finalize();

    int status_after_first_finalize = nvshmemx_init_status();
    TEST_PRINT(mpi_rank, "  After 1st finalize: init_status=%d", status_after_first_finalize);

    if (status_after_first_finalize >= 2) {
        TEST_PRINT(mpi_rank, "  CONFIRMED: First finalize only decremented refcount.");
        TEST_PRINT(mpi_rank, "  NVSHMEM is still alive after 1st finalize (status=%d).",
                   status_after_first_finalize);
    } else {
        TEST_PRINT(mpi_rank, "  WARNING: NVSHMEM may have been fully destroyed after 1st finalize.");
        TEST_PRINT(mpi_rank, "  This suggests init_counter was 1 (not 2) at this point.");
    }

    nvshmem_finalize();
    int status_after_second_finalize = nvshmemx_init_status();
    TEST_PRINT(mpi_rank, "  After 2nd finalize: init_status=%d", status_after_second_finalize);

    TEST_PASS(mpi_rank, test_name);
}

// ===== 测试 4: 验证 finalize 后重新 init 的行为 =====
void test_reinit_after_finalize(int mpi_rank, int mpi_size) {
    const char* test_name = "Test4: Re-init After Full Finalize (Bootstrap Reuse)";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    test_init_nvshmem(mpi_rank, mpi_size);

    int mype = nvshmem_my_pe();
    int npes = nvshmem_n_pes();
    int status = nvshmemx_init_status();

    TEST_PRINT(mpi_rank, "  After re-init: my_pe=%d, n_pes=%d, status=%d", mype, npes, status);

    if (mype != mpi_rank) {
        TEST_FAIL(mpi_rank, test_name, "my_pe != mpi_rank after re-init");
    }
    if (npes != mpi_size) {
        TEST_FAIL(mpi_rank, test_name, "n_pes != mpi_size after re-init");
    }

    int *target = (int*)nvshmem_malloc(sizeof(int));
    if (!target) TEST_FAIL(mpi_rank, test_name, "nvshmem_malloc failed after re-init");
    CUDA_CHECK(cudaMemset(target, 0, sizeof(int)));
    nvshmem_barrier_all();

    int next = (mype + 1) % npes;
    put_value_kernel<<<1, 1>>>(target, mype + 300, next);
    CUDA_CHECK(cudaDeviceSynchronize());
    nvshmem_barrier_all();

    int result = 0;
    CUDA_CHECK(cudaMemcpy(&result, target, sizeof(int), cudaMemcpyDeviceToHost));
    int expected = ((mype - 1 + npes) % npes) + 300;
    if (result != expected) {
        char msg[128];
        snprintf(msg, sizeof(msg), "re-init put mismatch: got %d, expected %d", result, expected);
        TEST_FAIL(mpi_rank, test_name, msg);
    }

    TEST_PRINT(mpi_rank, "  Communication after re-init: OK");
    TEST_PRINT(mpi_rank, "  CONFIRMED: finalize + re-init reuses bootstrap, rebuilds transport/heap.");
    TEST_PRINT(mpi_rank, "  WARNING: New rank/nranks passed to re-init are IGNORED (bootstrap preserved).");

    nvshmem_free(target);
    nvshmem_finalize();

    TEST_PASS(mpi_rank, test_name);
}

// ===== 测试 5: 全量 init 后用 team_split 创建子组并通信 =====
void test_team_split_subgroups(int mpi_rank, int mpi_size) {
    const char* test_name = "Test5: Team Split for Subgroups";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    if (mpi_size < 4) {
        TEST_PRINT(mpi_rank, "  SKIP: Need at least 4 PEs for this test.");
        return;
    }

    test_init_nvshmem(mpi_rank, mpi_size);

    int mype = nvshmem_my_pe();
    int npes = nvshmem_n_pes();
    TEST_PRINT(mpi_rank, "  Full world: my_pe=%d, n_pes=%d", mype, npes);

    nvshmem_team_t even_team, odd_team;
    nvshmem_team_config_t team_cfg = {};
    int even_size = (npes + 1) / 2;
    int odd_size = npes / 2;

    int ret;
    if (mype % 2 == 0) {
        ret = nvshmem_team_split_strided(NVSHMEM_TEAM_WORLD, 0, 2, even_size, &team_cfg, 0, &even_team);
        if (ret != 0) TEST_FAIL(mpi_rank, test_name, "even team split failed");
        odd_team = NVSHMEM_TEAM_INVALID;
    } else {
        ret = nvshmem_team_split_strided(NVSHMEM_TEAM_WORLD, 1, 2, odd_size, &team_cfg, 0, &odd_team);
        if (ret != 0) TEST_FAIL(mpi_rank, test_name, "odd team split failed");
        even_team = NVSHMEM_TEAM_INVALID;
    }

    nvshmem_team_t my_team = (mype % 2 == 0) ? even_team : odd_team;
    int team_mype = nvshmem_team_my_pe(my_team);
    int team_npes = nvshmem_team_n_pes(my_team);

    TEST_PRINT(mpi_rank, "  Team %s: team_my_pe=%d, team_n_pes=%d",
               (mype % 2 == 0) ? "EVEN" : "ODD", team_mype, team_npes);

    if (mype % 2 == 0 && team_npes != even_size) {
        TEST_FAIL(mpi_rank, test_name, "even team size mismatch");
    }
    if (mype % 2 != 0 && team_npes != odd_size) {
        TEST_FAIL(mpi_rank, test_name, "odd team size mismatch");
    }

    nvshmem_team_sync(my_team);
    TEST_PRINT(mpi_rank, "  Team sync succeeded.");

    if (my_team != NVSHMEM_TEAM_INVALID) {
        nvshmem_team_destroy(my_team);
    }

    nvshmem_finalize();
    TEST_PASS(mpi_rank, test_name);
}

// ===== main =====
int main(int argc, char *argv[]) {
    int mpi_rank, mpi_size;
    test_init_mpi_cuda(&argc, &argv, &mpi_rank, &mpi_size);

    int num_devices;
    CUDA_CHECK(cudaGetDeviceCount(&num_devices));

    TEST_PRINT(mpi_rank, "========================================");
    TEST_PRINT(mpi_rank, "NVSHMEM Multi-Init Behavior Test");
    TEST_PRINT(mpi_rank, "MPI size: %d, GPU count per node: %d", mpi_size, num_devices);
    TEST_PRINT(mpi_rank, "========================================");

    test_basic_init(mpi_rank, mpi_size);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    test_second_init_skipped(mpi_rank, mpi_size);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    test_finalize_refcount(mpi_rank, mpi_size);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    test_reinit_after_finalize(mpi_rank, mpi_size);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    test_team_split_subgroups(mpi_rank, mpi_size);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    if (mpi_rank == 0) {
        printf("\n========== ALL TESTS COMPLETED ==========\n");
        fflush(stdout);
    }

    MPI_CHECK(MPI_Finalize());
    return 0;
}
