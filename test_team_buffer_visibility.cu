/*
 * test_team_buffer_visibility.cu
 *
 * 测试目标：验证 NVSHMEM 对称堆上分配的 buffer 在不同 team 间的可见性。
 *
 * 核心验证点：
 * 1. nvshmem_malloc 分配的 buffer 是否对所有 PE 可见（不受 team 限制）
 * 2. team A 的 PE 能否通过 RMA 操作访问不属于 team A 的 PE 的 buffer
 * 3. team barrier/sync 是否只影响本 team 成员
 * 4. team_translate_pe 能否正确在不同 team 间映射 PE 编号
 *
 * 启动方式：
 *   mpirun -np 8 ./test_team_buffer_visibility      # 推荐 8 GPU
 *   mpirun -np 4 ./test_team_buffer_visibility      # 最少 4 GPU
 */

#include "test_common.cuh"
#include <vector>

// 向指定 PE 的 buffer 偏移位置写入值
__global__ void put_at_offset_kernel(int *target, int offset, int value, int dest_pe) {
    nvshmem_int_p(target + offset, value, dest_pe);
}

// ===== 测试 1: 对称 buffer 全局可见性 =====
void test_buffer_global_visibility(int mype, int npes) {
    const char* test_name = "Test1: Buffer Global Visibility";
    TEST_PRINT(mype, "--- %s ---", test_name);

    int *sym_buf = (int*)nvshmem_malloc(sizeof(int));
    if (!sym_buf) TEST_FAIL(mype, test_name, "nvshmem_malloc failed");

    int my_marker = mype * 1000 + 42;
    CUDA_CHECK(cudaMemcpy(sym_buf, &my_marker, sizeof(int), cudaMemcpyHostToDevice));
    nvshmem_barrier_all();

    int *local_buf;
    CUDA_CHECK(cudaMalloc(&local_buf, sizeof(int)));

    for (int pe = 0; pe < npes; pe++) {
        get_value_kernel<<<1, 1>>>(local_buf, sym_buf, pe);
        CUDA_CHECK(cudaDeviceSynchronize());

        int result = 0;
        CUDA_CHECK(cudaMemcpy(&result, local_buf, sizeof(int), cudaMemcpyDeviceToHost));

        int expected = pe * 1000 + 42;
        if (result != expected) {
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "PE %d read from PE %d: got %d, expected %d", mype, pe, result, expected);
            TEST_FAIL(mype, test_name, msg);
        }
    }

    CUDA_CHECK(cudaFree(local_buf));
    nvshmem_free(sym_buf);
    nvshmem_barrier_all();

    TEST_PRINT(mype, "  CONFIRMED: Every PE can read every other PE's sym buffer.");
    TEST_PASS(mype, test_name);
}

// ===== 测试 2: 创建 team 后 buffer 仍然跨 team 可见 =====
void test_buffer_cross_team_visibility(int mype, int npes) {
    const char* test_name = "Test2: Buffer Cross-Team Visibility";
    TEST_PRINT(mype, "--- %s ---", test_name);

    if (npes < 4) {
        TEST_PRINT(mype, "  SKIP: Need at least 4 PEs.");
        return;
    }

    nvshmem_team_t my_team;
    nvshmem_team_config_t team_cfg = {};
    int team_start = (mype % 2 == 0) ? 0 : 1;
    int team_stride = 2;
    int team_size = (mype % 2 == 0) ? ((npes + 1) / 2) : (npes / 2);

    int ret = nvshmem_team_split_strided(
        NVSHMEM_TEAM_WORLD, team_start, team_stride, team_size, &team_cfg, 0, &my_team);
    if (ret != 0) TEST_FAIL(mype, test_name, "team split failed");

    int team_mype = nvshmem_team_my_pe(my_team);
    int team_npes = nvshmem_team_n_pes(my_team);
    TEST_PRINT(mype, "  Team %s: team_my_pe=%d, team_n_pes=%d",
               (mype % 2 == 0) ? "EVEN" : "ODD", team_mype, team_npes);

    int *sym_buf = (int*)nvshmem_malloc(sizeof(int) * 2);
    if (!sym_buf) TEST_FAIL(mype, test_name, "nvshmem_malloc failed");

    int marker[2] = { mype * 100, mype * 100 + 1 };
    CUDA_CHECK(cudaMemcpy(sym_buf, marker, sizeof(int) * 2, cudaMemcpyHostToDevice));
    nvshmem_barrier_all();

    int *local_buf;
    CUDA_CHECK(cudaMalloc(&local_buf, sizeof(int)));

    if (mype % 2 == 0 && mype + 1 < npes) {
        int target_pe = mype + 1;
        get_value_kernel<<<1, 1>>>(local_buf, sym_buf, target_pe);
        CUDA_CHECK(cudaDeviceSynchronize());

        int result = 0;
        CUDA_CHECK(cudaMemcpy(&result, local_buf, sizeof(int), cudaMemcpyDeviceToHost));
        int expected = target_pe * 100;
        if (result != expected) {
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "Cross-team read: PE %d read PE %d, got %d expected %d",
                     mype, target_pe, result, expected);
            TEST_FAIL(mype, test_name, msg);
        }
        TEST_PRINT(mype, "  Cross-team read PE %d -> PE %d: OK (got %d)",
                   mype, target_pe, result);
    }

    if (mype % 2 != 0 && mype - 1 >= 0) {
        int target_pe = mype - 1;
        put_at_offset_kernel<<<1, 1>>>(sym_buf, 1, mype * 999, target_pe);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    nvshmem_barrier_all();

    if (mype % 2 == 0 && mype + 1 < npes) {
        int *host_buf = (int*)malloc(sizeof(int) * 2);
        CUDA_CHECK(cudaMemcpy(host_buf, sym_buf, sizeof(int) * 2, cudaMemcpyDeviceToHost));
        int result = host_buf[1];
        int expected = (mype + 1) * 999;
        if (result != expected) {
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "Cross-team write: PE %d got %d from PE %d, expected %d",
                     mype, result, mype + 1, expected);
            TEST_FAIL(mype, test_name, msg);
        }
        TEST_PRINT(mype, "  Cross-team write PE %d <- PE %d: OK (got %d)",
                   mype, mype + 1, result);
        free(host_buf);
    }

    CUDA_CHECK(cudaFree(local_buf));
    nvshmem_free(sym_buf);

    if (my_team != NVSHMEM_TEAM_INVALID) {
        nvshmem_team_destroy(my_team);
    }
    nvshmem_barrier_all();

    TEST_PRINT(mype, "  CONFIRMED: Sym buffer is globally visible across ALL teams.");
    TEST_PRINT(mype, "  Team membership does NOT isolate buffer access.");
    TEST_PASS(mype, test_name);
}

// ===== 测试 3: team_translate_pe 正确性 =====
void test_team_translate_pe(int mype, int npes) {
    const char* test_name = "Test3: Team Translate PE";
    TEST_PRINT(mype, "--- %s ---", test_name);

    if (npes < 4) {
        TEST_PRINT(mype, "  SKIP: Need at least 4 PEs.");
        return;
    }

    nvshmem_team_t my_team;
    nvshmem_team_config_t team_cfg = {};
    int team_start = (mype % 2 == 0) ? 0 : 1;
    int team_stride = 2;
    int team_size = (mype % 2 == 0) ? ((npes + 1) / 2) : (npes / 2);

    int ret = nvshmem_team_split_strided(
        NVSHMEM_TEAM_WORLD, team_start, team_stride, team_size, &team_cfg, 0, &my_team);
    if (ret != 0) TEST_FAIL(mype, test_name, "team split failed");

    int team_mype = nvshmem_team_my_pe(my_team);
    int world_pe = nvshmem_team_translate_pe(my_team, team_mype, NVSHMEM_TEAM_WORLD);

    TEST_PRINT(mype, "  team_pe=%d -> world_pe=%d (actual mype=%d)",
               team_mype, world_pe, mype);

    if (world_pe != mype) {
        TEST_FAIL(mype, test_name, "translate_pe mismatch!");
    }

    for (int i = 0; i < team_size; i++) {
        int mapped_world_pe = nvshmem_team_translate_pe(my_team, i, NVSHMEM_TEAM_WORLD);
        int expected_world_pe = team_start + i * team_stride;
        if (mapped_world_pe != expected_world_pe) {
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "team_pe %d -> world_pe %d, expected %d", i, mapped_world_pe, expected_world_pe);
            TEST_FAIL(mype, test_name, msg);
        }
    }

    TEST_PRINT(mype, "  All team_pe -> world_pe mappings verified.");

    if (my_team != NVSHMEM_TEAM_INVALID) {
        nvshmem_team_destroy(my_team);
    }
    nvshmem_barrier_all();

    TEST_PASS(mype, test_name);
}

// ===== 测试 4: team barrier 只同步 team 成员 =====
void test_team_sync_isolation(int mype, int npes) {
    const char* test_name = "Test4: Team Sync Isolation";
    TEST_PRINT(mype, "--- %s ---", test_name);

    if (npes < 4) {
        TEST_PRINT(mype, "  SKIP: Need at least 4 PEs.");
        return;
    }

    nvshmem_team_t my_team;
    nvshmem_team_config_t team_cfg = {};
    int team_start = (mype % 2 == 0) ? 0 : 1;
    int team_stride = 2;
    int team_size = (mype % 2 == 0) ? ((npes + 1) / 2) : (npes / 2);

    int ret = nvshmem_team_split_strided(
        NVSHMEM_TEAM_WORLD, team_start, team_stride, team_size, &team_cfg, 0, &my_team);
    if (ret != 0) TEST_FAIL(mype, test_name, "team split failed");

    int *flag_buf = (int*)nvshmem_malloc(sizeof(int));
    if (!flag_buf) TEST_FAIL(mype, test_name, "nvshmem_malloc failed");
    CUDA_CHECK(cudaMemset(flag_buf, 0, sizeof(int)));
    nvshmem_barrier_all();

    int team_mype = nvshmem_team_my_pe(my_team);
    int team_npes = nvshmem_team_n_pes(my_team);
    int next_team_pe = (team_mype + 1) % team_npes;
    int next_world_pe = nvshmem_team_translate_pe(my_team, next_team_pe, NVSHMEM_TEAM_WORLD);

    put_value_kernel<<<1, 1>>>(flag_buf, mype + 500, next_world_pe);
    CUDA_CHECK(cudaDeviceSynchronize());

    nvshmem_team_sync(my_team);

    int result = 0;
    CUDA_CHECK(cudaMemcpy(&result, flag_buf, sizeof(int), cudaMemcpyDeviceToHost));
    int prev_team_pe = (team_mype - 1 + team_npes) % team_npes;
    int prev_world_pe = nvshmem_team_translate_pe(my_team, prev_team_pe, NVSHMEM_TEAM_WORLD);
    int expected = prev_world_pe + 500;

    if (result != expected) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "Team sync result: got %d, expected %d (from world PE %d)",
                 result, expected, prev_world_pe);
        TEST_FAIL(mype, test_name, msg);
    }

    TEST_PRINT(mype, "  Team sync + intra-team put: OK (received %d from world PE %d)",
               result, prev_world_pe);

    nvshmem_free(flag_buf);
    if (my_team != NVSHMEM_TEAM_INVALID) {
        nvshmem_team_destroy(my_team);
    }
    nvshmem_barrier_all();

    TEST_PASS(mype, test_name);
}

// ===== 测试 5: 多个 team 共享同一 buffer =====
void test_multi_team_shared_buffer(int mype, int npes) {
    const char* test_name = "Test5: Multi-Team Shared Buffer";
    TEST_PRINT(mype, "--- %s ---", test_name);

    if (npes < 8) {
        TEST_PRINT(mype, "  SKIP: Need at least 8 PEs for this test.");
        return;
    }

    nvshmem_team_t stride4_team;
    nvshmem_team_config_t cfg = {};
    int s4_start = mype % 4;
    int s4_stride = 4;
    int s4_size = 0;
    for (int pe = s4_start; pe < npes; pe += s4_stride) {
        s4_size++;
    }

    int ret = nvshmem_team_split_strided(
        NVSHMEM_TEAM_WORLD, s4_start, s4_stride, s4_size, &cfg, 0, &stride4_team);
    if (ret != 0) TEST_FAIL(mype, test_name, "stride-4 team split failed");

    nvshmem_team_t stride2_team;
    int s2_start = mype % 2;
    int s2_stride = 2;
    int s2_size = (mype % 2 == 0) ? ((npes + 1) / 2) : (npes / 2);

    ret = nvshmem_team_split_strided(
        NVSHMEM_TEAM_WORLD, s2_start, s2_stride, s2_size, &cfg, 0, &stride2_team);
    if (ret != 0) TEST_FAIL(mype, test_name, "stride-2 team split failed");

    int buf_size = npes;
    int *shared_buf = (int*)nvshmem_malloc(sizeof(int) * buf_size);
    if (!shared_buf) TEST_FAIL(mype, test_name, "nvshmem_malloc failed");

    int *host_data = (int*)malloc(sizeof(int) * buf_size);
    for (int i = 0; i < buf_size; i++) {
        host_data[i] = mype * 10 + i;
    }
    CUDA_CHECK(cudaMemcpy(shared_buf, host_data, sizeof(int) * buf_size, cudaMemcpyHostToDevice));
    nvshmem_barrier_all();

    int cross_pe = mype ^ 1;
    if (cross_pe < npes) {
        int *local_buf;
        CUDA_CHECK(cudaMalloc(&local_buf, sizeof(int)));

        get_value_kernel<<<1, 1>>>(local_buf, shared_buf, cross_pe);
        CUDA_CHECK(cudaDeviceSynchronize());

        int result = 0;
        CUDA_CHECK(cudaMemcpy(&result, local_buf, sizeof(int), cudaMemcpyDeviceToHost));
        int expected = cross_pe * 10;
        if (result != expected) {
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "Multi-team cross read: PE %d from PE %d, got %d, expected %d",
                     mype, cross_pe, result, expected);
            TEST_FAIL(mype, test_name, msg);
        }

        TEST_PRINT(mype, "  Cross-team read PE %d -> PE %d: OK (value=%d)", mype, cross_pe, result);
        CUDA_CHECK(cudaFree(local_buf));
    }

    nvshmem_barrier_all();

    nvshmem_team_sync(stride2_team);
    TEST_PRINT(mype, "  stride-2 team sync: OK");

    nvshmem_team_sync(stride4_team);
    TEST_PRINT(mype, "  stride-4 team sync: OK");

    free(host_data);
    nvshmem_free(shared_buf);
    nvshmem_team_destroy(stride4_team);
    nvshmem_team_destroy(stride2_team);
    nvshmem_barrier_all();

    TEST_PRINT(mype, "  CONFIRMED: Multiple teams can coexist and share the same sym heap.");
    TEST_PASS(mype, test_name);
}

// ===== main =====
int main(int argc, char *argv[]) {
    int mpi_rank, mpi_size;
    test_init_mpi_cuda(&argc, &argv, &mpi_rank, &mpi_size);

    test_init_nvshmem(mpi_rank, mpi_size);

    int mype = nvshmem_my_pe();
    int npes = nvshmem_n_pes();
    int num_devices;
    CUDA_CHECK(cudaGetDeviceCount(&num_devices));

    TEST_PRINT(mype, "============================================");
    TEST_PRINT(mype, "NVSHMEM Team & Buffer Visibility Test");
    TEST_PRINT(mype, "n_pes: %d, GPU count per node: %d", npes, num_devices);
    TEST_PRINT(mype, "============================================");

    test_buffer_global_visibility(mype, npes);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    test_buffer_cross_team_visibility(mype, npes);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    test_team_translate_pe(mype, npes);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    test_team_sync_isolation(mype, npes);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    test_multi_team_shared_buffer(mype, npes);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    if (mype == 0) {
        printf("\n============ ALL TESTS COMPLETED ============\n");
        fflush(stdout);
    }

    nvshmem_finalize();
    MPI_CHECK(MPI_Finalize());
    return 0;
}
