/*
 * test_team_buffer_visibility.cu
 *
 * 测试目标：验证 NVSHMEM 对称堆上分配的 buffer 在不同 team 间的可见性。
 *
 * 核心验证点：
 * 1. 一次 init 后，nvshmem_malloc 分配的 buffer 是否对所有 PE 可见（不受 team 限制）
 * 2. team A 的 PE 能否通过 RMA 操作访问不属于 team A 的 PE 的 buffer
 * 3. 不同 team 的 barrier/sync 是否只影响本 team 成员
 * 4. team_translate_pe 能否正确在不同 team 间映射 PE 编号
 *
 * 编译和运行见 Makefile 及 README。
 *
 * 启动方式：
 *   mpirun -np 8 ./test_team_buffer_visibility      # 推荐 8 GPU
 *   mpirun -np 16 ./test_team_buffer_visibility     # 16 GPU 更完整
 *   mpirun -np 4 ./test_team_buffer_visibility      # 最少 4 GPU
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cassert>
#include <vector>
#include <mpi.h>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>

// ===== 辅助宏 =====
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

// ===== GPU Kernels =====

// 从指定 PE 读取 int 值
__global__ void get_value_kernel(int *local_buf, int *remote_sym_buf, int source_pe) {
    *local_buf = nvshmem_int_g(remote_sym_buf, source_pe);
}

// 向指定 PE 写入 int 值
__global__ void put_value_kernel(int *target, int value, int dest_pe) {
    nvshmem_int_p(target, value, dest_pe);
}

// 向指定 PE 的 buffer 偏移位置写入值
__global__ void put_at_offset_kernel(int *target, int offset, int value, int dest_pe) {
    nvshmem_int_p(target + offset, value, dest_pe);
}

// ===== 测试 1: 对称 buffer 全局可见性 =====
void test_buffer_global_visibility(int mype, int npes) {
    const char* test_name = "Test1: Buffer Global Visibility";
    TEST_PRINT(mype, "--- %s ---", test_name);

    // 每个 PE 分配一块对称 buffer，写入自己的 PE 编号
    int *sym_buf = (int*)nvshmem_malloc(sizeof(int));
    if (!sym_buf) TEST_FAIL(mype, test_name, "nvshmem_malloc failed");

    int my_marker = mype * 1000 + 42;
    CUDA_CHECK(cudaMemcpy(sym_buf, &my_marker, sizeof(int), cudaMemcpyHostToDevice));
    nvshmem_barrier_all();

    // 每个 PE 尝试读取所有其他 PE 的 buffer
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

    // 创建两个 team：
    // Team A: 偶数 PE (0, 2, 4, ...)
    // Team B: 奇数 PE (1, 3, 5, ...)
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

    // 每个 PE 分配对称 buffer 并标记
    int *sym_buf = (int*)nvshmem_malloc(sizeof(int) * 2);
    if (!sym_buf) TEST_FAIL(mype, test_name, "nvshmem_malloc failed");

    int marker[2] = { mype * 100, mype * 100 + 1 };
    CUDA_CHECK(cudaMemcpy(sym_buf, marker, sizeof(int) * 2, cudaMemcpyHostToDevice));
    nvshmem_barrier_all();

    // 关键测试：偶数 PE 尝试读取奇数 PE 的 buffer（跨 team 读取）
    int *local_buf;
    CUDA_CHECK(cudaMalloc(&local_buf, sizeof(int)));

    if (mype % 2 == 0 && mype + 1 < npes) {
        // PE 0 读取 PE 1 的 buffer（PE 1 不在 EVEN team 中）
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
        // 奇数 PE 向偶数 PE 写入（跨 team 写入）
        int target_pe = mype - 1;
        put_at_offset_kernel<<<1, 1>>>(sym_buf, 1, mype * 999, target_pe);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    nvshmem_barrier_all();

    // 偶数 PE 验证是否收到奇数 PE 的跨 team 写入
    if (mype % 2 == 0 && mype + 1 < npes) {
        int result = 0;
        int *host_buf = (int*)malloc(sizeof(int) * 2);
        CUDA_CHECK(cudaMemcpy(host_buf, sym_buf, sizeof(int) * 2, cudaMemcpyDeviceToHost));
        result = host_buf[1];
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

    // 创建 stride=2 team
    nvshmem_team_t my_team;
    nvshmem_team_config_t team_cfg = {};
    int team_start = (mype % 2 == 0) ? 0 : 1;
    int team_stride = 2;
    int team_size = (mype % 2 == 0) ? ((npes + 1) / 2) : (npes / 2);

    int ret = nvshmem_team_split_strided(
        NVSHMEM_TEAM_WORLD, team_start, team_stride, team_size, &team_cfg, 0, &my_team);
    if (ret != 0) TEST_FAIL(mype, test_name, "team split failed");

    // 验证 team PE -> world PE 的映射
    int team_mype = nvshmem_team_my_pe(my_team);
    int world_pe = nvshmem_team_translate_pe(my_team, team_mype, NVSHMEM_TEAM_WORLD);

    TEST_PRINT(mype, "  team_pe=%d -> world_pe=%d (actual mype=%d)",
               team_mype, world_pe, mype);

    if (world_pe != mype) {
        TEST_FAIL(mype, test_name, "translate_pe mismatch!");
    }

    // 验证 team 中所有 PE 的映射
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

    // 创建两个 team
    nvshmem_team_t my_team;
    nvshmem_team_config_t team_cfg = {};
    int team_start = (mype % 2 == 0) ? 0 : 1;
    int team_stride = 2;
    int team_size = (mype % 2 == 0) ? ((npes + 1) / 2) : (npes / 2);

    int ret = nvshmem_team_split_strided(
        NVSHMEM_TEAM_WORLD, team_start, team_stride, team_size, &team_cfg, 0, &my_team);
    if (ret != 0) TEST_FAIL(mype, test_name, "team split failed");

    // 分配 sym buffer
    int *flag_buf = (int*)nvshmem_malloc(sizeof(int));
    if (!flag_buf) TEST_FAIL(mype, test_name, "nvshmem_malloc failed");
    CUDA_CHECK(cudaMemset(flag_buf, 0, sizeof(int)));
    nvshmem_barrier_all();

    // 每个 PE 向 team 中的下一个 PE 写入
    int team_mype = nvshmem_team_my_pe(my_team);
    int team_npes = nvshmem_team_n_pes(my_team);
    int next_team_pe = (team_mype + 1) % team_npes;
    int next_world_pe = nvshmem_team_translate_pe(my_team, next_team_pe, NVSHMEM_TEAM_WORLD);

    put_value_kernel<<<1, 1>>>(flag_buf, mype + 500, next_world_pe);
    CUDA_CHECK(cudaDeviceSynchronize());

    // 只同步自己 team 的成员
    nvshmem_team_sync(my_team);

    // 验证收到的值来自同 team 的 PE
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

// ===== 测试 5: 多个 team 共享同一 buffer（高级场景）=====
void test_multi_team_shared_buffer(int mype, int npes) {
    const char* test_name = "Test5: Multi-Team Shared Buffer";
    TEST_PRINT(mype, "--- %s ---", test_name);

    if (npes < 8) {
        TEST_PRINT(mype, "  SKIP: Need at least 8 PEs for this test.");
        return;
    }

    // 创建多个 team：
    // Team A (stride=4): PE 0, 4, 8, 12, ...
    // Team B (stride=4): PE 1, 5, 9, 13, ...
    // Team C (stride=4): PE 2, 6, 10, 14, ...
    // Team D (stride=4): PE 3, 7, 11, 15, ...
    nvshmem_team_t stride4_team;
    nvshmem_team_config_t cfg = {};
    int s4_start = mype % 4;
    int s4_stride = 4;
    int s4_size = 0;
    // 计算 stride=4 子组的大小
    for (int pe = s4_start; pe < npes; pe += s4_stride) {
        s4_size++;
    }

    int ret = nvshmem_team_split_strided(
        NVSHMEM_TEAM_WORLD, s4_start, s4_stride, s4_size, &cfg, 0, &stride4_team);
    if (ret != 0) TEST_FAIL(mype, test_name, "stride-4 team split failed");

    // 同时创建一个 stride=2 team（更大的子组，部分重叠）
    nvshmem_team_t stride2_team;
    int s2_start = mype % 2;
    int s2_stride = 2;
    int s2_size = (mype % 2 == 0) ? ((npes + 1) / 2) : (npes / 2);

    ret = nvshmem_team_split_strided(
        NVSHMEM_TEAM_WORLD, s2_start, s2_stride, s2_size, &cfg, 0, &stride2_team);
    if (ret != 0) TEST_FAIL(mype, test_name, "stride-2 team split failed");

    // 分配一个大的对称 buffer
    int buf_size = npes;
    int *shared_buf = (int*)nvshmem_malloc(sizeof(int) * buf_size);
    if (!shared_buf) TEST_FAIL(mype, test_name, "nvshmem_malloc failed");

    // 初始化 buffer：每个 PE 的 buf[i] = mype * 10 + i
    int *host_data = (int*)malloc(sizeof(int) * buf_size);
    for (int i = 0; i < buf_size; i++) {
        host_data[i] = mype * 10 + i;
    }
    CUDA_CHECK(cudaMemcpy(shared_buf, host_data, sizeof(int) * buf_size, cudaMemcpyHostToDevice));
    nvshmem_barrier_all();

    // Team A 的成员从 Team B 的成员读取数据（跨 team 读取共享 buffer）
    int s4_team_mype = nvshmem_team_my_pe(stride4_team);
    int s4_team_npes = nvshmem_team_n_pes(stride4_team);

    // 每个 PE 从对角 PE（mype XOR 1，即相邻不同 stride4_team 的 PE）读取
    int cross_pe = mype ^ 1;  // 翻转最低位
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

    // 在 stride-2 team 内做一次 sync
    nvshmem_team_sync(stride2_team);
    TEST_PRINT(mype, "  stride-2 team sync: OK");

    // 在 stride-4 team 内做一次 sync
    nvshmem_team_sync(stride4_team);
    TEST_PRINT(mype, "  stride-4 team sync: OK");

    // 清理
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
    MPI_CHECK(MPI_Init(&argc, &argv));

    int mpi_rank, mpi_size;
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &mpi_size));

    int num_devices;
    CUDA_CHECK(cudaGetDeviceCount(&num_devices));
    CUDA_CHECK(cudaSetDevice(mpi_rank % num_devices));

    // Init NVSHMEM with full world
    nvshmemx_uniqueid_t uid;
    memset(&uid, 0, sizeof(uid));
    if (mpi_rank == 0) {
        nvshmemx_get_uniqueid(&uid);
    }
    MPI_CHECK(MPI_Bcast(&uid, sizeof(uid), MPI_BYTE, 0, MPI_COMM_WORLD));

    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
    nvshmemx_set_attr_uniqueid_args(mpi_rank, mpi_size, &uid, &attr);
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);

    int mype = nvshmem_my_pe();
    int npes = nvshmem_n_pes();

    TEST_PRINT(mype, "============================================");
    TEST_PRINT(mype, "NVSHMEM Team & Buffer Visibility Test");
    TEST_PRINT(mype, "n_pes: %d, GPU count per node: %d", npes, num_devices);
    TEST_PRINT(mype, "============================================");

    // 测试 1: buffer 全局可见性
    test_buffer_global_visibility(mype, npes);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // 测试 2: 跨 team buffer 可见性
    test_buffer_cross_team_visibility(mype, npes);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // 测试 3: team translate PE
    test_team_translate_pe(mype, npes);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // 测试 4: team sync 隔离
    test_team_sync_isolation(mype, npes);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // 测试 5: 多 team 共享 buffer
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
