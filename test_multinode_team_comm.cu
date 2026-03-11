/*
 * test_multinode_team_comm.cu
 *
 * 测试目标：2 机 16 PE 环境下，验证 finalize + re-init 后
 *            使用 team_split 创建不同通信子组并进行组内 all-to-all 通信。
 *
 * 测试场景：
 *   Test1: 16 PE 全局 all-to-all 通信（基线）
 *   Test2: finalize + re-init，验证跨节点通信仍然正常
 *   Test3: 4 个 stride-4 子组（每组 4 PE），组内 all-to-all
 *          组 0: PE {0,4,8,12}  组 1: PE {1,5,9,13}
 *          组 2: PE {2,6,10,14} 组 3: PE {3,7,11,15}
 *   Test4: 2 个按节点划分的子组（每组 8 PE），组内 all-to-all
 *          组 0: PE {0,1,2,3,4,5,6,7}  组 1: PE {8,9,10,11,12,13,14,15}
 *   Test5: 混合通信 — team 内 all-to-all + team 间跨组 put
 *   Test6: 多 team 共存 — 同一 init 下同时创建 stride-4 team 和 node-local team，
 *          两套 team 各自做组内 all-to-all，共享同一块 sym buffer，不 finalize
 *
 * 启动方式：
 *   mpirun -np 16 ./test_multinode_team_comm        # 2 机 x 8 GPU
 *   mpirun -np 8  ./test_multinode_team_comm         # 1 机 x 8 GPU (部分测试会跳过)
 *
 * 关键验证：
 *   - re-init 后 transport 是否正确重建
 *   - 跨节点 team 通信是否正常（stride-4 子组成员分布在不同节点）
 *   - 同节点 team vs 跨节点 team 的通信正确性
 */

#include "test_common.cuh"
#include <vector>

// ===== 辅助 kernel: 向指定 PE 的 buffer 偏移位置写入 =====
__global__ void put_at_offset_kernel(int *target, int offset, int value, int dest_pe) {
    nvshmem_int_p(target + offset, value, dest_pe);
}

// ===== 辅助 kernel: 从指定 PE 的 buffer 偏移位置读取 =====
__global__ void get_at_offset_kernel(int *local_buf, int *remote_buf, int offset, int source_pe) {
    *local_buf = nvshmem_int_g(remote_buf + offset, source_pe);
}

// ===== 辅助函数: 在 world PE 编号空间做 all-to-all put =====
//
// 每个 PE 向 peers[] 中的每个 PE 的 buf[my_slot] 位置写入 (mype*1000 + peer)。
// peers[] 是 world PE 编号数组，my_slot 是当前 PE 在通信组内的序号。
//
static void do_alltoall_put(int *sym_buf, int mype, int my_slot,
                            const int *peers, int group_size,
                            const char *test_name, int mpi_rank) {
    for (int i = 0; i < group_size; i++) {
        int target_pe = peers[i];
        int value = mype * 1000 + target_pe;
        put_at_offset_kernel<<<1, 1>>>(sym_buf, my_slot, value, target_pe);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

// ===== 辅助函数: 验证 all-to-all 结果 =====
static void verify_alltoall(int *sym_buf, int mype, int my_slot,
                             const int *peers, int group_size,
                             const char *test_name, int mpi_rank) {
    int *host_buf = (int*)malloc(sizeof(int) * group_size);
    CUDA_CHECK(cudaMemcpy(host_buf, sym_buf, sizeof(int) * group_size, cudaMemcpyDeviceToHost));

    int errors = 0;
    for (int i = 0; i < group_size; i++) {
        int expected = peers[i] * 1000 + mype;  // sender_pe * 1000 + my_pe
        if (host_buf[i] != expected) {
            TEST_PRINT(mpi_rank,
                "  MISMATCH: PE %d slot[%d] = %d, expected %d (from PE %d)",
                mype, i, host_buf[i], expected, peers[i]);
            errors++;
        }
    }

    if (errors > 0) {
        char msg[128];
        snprintf(msg, sizeof(msg), "%d alltoall mismatches", errors);
        TEST_FAIL(mpi_rank, test_name, msg);
    }
    free(host_buf);
}

// ===== 测试 1: 16 PE 全局 all-to-all（基线）=====
void test_global_alltoall(int mype, int npes, int mpi_rank) {
    const char* test_name = "Test1: Global 16-PE All-to-All";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    int *sym_buf = (int*)nvshmem_malloc(sizeof(int) * npes);
    if (!sym_buf) TEST_FAIL(mpi_rank, test_name, "nvshmem_malloc failed");

    // 清零
    CUDA_CHECK(cudaMemset(sym_buf, 0, sizeof(int) * npes));
    nvshmem_barrier_all();

    // all-to-all: 每个 PE 向所有 PE 写入
    int *peers = (int*)malloc(sizeof(int) * npes);
    for (int i = 0; i < npes; i++) peers[i] = i;

    do_alltoall_put(sym_buf, mype, mype, peers, npes, test_name, mpi_rank);
    nvshmem_barrier_all();

    verify_alltoall(sym_buf, mype, mype, peers, npes, test_name, mpi_rank);

    TEST_PRINT(mpi_rank, "  Global all-to-all: OK (%d PEs)", npes);

    free(peers);
    nvshmem_free(sym_buf);
    nvshmem_barrier_all();

    TEST_PASS(mpi_rank, test_name);
}

// ===== 测试 2: finalize + re-init 后跨节点通信 =====
void test_reinit_cross_node(int mype, int npes, int mpi_rank, int mpi_size) {
    const char* test_name = "Test2: Finalize + Re-init Cross-Node Communication";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    nvshmem_finalize();
    TEST_PRINT(mpi_rank, "  Finalized. Re-initializing...");

    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    test_init_nvshmem(mpi_rank, mpi_size);

    int new_mype = nvshmem_my_pe();
    int new_npes = nvshmem_n_pes();
    TEST_PRINT(mpi_rank, "  Re-init OK: my_pe=%d, n_pes=%d", new_mype, new_npes);

    if (new_mype != mype) TEST_FAIL(mpi_rank, test_name, "my_pe changed after re-init!");
    if (new_npes != npes) TEST_FAIL(mpi_rank, test_name, "n_pes changed after re-init!");

    // 跨节点环形 put 验证
    int *buf = (int*)nvshmem_malloc(sizeof(int));
    if (!buf) TEST_FAIL(mpi_rank, test_name, "nvshmem_malloc failed");
    CUDA_CHECK(cudaMemset(buf, 0, sizeof(int)));
    nvshmem_barrier_all();

    int next = (new_mype + 1) % new_npes;
    put_value_kernel<<<1, 1>>>(buf, new_mype + 200, next);
    CUDA_CHECK(cudaDeviceSynchronize());
    nvshmem_barrier_all();

    int result;
    CUDA_CHECK(cudaMemcpy(&result, buf, sizeof(int), cudaMemcpyDeviceToHost));
    int expected = ((new_mype - 1 + new_npes) % new_npes) + 200;
    if (result != expected) {
        char msg[128];
        snprintf(msg, sizeof(msg), "ring put after re-init: got %d, expected %d", result, expected);
        TEST_FAIL(mpi_rank, test_name, msg);
    }

    nvshmem_free(buf);
    nvshmem_barrier_all();

    TEST_PRINT(mpi_rank, "  Cross-node ring communication after re-init: OK");
    TEST_PASS(mpi_rank, test_name);
}

// ===== 测试 3: 4 个 stride-4 子组，组内 all-to-all =====
//
//  16 PE, stride=4:
//    Group 0: PE {0, 4, 8, 12}  — 跨两节点
//    Group 1: PE {1, 5, 9, 13}  — 跨两节点
//    Group 2: PE {2, 6, 10, 14} — 跨两节点
//    Group 3: PE {3, 7, 11, 15} — 跨两节点
//
void test_stride4_team_alltoall(int mype, int npes, int mpi_rank) {
    const char* test_name = "Test3: Stride-4 Teams (4 groups x 4 PEs) Intra-Team All-to-All";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    if (npes < 16) {
        TEST_PRINT(mpi_rank, "  SKIP: Need 16 PEs for stride-4 test (have %d).", npes);
        TEST_PASS(mpi_rank, test_name);
        return;
    }

    // 创建 stride-4 team
    nvshmem_team_t my_team;
    nvshmem_team_config_t team_cfg = {};

    int group_id = mype % 4;     // 属于哪个组
    int team_start = group_id;   // 组的起始 PE
    int team_stride = 4;
    int team_size = npes / 4;    // 每组 4 PE（当 npes=16）

    int ret = nvshmem_team_split_strided(
        NVSHMEM_TEAM_WORLD, team_start, team_stride, team_size,
        &team_cfg, 0, &my_team);
    if (ret != 0) TEST_FAIL(mpi_rank, test_name, "team_split_strided failed");

    int team_mype = nvshmem_team_my_pe(my_team);
    int team_npes = nvshmem_team_n_pes(my_team);

    // 构建 world PE 列表
    int *team_peers = (int*)malloc(sizeof(int) * team_npes);
    for (int i = 0; i < team_npes; i++) {
        team_peers[i] = nvshmem_team_translate_pe(my_team, i, NVSHMEM_TEAM_WORLD);
    }

    TEST_PRINT(mpi_rank, "  Group %d: team_pe=%d/%d, members={%d,%d,%d,%d}",
               group_id, team_mype, team_npes,
               team_peers[0], team_peers[1],
               (team_npes > 2) ? team_peers[2] : -1,
               (team_npes > 3) ? team_peers[3] : -1);

    // all-to-all 在组内
    int *sym_buf = (int*)nvshmem_malloc(sizeof(int) * team_npes);
    if (!sym_buf) TEST_FAIL(mpi_rank, test_name, "nvshmem_malloc failed");
    CUDA_CHECK(cudaMemset(sym_buf, 0, sizeof(int) * team_npes));
    nvshmem_barrier_all();

    do_alltoall_put(sym_buf, mype, team_mype, team_peers, team_npes, test_name, mpi_rank);
    nvshmem_team_sync(my_team);
    nvshmem_barrier_all();

    verify_alltoall(sym_buf, mype, team_mype, team_peers, team_npes, test_name, mpi_rank);

    TEST_PRINT(mpi_rank, "  Group %d intra-team all-to-all: OK (cross-node)", group_id);

    free(team_peers);
    nvshmem_free(sym_buf);
    nvshmem_team_destroy(my_team);
    nvshmem_barrier_all();

    TEST_PASS(mpi_rank, test_name);
}

// ===== 测试 4: 2 个节点子组（每组 8 PE），组内 all-to-all =====
//
//  Node 0: PE {0,1,2,3,4,5,6,7}
//  Node 1: PE {8,9,10,11,12,13,14,15}
//
void test_node_team_alltoall(int mype, int npes, int mpi_rank) {
    const char* test_name = "Test4: Node-Local Teams (2 groups x 8 PEs) Intra-Team All-to-All";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    if (npes < 16) {
        TEST_PRINT(mpi_rank, "  SKIP: Need 16 PEs for node-team test (have %d).", npes);
        TEST_PASS(mpi_rank, test_name);
        return;
    }

    int gpus_per_node = 8;
    nvshmem_team_t node_team;
    nvshmem_team_config_t team_cfg = {};

    int node_id = mype / gpus_per_node;
    int team_start = node_id * gpus_per_node;
    int team_stride = 1;
    int team_size = gpus_per_node;

    // 确保不越界
    if (team_start + team_size > npes) {
        team_size = npes - team_start;
    }

    int ret = nvshmem_team_split_strided(
        NVSHMEM_TEAM_WORLD, team_start, team_stride, team_size,
        &team_cfg, 0, &node_team);
    if (ret != 0) TEST_FAIL(mpi_rank, test_name, "team_split_strided failed");

    int team_mype = nvshmem_team_my_pe(node_team);
    int team_npes = nvshmem_team_n_pes(node_team);

    int *team_peers = (int*)malloc(sizeof(int) * team_npes);
    for (int i = 0; i < team_npes; i++) {
        team_peers[i] = nvshmem_team_translate_pe(node_team, i, NVSHMEM_TEAM_WORLD);
    }

    TEST_PRINT(mpi_rank, "  Node %d: team_pe=%d/%d, first_world_pe=%d",
               node_id, team_mype, team_npes, team_peers[0]);

    int *sym_buf = (int*)nvshmem_malloc(sizeof(int) * team_npes);
    if (!sym_buf) TEST_FAIL(mpi_rank, test_name, "nvshmem_malloc failed");
    CUDA_CHECK(cudaMemset(sym_buf, 0, sizeof(int) * team_npes));
    nvshmem_barrier_all();

    do_alltoall_put(sym_buf, mype, team_mype, team_peers, team_npes, test_name, mpi_rank);
    nvshmem_team_sync(node_team);
    nvshmem_barrier_all();

    verify_alltoall(sym_buf, mype, team_mype, team_peers, team_npes, test_name, mpi_rank);

    TEST_PRINT(mpi_rank, "  Node %d intra-node all-to-all: OK (node-local)", node_id);

    free(team_peers);
    nvshmem_free(sym_buf);
    nvshmem_team_destroy(node_team);
    nvshmem_barrier_all();

    TEST_PASS(mpi_rank, test_name);
}

// ===== 测试 5: 混合通信 — team 内 all-to-all + team 间跨组 put =====
//
//  先做 stride-4 组内 all-to-all（同 Test3），
//  然后每个 PE 向 "对面节点的同位 PE" 发一个跨组 put。
//  验证 team 内和 team 外的通信可以共存。
//
void test_mixed_intra_inter_team(int mype, int npes, int mpi_rank) {
    const char* test_name = "Test5: Mixed Intra-Team + Inter-Team Communication";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    if (npes < 16) {
        TEST_PRINT(mpi_rank, "  SKIP: Need 16 PEs (have %d).", npes);
        TEST_PASS(mpi_rank, test_name);
        return;
    }

    // 创建 stride-4 team
    nvshmem_team_t my_team;
    nvshmem_team_config_t team_cfg = {};
    int group_id = mype % 4;
    int team_start = group_id;
    int team_stride = 4;
    int team_size = npes / 4;

    int ret = nvshmem_team_split_strided(
        NVSHMEM_TEAM_WORLD, team_start, team_stride, team_size,
        &team_cfg, 0, &my_team);
    if (ret != 0) TEST_FAIL(mpi_rank, test_name, "team_split_strided failed");

    int team_mype = nvshmem_team_my_pe(my_team);
    int team_npes = nvshmem_team_n_pes(my_team);

    int *team_peers = (int*)malloc(sizeof(int) * team_npes);
    for (int i = 0; i < team_npes; i++) {
        team_peers[i] = nvshmem_team_translate_pe(my_team, i, NVSHMEM_TEAM_WORLD);
    }

    // Buffer layout: [0..team_npes-1] for intra-team, [team_npes] for inter-team
    int buf_size = team_npes + 1;
    int *sym_buf = (int*)nvshmem_malloc(sizeof(int) * buf_size);
    if (!sym_buf) TEST_FAIL(mpi_rank, test_name, "nvshmem_malloc failed");
    CUDA_CHECK(cudaMemset(sym_buf, 0, sizeof(int) * buf_size));
    nvshmem_barrier_all();

    // Phase A: Intra-team all-to-all（前 team_npes 个 slot）
    do_alltoall_put(sym_buf, mype, team_mype, team_peers, team_npes, test_name, mpi_rank);

    // Phase B: Inter-team put（最后一个 slot）
    // 每个 PE 向 "对面节点同位 PE" 写入。
    // PE 0 ↔ PE 8, PE 1 ↔ PE 9, ..., PE 7 ↔ PE 15
    int cross_pe = (mype < npes / 2) ? (mype + npes / 2) : (mype - npes / 2);
    int cross_value = mype * 7777 + 1;
    put_at_offset_kernel<<<1, 1>>>(sym_buf, team_npes, cross_value, cross_pe);
    CUDA_CHECK(cudaDeviceSynchronize());

    nvshmem_barrier_all();

    // Verify intra-team
    verify_alltoall(sym_buf, mype, team_mype, team_peers, team_npes, test_name, mpi_rank);
    TEST_PRINT(mpi_rank, "  Intra-team all-to-all: OK (group %d)", group_id);

    // Verify inter-team
    int *host_buf = (int*)malloc(sizeof(int) * buf_size);
    CUDA_CHECK(cudaMemcpy(host_buf, sym_buf, sizeof(int) * buf_size, cudaMemcpyDeviceToHost));

    int cross_result = host_buf[team_npes];
    int cross_expected = cross_pe * 7777 + 1;
    if (cross_result != cross_expected) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "Inter-team put: PE %d got %d from PE %d, expected %d",
                 mype, cross_result, cross_pe, cross_expected);
        TEST_FAIL(mpi_rank, test_name, msg);
    }
    TEST_PRINT(mpi_rank, "  Inter-team put (PE %d <-> PE %d): OK (value=%d)",
               mype, cross_pe, cross_result);

    free(host_buf);
    free(team_peers);
    nvshmem_free(sym_buf);
    nvshmem_team_destroy(my_team);
    nvshmem_barrier_all();

    TEST_PASS(mpi_rank, test_name);
}

// ===== 测试 6: 多 team 共存 — 不 finalize，同时持有两种 team =====
//
//  在同一个 16-PE world 上，同时创建两套不同拓扑的 team：
//
//  Team A (stride-4, 跨节点):        Team B (node-local, 同节点):
//    A0: {0, 4, 8, 12}                B0: {0, 1, 2, 3, 4, 5, 6, 7}
//    A1: {1, 5, 9, 13}                B1: {8, 9, 10, 11, 12, 13, 14, 15}
//    A2: {2, 6, 10, 14}
//    A3: {3, 7, 11, 15}
//
//  每个 PE 同时属于一个 Team A 和一个 Team B。
//  用同一块 sym buffer 的不同区域分别做两套 all-to-all，
//  验证两套 team 的通信互不干扰。
//
void test_dual_team_coexist(int mype, int npes, int mpi_rank) {
    const char* test_name = "Test6: Dual Team Coexistence (stride-4 + node-local)";
    TEST_PRINT(mpi_rank, "--- %s ---", test_name);

    if (npes < 16) {
        TEST_PRINT(mpi_rank, "  SKIP: Need 16 PEs (have %d).", npes);
        TEST_PASS(mpi_rank, test_name);
        return;
    }

    int gpus_per_node = 8;

    // ---- 创建 Team A: stride-4 (跨节点) ----
    nvshmem_team_t team_a;
    nvshmem_team_config_t cfg_a = {};
    int a_group_id = mype % 4;
    int a_start = a_group_id;
    int a_stride = 4;
    int a_size = npes / 4;  // 4

    int ret = nvshmem_team_split_strided(
        NVSHMEM_TEAM_WORLD, a_start, a_stride, a_size, &cfg_a, 0, &team_a);
    if (ret != 0) TEST_FAIL(mpi_rank, test_name, "Team A (stride-4) split failed");

    int a_mype = nvshmem_team_my_pe(team_a);
    int a_npes = nvshmem_team_n_pes(team_a);

    // ---- 创建 Team B: node-local (同节点) ----
    nvshmem_team_t team_b;
    nvshmem_team_config_t cfg_b = {};
    int b_node_id = mype / gpus_per_node;
    int b_start = b_node_id * gpus_per_node;
    int b_stride = 1;
    int b_size = gpus_per_node;
    if (b_start + b_size > npes) b_size = npes - b_start;

    ret = nvshmem_team_split_strided(
        NVSHMEM_TEAM_WORLD, b_start, b_stride, b_size, &cfg_b, 0, &team_b);
    if (ret != 0) TEST_FAIL(mpi_rank, test_name, "Team B (node-local) split failed");

    int b_mype = nvshmem_team_my_pe(team_b);
    int b_npes = nvshmem_team_n_pes(team_b);

    TEST_PRINT(mpi_rank,
        "  PE %d: Team A (stride-4 group %d): team_pe=%d/%d | Team B (node %d): team_pe=%d/%d",
        mype, a_group_id, a_mype, a_npes, b_node_id, b_mype, b_npes);

    // ---- 构建两套 world PE 列表 ----
    int *a_peers = (int*)malloc(sizeof(int) * a_npes);
    for (int i = 0; i < a_npes; i++)
        a_peers[i] = nvshmem_team_translate_pe(team_a, i, NVSHMEM_TEAM_WORLD);

    int *b_peers = (int*)malloc(sizeof(int) * b_npes);
    for (int i = 0; i < b_npes; i++)
        b_peers[i] = nvshmem_team_translate_pe(team_b, i, NVSHMEM_TEAM_WORLD);

    // ---- 分配 sym buffer ----
    // Layout: [0..a_npes-1] for Team A, [a_npes..a_npes+b_npes-1] for Team B
    int total_slots = a_npes + b_npes;
    int *sym_buf = (int*)nvshmem_malloc(sizeof(int) * total_slots);
    if (!sym_buf) TEST_FAIL(mpi_rank, test_name, "nvshmem_malloc failed");
    CUDA_CHECK(cudaMemset(sym_buf, 0, sizeof(int) * total_slots));
    nvshmem_barrier_all();

    // ---- Phase A: Team A 组内 all-to-all (slot 0..a_npes-1) ----
    // 每个 PE 向 Team A 中所有成员的 buf[a_mype] 写入 (mype*1000 + target)
    do_alltoall_put(sym_buf, mype, a_mype, a_peers, a_npes, test_name, mpi_rank);

    // ---- Phase B: Team B 组内 all-to-all (slot a_npes..a_npes+b_npes-1) ----
    // 注意 offset: Team B 用 sym_buf + a_npes 开始的区域
    for (int i = 0; i < b_npes; i++) {
        int target_pe = b_peers[i];
        int value = mype * 2000 + target_pe;  // 用 2000 系数区分 Team A/B
        put_at_offset_kernel<<<1, 1>>>(sym_buf, a_npes + b_mype, value, target_pe);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---- 同步: 先 team sync 各自的 team，再全局 barrier ----
    nvshmem_team_sync(team_a);
    nvshmem_team_sync(team_b);
    nvshmem_barrier_all();

    // ---- 验证 Team A 结果 ----
    int *host_buf = (int*)malloc(sizeof(int) * total_slots);
    CUDA_CHECK(cudaMemcpy(host_buf, sym_buf, sizeof(int) * total_slots, cudaMemcpyDeviceToHost));

    int errors = 0;
    for (int i = 0; i < a_npes; i++) {
        int expected = a_peers[i] * 1000 + mype;
        if (host_buf[i] != expected) {
            TEST_PRINT(mpi_rank,
                "  Team A MISMATCH: PE %d slot[%d] = %d, expected %d (from PE %d)",
                mype, i, host_buf[i], expected, a_peers[i]);
            errors++;
        }
    }
    if (errors == 0) {
        TEST_PRINT(mpi_rank, "  Team A (stride-4 group %d) all-to-all: OK", a_group_id);
    }

    // ---- 验证 Team B 结果 ----
    for (int i = 0; i < b_npes; i++) {
        int expected = b_peers[i] * 2000 + mype;
        if (host_buf[a_npes + i] != expected) {
            TEST_PRINT(mpi_rank,
                "  Team B MISMATCH: PE %d slot[%d] = %d, expected %d (from PE %d)",
                mype, a_npes + i, host_buf[a_npes + i], expected, b_peers[i]);
            errors++;
        }
    }
    if (errors == 0) {
        TEST_PRINT(mpi_rank, "  Team B (node %d) all-to-all: OK", b_node_id);
    }

    if (errors > 0) {
        char msg[128];
        snprintf(msg, sizeof(msg), "%d total mismatches across both teams", errors);
        TEST_FAIL(mpi_rank, test_name, msg);
    }

    // ---- 清理 ----
    free(host_buf);
    free(a_peers);
    free(b_peers);
    nvshmem_free(sym_buf);
    nvshmem_team_destroy(team_a);
    nvshmem_team_destroy(team_b);
    nvshmem_barrier_all();

    TEST_PRINT(mpi_rank, "  CONFIRMED: Two teams (stride-4 + node-local) coexist on same init.");
    TEST_PRINT(mpi_rank, "  No finalize needed. Both team all-to-all verified independently.");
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
            printf("ERROR: Minimum 8 PEs required (got %d).\n", mpi_size);
            printf("Recommended: mpirun -np 16 (2 nodes x 8 GPUs)\n");
        }
        MPI_Finalize();
        return 1;
    }

    test_init_nvshmem(mpi_rank, mpi_size);

    int mype = nvshmem_my_pe();
    int npes = nvshmem_n_pes();

    TEST_PRINT(mype, "====================================================");
    TEST_PRINT(mype, "NVSHMEM Multi-Node Team Communication Test");
    TEST_PRINT(mype, "n_pes: %d, GPU per node: %d, nodes: %d",
               npes, num_devices, (npes + num_devices - 1) / num_devices);
    TEST_PRINT(mype, "====================================================");

    // Test1: 全局 all-to-all 基线
    test_global_alltoall(mype, npes, mpi_rank);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // Test2: finalize + re-init 后跨节点通信
    test_reinit_cross_node(mype, npes, mpi_rank, mpi_size);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // Test3: 4 个 stride-4 跨节点子组, 组内 all-to-all
    test_stride4_team_alltoall(mype, npes, mpi_rank);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // Test4: 2 个节点子组, 组内 all-to-all
    test_node_team_alltoall(mype, npes, mpi_rank);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // Test5: 混合 team 内 + team 间通信
    test_mixed_intra_inter_team(mype, npes, mpi_rank);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    // Test6: 两种 team 共存（stride-4 + node-local），不 finalize，同一块 buffer
    test_dual_team_coexist(mype, npes, mpi_rank);
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));

    if (mype == 0) {
        printf("\n============ ALL TESTS COMPLETED ============\n");
        fflush(stdout);
    }

    nvshmem_finalize();
    MPI_CHECK(MPI_Finalize());
    return 0;
}
