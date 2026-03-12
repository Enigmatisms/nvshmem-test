/*
 * lib_a.cu — FlashMask-like NVSHMEM wrapper 实现
 *
 * 编译为独立 .so，内部静态链接 libnvshmem.a。
 * 所有 NVSHMEM 全局变量（nvshmemi_boot_handle 等）属于本 .so 的 BSS/data 段。
 *
 * 分组策略（通过 mode 参数选择）：
 *   MODE_STRIDE: stride=gpus_per_node 的跨节点分组
 *     16 PE, 8 GPU/node → 8 groups × 2 PEs: [0,8], [1,9], ..., [7,15]
 *     模拟 FlashMask CP group 的跨节点通信拓扑。
 *   MODE_FULL: 全量 PE 组成一个大组
 *     16 PE → 1 group × 16 PEs: [0,1,2,...,15]
 *     用于复现两模块先后 init 不同拓扑时的 hang 问题。
 */

#include "lib_a.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>

// ===== 库内部状态（static，不跨 .so 共享）=====
static MPI_Comm s_group_comm = MPI_COMM_NULL;
static int s_group_rank = -1;
static int s_group_size = -1;
static int s_group_id   = -1;
static int s_mpi_rank   = -1;
static int s_mode        = LIB_A_MODE_FULL;
static bool s_initialized = false;

// ===== Device kernel（在本 .so 的 device module 中）=====
// 批量 put kernel：将 count 个 int 发送到目标 PE
__global__ void lib_a_put_kernel(int *target, int *src, int count, int dest_pe) {
    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (idx < count) {
        nvshmem_int_p(target + idx, src[idx], dest_pe);
    }
}

// 验证 kernel：检查所有元素是否符合预期
__global__ void lib_a_check_kernel(int *buf, int *expected, int *error_count, int count) {
    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (idx < count && buf[idx] != expected[idx]) {
        atomicAdd(error_count, 1);
    }
}

// ===== API 实现 =====

extern "C" int lib_a_init(int mpi_rank, int mpi_size,
                          int gpus_per_node, MPI_Comm world_comm,
                          int mode) {
    s_mpi_rank = mpi_rank;
    s_mode = mode;

    if (mode == LIB_A_MODE_FULL) {
        // 全量模式：所有 PE 组成一个大组
        // 16 PE → 1 group × 16 PEs: [0,1,2,...,15]
        s_group_id = 0;
        int rc = MPI_Comm_dup(world_comm, &s_group_comm);
        if (rc != MPI_SUCCESS) return -1;

        MPI_Comm_rank(s_group_comm, &s_group_rank);
        MPI_Comm_size(s_group_comm, &s_group_size);
    } else {
        // stride 分组：color = rank % gpus_per_node
        // 16 PE, gpus_per_node=8 → group 0: [0,8], group 1: [1,9], ..., group 7: [7,15]
        s_group_id = mpi_rank % gpus_per_node;
        int rc = MPI_Comm_split(world_comm, s_group_id, mpi_rank, &s_group_comm);
        if (rc != MPI_SUCCESS) return -1;

        MPI_Comm_rank(s_group_comm, &s_group_rank);
        MPI_Comm_size(s_group_comm, &s_group_size);
    }

    // 在 group communicator 内生成并广播 UID
    nvshmemx_uniqueid_t uid;
    memset(&uid, 0, sizeof(uid));
    if (s_group_rank == 0) nvshmemx_get_uniqueid(&uid);
    MPI_Bcast(&uid, sizeof(uid), MPI_BYTE, 0, s_group_comm);

    // 初始化 NVSHMEM
    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
    nvshmemx_set_attr_uniqueid_args(s_group_rank, s_group_size, &uid, &attr);
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);

    s_initialized = true;

    const char *mode_str = (mode == LIB_A_MODE_FULL) ? "FULL" : "STRIDE";
    printf("[lib_a][Rank %d] init OK: mode=%s, group_id=%d, group_rank=%d, "
           "group_size=%d, nvshmem my_pe=%d, n_pes=%d\n",
           mpi_rank, mode_str, s_group_id, s_group_rank,
           s_group_size, nvshmem_my_pe(), nvshmem_n_pes());
    fflush(stdout);
    return 0;
}

extern "C" int lib_a_ring_test(int mpi_rank, int test) {
    if (!s_initialized) {
        printf("[lib_a][Rank %d] ERROR: not initialized\n", mpi_rank);
        return -1;
    }

    int mype = nvshmem_my_pe();
    int npes = nvshmem_n_pes();

    // 更大的数据量：256KB = 65536 个 int
    const int COUNT = 65536;
    const size_t BUF_SIZE = sizeof(int) * COUNT;

    // 分配 symmetric buffer 和本地源数据
    int *buf = (int *)nvshmem_malloc(BUF_SIZE);
    int *src = nullptr;
    cudaMalloc(&src, BUF_SIZE);
    int *d_error_count = nullptr;
    cudaMalloc(&d_error_count, sizeof(int));

    if (!buf || !src || !d_error_count) {
        printf("[lib_a][Rank %d] ERROR: nvshmem_malloc or cudaMalloc failed\n", mpi_rank);
        if (buf) nvshmem_free(buf);
        if (src) cudaFree(src);
        if (d_error_count) cudaFree(d_error_count);
        return -1;
    }

    // 初始化源数据：每个元素 = mype * COUNT + i（便于验证）
    int *h_src = new int[COUNT];
    for (int i = 0; i < COUNT; i++) {
        h_src[i] = mype * COUNT + i;
    }
    cudaMemcpy(src, h_src, BUF_SIZE, cudaMemcpyHostToDevice);
    delete[] h_src;

    cudaMemset(buf, 0, BUF_SIZE);
    nvshmem_barrier_all();

    // Ring put: PE i → PE (i+1)%npes，批量发送 COUNT 个 int
    int next = (mype + 1) % npes;
    const int BLOCK_SIZE = 256;
    int grid_size = (COUNT + BLOCK_SIZE - 1) / BLOCK_SIZE;

    lib_a_put_kernel<<<grid_size, BLOCK_SIZE>>>(buf, src, COUNT, next);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("[lib_a][Rank %d] CUDA error: %s\n", mpi_rank, cudaGetErrorString(err));
        nvshmem_free(buf);
        cudaFree(src);
        cudaFree(d_error_count);
        return -1;
    }
    nvshmem_barrier_all();

    // 验证：期望接收来自 prev PE 的数据
    int prev = (mype - 1 + npes) % npes;
    int *h_expected = new int[COUNT];
    for (int i = 0; i < COUNT; i++) {
        h_expected[i] = prev * COUNT + i;
    }
    int *d_expected = nullptr;
    cudaMalloc(&d_expected, BUF_SIZE);
    cudaMemcpy(d_expected, h_expected, BUF_SIZE, cudaMemcpyHostToDevice);
    delete[] h_expected;

    cudaMemset(d_error_count, 0, sizeof(int));
    lib_a_check_kernel<<<grid_size, BLOCK_SIZE>>>(buf, d_expected, d_error_count, COUNT);
    cudaDeviceSynchronize();

    int error_count = 0;
    cudaMemcpy(&error_count, d_error_count, sizeof(int), cudaMemcpyDeviceToHost);

    nvshmem_free(buf);
    cudaFree(src);
    cudaFree(d_expected);
    cudaFree(d_error_count);

    if (error_count > 0) {
        printf("[lib_a][Rank %d] FAIL: ring put got %d errors out of %d elements "
               "(mype=%d, npes=%d)\n",
               mpi_rank, error_count, COUNT, mype, npes);
        return -1;
    }

    printf("[lib_a][Rank %d] ring OK: PE %d recv %d elements (%.2f KB) from PE %d (n_pes=%d), test = %d\n",
           mpi_rank, mype, COUNT, BUF_SIZE / 1024.0, prev, npes, test);
    fflush(stdout);
    return 0;
}

extern "C" int lib_a_hang_test(int mpi_rank, int expected_npes) {
    if (!s_initialized) {
        printf("[lib_a][Rank %d] hang_test: ERROR not initialized\n", mpi_rank);
        return -1;
    }

    int mype = nvshmem_my_pe();
    int actual_npes = nvshmem_n_pes();

    printf("[lib_a][Rank %d] hang_test: mype=%d, actual_npes=%d, expected_npes=%d%s\n",
           mpi_rank, mype, actual_npes, expected_npes,
           (actual_npes < expected_npes) ? " → MISMATCH, will hang!" : " → OK");
    fflush(stdout);

    // 分配 symmetric buffer
    int *buf = (int *)nvshmem_malloc(sizeof(int));
    if (!buf) {
        printf("[lib_a][Rank %d] hang_test: nvshmem_malloc failed\n", mpi_rank);
        return -1;
    }
    cudaMemset(buf, 0, sizeof(int));
    nvshmem_barrier_all();

    // 用 expected_npes 做 ring target（模拟生产环境的通信模式）
    // 当 expected_npes > actual_npes 时，target PE 不存在 → HANG
    int target_pe = (mype + 1) % expected_npes;

    printf("[lib_a][Rank %d] hang_test: PE %d → put to PE %d (expected_npes=%d)\n",
           mpi_rank, mype, target_pe, expected_npes);
    fflush(stdout);

    int val = mype + 7000;
    nvshmem_int_p(buf, val, target_pe);

    // 如果 put 没有 hang，做 barrier 收尾
    nvshmem_barrier_all();

    nvshmem_free(buf);

    printf("[lib_a][Rank %d] hang_test: PASS (no hang)\n", mpi_rank);
    fflush(stdout);
    return 0;
}

extern "C" void lib_a_query(int *my_pe, int *n_pes) {
    if (s_initialized) {
        *my_pe = nvshmem_my_pe();
        *n_pes = nvshmem_n_pes();
    } else {
        *my_pe = -1;
        *n_pes = 0;
    }
}

extern "C" int lib_a_finalize(void) {
    if (!s_initialized) return -1;

    nvshmem_finalize();

    if (s_group_comm != MPI_COMM_NULL) {
        MPI_Comm_free(&s_group_comm);
        s_group_comm = MPI_COMM_NULL;
    }
    s_initialized = false;

    printf("[lib_a][Rank %d] finalize OK\n", s_mpi_rank);
    fflush(stdout);
    return 0;
}
