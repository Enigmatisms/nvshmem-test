/*
 * lib_b.cu — DeepEP-like NVSHMEM wrapper 实现
 *
 * 编译为独立 .so，内部静态链接 libnvshmem.a。
 * 所有 NVSHMEM 全局变量（nvshmemi_boot_handle 等）属于本 .so 的 BSS/data 段。
 *
 * 与 lib_a.so 的关键区别：
 *   - 支持 finalize + reinit 循环（模拟 DeepEP clear_buffer）
 *   - 使用不同的 communicator 切分策略（按 group_size）
 */

#include "lib_b.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>

// ===== 库内部状态（static，不跨 .so 共享）=====
static MPI_Comm s_world_comm  = MPI_COMM_NULL;
static MPI_Comm s_group_comm  = MPI_COMM_NULL;
static int s_mpi_rank    = -1;
static int s_mpi_size    = -1;
static int s_group_size  = -1;
static int s_group_rank  = -1;
static int s_group_id    = -1;
static bool s_initialized = false;
static int s_init_count   = 0;  // 跟踪 init 次数

// ===== Device kernel（在本 .so 的 device module 中）=====
// 批量 put kernel：将 count 个 int 发送到目标 PE
__global__ void lib_b_put_kernel(int *target, int *src, int count, int dest_pe) {
    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (idx < count) {
        nvshmem_int_p(target + idx, src[idx], dest_pe);
    }
}

// 验证 kernel：检查所有元素是否符合预期
__global__ void lib_b_check_kernel(int *buf, int *expected, int *error_count, int count) {
    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (idx < count && buf[idx] != expected[idx]) {
        atomicAdd(error_count, 1);
    }
}

// ===== API 实现 =====

extern "C" int lib_b_init(int mpi_rank, int mpi_size,
                          int group_size, MPI_Comm world_comm) {
    s_mpi_rank   = mpi_rank;
    s_mpi_size   = mpi_size;
    s_group_size = group_size;
    s_world_comm = world_comm;
    s_init_count++;

    // 按 group_size 切分 communicator（跨机分组：stride=group_size）
    // 16 PE, group_size=4 → group 0: [0,4,8,12], group 1: [1,5,9,13], ...
    s_group_id = mpi_rank % group_size;
    int rc = MPI_Comm_split(world_comm, s_group_id, mpi_rank, &s_group_comm);
    if (rc != MPI_SUCCESS) return -1;

    int group_actual_size;
    MPI_Comm_rank(s_group_comm, &s_group_rank);
    MPI_Comm_size(s_group_comm, &group_actual_size);

    // 在 group communicator 内生成并广播 UID
    nvshmemx_uniqueid_t uid;
    memset(&uid, 0, sizeof(uid));
    if (s_group_rank == 0) nvshmemx_get_uniqueid(&uid);
    MPI_Bcast(&uid, sizeof(uid), MPI_BYTE, 0, s_group_comm);

    // 初始化 NVSHMEM
    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
    nvshmemx_set_attr_uniqueid_args(s_group_rank, group_actual_size, &uid, &attr);
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);

    s_initialized = true;

    printf("[lib_b][Rank %d] init #%d OK: group_id=%d, group_rank=%d, "
           "group_size=%d, nvshmem my_pe=%d, n_pes=%d\n",
           mpi_rank, s_init_count, s_group_id, s_group_rank,
           group_actual_size, nvshmem_my_pe(), nvshmem_n_pes());
    fflush(stdout);
    return 0;
}

extern "C" int lib_b_ring_test(int mpi_rank, int test) {
    if (!s_initialized) {
        printf("[lib_b][Rank %d] ERROR: not initialized\n", mpi_rank);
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
        printf("[lib_b][Rank %d] ERROR: nvshmem_malloc or cudaMalloc failed\n", mpi_rank);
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

    lib_b_put_kernel<<<grid_size, BLOCK_SIZE>>>(buf, src, COUNT, next);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("[lib_b][Rank %d] CUDA error: %s\n", mpi_rank, cudaGetErrorString(err));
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
    lib_b_check_kernel<<<grid_size, BLOCK_SIZE>>>(buf, d_expected, d_error_count, COUNT);
    cudaDeviceSynchronize();

    int error_count = 0;
    cudaMemcpy(&error_count, d_error_count, sizeof(int), cudaMemcpyDeviceToHost);

    nvshmem_free(buf);
    cudaFree(src);
    cudaFree(d_expected);
    cudaFree(d_error_count);

    if (error_count > 0) {
        printf("[lib_b][Rank %d] FAIL: ring put got %d errors out of %d elements "
               "(mype=%d, npes=%d)\n",
               mpi_rank, error_count, COUNT, mype, npes);
        return -1;
    }

    printf("[lib_b][Rank %d] ring OK: PE %d recv %d elements (%.2f KB) from PE %d (n_pes=%d), test = %d\n",
           mpi_rank, mype, COUNT, BUF_SIZE / 1024.0, prev, npes, test);
    fflush(stdout);
    return 0;
}

extern "C" void lib_b_query(int *my_pe, int *n_pes) {
    if (s_initialized) {
        *my_pe = nvshmem_my_pe();
        *n_pes = nvshmem_n_pes();
    } else {
        *my_pe = -1;
        *n_pes = 0;
    }
}

extern "C" int lib_b_finalize(void) {
    if (!s_initialized) return -1;

    nvshmem_finalize();

    if (s_group_comm != MPI_COMM_NULL) {
        MPI_Comm_free(&s_group_comm);
        s_group_comm = MPI_COMM_NULL;
    }
    s_initialized = false;

    printf("[lib_b][Rank %d] finalize OK (init_count=%d)\n",
           s_mpi_rank, s_init_count);
    fflush(stdout);
    return 0;
}
