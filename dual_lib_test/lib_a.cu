/*
 * lib_a.cu — FlashMask-like NVSHMEM wrapper 实现
 *
 * 编译为独立 .so，内部静态链接 libnvshmem.a。
 * 所有 NVSHMEM 全局变量（nvshmemi_boot_handle 等）属于本 .so 的 BSS/data 段。
 *
 * 分组策略：stride=gpus_per_node 的跨节点分组
 *   16 PE, 8 GPU/node → 8 groups × 2 PEs: [0,8], [1,9], ..., [7,15]
 *   模拟 FlashMask CP group 的跨节点通信拓扑。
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
static bool s_initialized = false;

// ===== Device kernel（在本 .so 的 device module 中）=====
__global__ void lib_a_put_kernel(int *target, int value, int dest_pe) {
    nvshmem_int_p(target, value, dest_pe);
}

// ===== API 实现 =====

extern "C" int lib_a_init(int mpi_rank, int mpi_size,
                          int gpus_per_node, MPI_Comm world_comm) {
    s_mpi_rank = mpi_rank;

    // stride 分组：color = rank % gpus_per_node
    // 16 PE, gpus_per_node=8 → group 0: [0,8], group 1: [1,9], ..., group 7: [7,15]
    s_group_id = mpi_rank % gpus_per_node;
    int rc = MPI_Comm_split(world_comm, s_group_id, mpi_rank, &s_group_comm);
    if (rc != MPI_SUCCESS) return -1;

    MPI_Comm_rank(s_group_comm, &s_group_rank);
    MPI_Comm_size(s_group_comm, &s_group_size);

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

    printf("[lib_a][Rank %d] init OK: group_id=%d (stride=%d), group_rank=%d, "
           "group_size=%d, nvshmem my_pe=%d, n_pes=%d\n",
           mpi_rank, s_group_id, gpus_per_node, s_group_rank,
           s_group_size, nvshmem_my_pe(), nvshmem_n_pes());
    fflush(stdout);
    return 0;
}

extern "C" int lib_a_ring_test(int mpi_rank) {
    if (!s_initialized) {
        printf("[lib_a][Rank %d] ERROR: not initialized\n", mpi_rank);
        return -1;
    }

    int mype = nvshmem_my_pe();
    int npes = nvshmem_n_pes();

    // 分配 symmetric buffer
    int *buf = (int *)nvshmem_malloc(sizeof(int));
    if (!buf) {
        printf("[lib_a][Rank %d] ERROR: nvshmem_malloc failed\n", mpi_rank);
        return -1;
    }
    cudaMemset(buf, 0, sizeof(int));
    nvshmem_barrier_all();

    // Ring put: PE i → PE (i+1)%npes, value = mype + 1000
    int next = (mype + 1) % npes;
    lib_a_put_kernel<<<1, 1>>>(buf, mype + 1000, next);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("[lib_a][Rank %d] CUDA error: %s\n", mpi_rank, cudaGetErrorString(err));
        nvshmem_free(buf);
        return -1;
    }
    nvshmem_barrier_all();

    // 验证
    int result;
    cudaMemcpy(&result, buf, sizeof(int), cudaMemcpyDeviceToHost);
    int expected = ((mype - 1 + npes) % npes) + 1000;
    nvshmem_free(buf);

    if (result != expected) {
        printf("[lib_a][Rank %d] FAIL: ring put got %d, expected %d "
               "(mype=%d, npes=%d)\n",
               mpi_rank, result, expected, mype, npes);
        return -1;
    }

    printf("[lib_a][Rank %d] ring OK: PE %d recv %d from PE %d (n_pes=%d)\n",
           mpi_rank, mype, result, (mype - 1 + npes) % npes, npes);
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
