#pragma once
/*
 * test_common.cuh
 *
 * NVSHMEM 单测公共头文件：错误检查宏、日志宏、通用 kernel 和辅助函数。
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mpi.h>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>

// ===== 错误检查 =====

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

// ===== 日志 =====

#define TEST_PRINT(rank, fmt, ...) do {                                      \
    printf("[Rank %d] " fmt "\n", rank, ##__VA_ARGS__);                      \
    fflush(stdout);                                                          \
} while(0)

#define TEST_PASS(rank, name) TEST_PRINT(rank, "PASS: %s", name)

#define TEST_FAIL(rank, name, reason) do {                                   \
    TEST_PRINT(rank, "FAIL: %s - %s", name, reason);                        \
    MPI_Abort(MPI_COMM_WORLD, 1);                                            \
} while(0)

// ===== 通用 Kernel =====

__global__ void put_value_kernel(int *target, int value, int dest_pe) {
    nvshmem_int_p(target, value, dest_pe);
}

__global__ void get_value_kernel(int *local_buf, int *remote_sym_buf, int source_pe) {
    *local_buf = nvshmem_int_g(remote_sym_buf, source_pe);
}

// ===== 辅助函数 =====

static inline void get_and_bcast_uid(int mpi_rank, nvshmemx_uniqueid_t *uid) {
    memset(uid, 0, sizeof(*uid));
    if (mpi_rank == 0) nvshmemx_get_uniqueid(uid);
    MPI_CHECK(MPI_Bcast(uid, sizeof(*uid), MPI_BYTE, 0, MPI_COMM_WORLD));
}

// 在指定 MPI communicator 内生成并广播 UID（rank 0 生成，其余 Bcast）
static inline void get_and_bcast_uid_comm(int comm_rank, nvshmemx_uniqueid_t *uid, MPI_Comm comm) {
    memset(uid, 0, sizeof(*uid));
    if (comm_rank == 0) nvshmemx_get_uniqueid(uid);
    MPI_CHECK(MPI_Bcast(uid, sizeof(*uid), MPI_BYTE, 0, comm));
}

// 标准 MPI + CUDA 初始化，返回 mpi_rank, mpi_size
static inline void test_init_mpi_cuda(int *argc, char ***argv,
                                      int *mpi_rank, int *mpi_size) {
    MPI_CHECK(MPI_Init(argc, argv));
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, mpi_rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, mpi_size));

    int num_devices;
    CUDA_CHECK(cudaGetDeviceCount(&num_devices));
    CUDA_CHECK(cudaSetDevice(*mpi_rank % num_devices));
}

// 标准 NVSHMEM init（UID 方式，全量 PE）
static inline void test_init_nvshmem(int mpi_rank, int mpi_size) {
    nvshmemx_uniqueid_t uid;
    get_and_bcast_uid(mpi_rank, &uid);

    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
    nvshmemx_set_attr_uniqueid_args(mpi_rank, mpi_size, &uid, &attr);
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);
}
