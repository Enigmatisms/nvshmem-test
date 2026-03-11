#pragma once
/*
 * lib_a.h — FlashMask-like NVSHMEM wrapper
 *
 * 模拟 FlashMask 的 NVSHMEM 使用方式：
 *   - 按 node 切分 MPI communicator，创建 per-node 的 NVSHMEM world
 *   - init 后保持 active 状态，不主动 finalize
 *   - 每个 node 内的 GPU 构成一个独立的 NVSHMEM world
 *
 * 此库编译为 .so，内部静态链接 libnvshmem.a。
 * 通过 -Bsymbolic + --exclude-libs,ALL 确保 NVSHMEM 符号不泄露。
 */

#include <mpi.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LIB_A_EXPORT __attribute__((visibility("default")))

/*
 * 初始化 lib_a 的 NVSHMEM world（per-node 切分）。
 *   mpi_rank, mpi_size: 全局 MPI rank 和 size
 *   gpus_per_node:      每个 node 的 GPU 数（用于切分 communicator）
 *   world_comm:         全局 MPI communicator
 * 返回 0 表示成功。
 */
LIB_A_EXPORT int lib_a_init(int mpi_rank, int mpi_size,
                            int gpus_per_node, MPI_Comm world_comm);

/*
 * 在 lib_a 的 NVSHMEM world 内执行 ring put 测试。
 *   PE i → PE (i+1)%n_pes, value = pe + 1000
 * 返回 0 表示验证通过。
 */
LIB_A_EXPORT int lib_a_ring_test(int mpi_rank);

/*
 * 查询 lib_a 的 NVSHMEM 状态。
 */
LIB_A_EXPORT void lib_a_query(int *my_pe, int *n_pes);

/*
 * 清理 lib_a 的 NVSHMEM world。
 */
LIB_A_EXPORT int lib_a_finalize(void);

#ifdef __cplusplus
}
#endif
