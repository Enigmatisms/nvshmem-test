#pragma once
/*
 * lib_a.h — FlashMask-like NVSHMEM wrapper
 *
 * 模拟 FlashMask 的 NVSHMEM 使用方式：
 *   - 以 stride=gpus_per_node 切分 MPI communicator，创建跨节点 2-PE worlds
 *     例如 16 PE / 8 GPU-per-node: [0,8], [1,9], ..., [7,15]
 *   - init 后保持 active 状态，不主动 finalize
 *   - 模拟 CP group 跨节点通信（FlashMask overlap 场景）
 *
 * 此库编译为 .so，内部静态链接 libnvshmem.a。
 * 通过 -Bsymbolic + --exclude-libs,ALL + version-script 确保 NVSHMEM 符号不泄露。
 */

#include <mpi.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LIB_A_EXPORT __attribute__((visibility("default")))

/*
 * 初始化 lib_a 的 NVSHMEM world（stride 跨节点切分）。
 *   mpi_rank, mpi_size: 全局 MPI rank 和 size
 *   gpus_per_node:      每个 node 的 GPU 数（用作 stride 值）
 *   world_comm:         全局 MPI communicator
 *
 * 分组策略：color = mpi_rank % gpus_per_node
 *   16 PE, gpus_per_node=8 → 8 groups × 2 PEs:
 *   group 0: [0, 8], group 1: [1, 9], ..., group 7: [7, 15]
 *
 * 返回 0 表示成功。
 */
LIB_A_EXPORT int lib_a_init(int mpi_rank, int mpi_size,
                            int gpus_per_node, MPI_Comm world_comm);

/*
 * 在 lib_a 的 NVSHMEM world 内执行 ring put 测试。
 *   PE i → PE (i+1)%n_pes, value = pe + 1000
 * 返回 0 表示验证通过。
 */
LIB_A_EXPORT int lib_a_ring_test(int mpi_rank, int test = 0);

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
