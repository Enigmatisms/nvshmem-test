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
 * 分组模式：
 *   LIB_A_MODE_STRIDE — stride 跨节点分组（原有行为）
 *     16 PE, gpus_per_node=8 → 8 groups × 2 PEs: [0,8], [1,9], ..., [7,15]
 *   LIB_A_MODE_FULL   — 全量 PE 组成一个大组
 *     16 PE → 1 group × 16 PEs: [0,1,2,...,15]
 */
#define LIB_A_MODE_STRIDE  0
#define LIB_A_MODE_FULL    1

/*
 * 初始化 lib_a 的 NVSHMEM world。
 *   mpi_rank, mpi_size: 全局 MPI rank 和 size
 *   gpus_per_node:      每个 node 的 GPU 数（MODE_STRIDE 时用作 stride 值，
 *                        MODE_FULL 时忽略）
 *   world_comm:         全局 MPI communicator
 *   mode:               分组模式，LIB_A_MODE_STRIDE 或 LIB_A_MODE_FULL
 *                        默认 LIB_A_MODE_STRIDE（兼容原有行为）
 *
 * 返回 0 表示成功。
 */
LIB_A_EXPORT int lib_a_init(int mpi_rank, int mpi_size,
                            int gpus_per_node, MPI_Comm world_comm,
                            int mode = LIB_A_MODE_STRIDE);

/*
 * 在 lib_a 的 NVSHMEM world 内执行 ring put 测试。
 *   PE i → PE (i+1)%n_pes, value = pe + 1000
 * 返回 0 表示验证通过。
 */
LIB_A_EXPORT int lib_a_ring_test(int mpi_rank, int test = 0);

/*
 * Hang 复现测试：用 expected_npes（调用者期望的 world size）做通信目标。
 *
 * 生产环境中 FlashMask 按 MPI world size 计算通信目标，
 * 但符号泄漏导致实际 NVSHMEM world 只有 lib_b 的子组大小。
 * 当 expected_npes > 实际 n_pes 时：
 *   put 到不存在的 PE → HANG（复现生产环境行为）
 *
 * 设计：PE 0 向 PE (expected_npes-1) 做 put，
 *       如果 expected_npes > 实际 n_pes，目标 PE 不存在 → hang。
 *
 * 返回 0 表示通信正常（说明符号隔离正确，或 expected_npes <= 实际 n_pes）。
 */
LIB_A_EXPORT int lib_a_hang_test(int mpi_rank, int expected_npes);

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
