#pragma once
/*
 * lib_b.h — DeepEP-like NVSHMEM wrapper
 *
 * 模拟 DeepEP 的 NVSHMEM 使用方式：
 *   - 按 group_size 切分 MPI communicator，创建多个小 world
 *   - 支持 finalize + reinit 循环（模拟 clear_buffer 行为）
 *   - 每个 group 构成一个独立的 NVSHMEM world
 *
 * 此库编译为 .so，内部静态链接 libnvshmem.a。
 * 通过 -Bsymbolic + --exclude-libs,ALL 确保 NVSHMEM 符号不泄露。
 */

#include <mpi.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LIB_B_EXPORT __attribute__((visibility("default")))

/*
 * 初始化 lib_b 的 NVSHMEM world（按 group_size 切分）。
 *   mpi_rank, mpi_size: 全局 MPI rank 和 size
 *   group_size:         每组的 PE 数（如 4 → 四个 4-PE worlds）
 *   world_comm:         全局 MPI communicator
 * 返回 0 表示成功。
 */
LIB_B_EXPORT int lib_b_init(int mpi_rank, int mpi_size,
                            int group_size, MPI_Comm world_comm);

/*
 * 在 lib_b 的 NVSHMEM world 内执行 ring put 测试。
 *   PE i → PE (i+1)%n_pes, value = pe + 2000
 * 返回 0 表示验证通过。
 */
LIB_B_EXPORT int lib_b_ring_test(int mpi_rank, int test = 0);

/*
 * 查询 lib_b 的 NVSHMEM 状态。
 */
LIB_B_EXPORT void lib_b_query(int *my_pe, int *n_pes);

/*
 * 清理 lib_b 的 NVSHMEM world。
 * finalize 后可以再次调用 lib_b_init 进行 reinit（模拟 DeepEP clear_buffer）。
 * 注意：bootstrap lock 会保留首次 init 的 pg_rank/pg_size。
 */
LIB_B_EXPORT int lib_b_finalize(void);

#ifdef __cplusplus
}
#endif
