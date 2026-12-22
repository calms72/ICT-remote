/*!
 * \file sync_batch_norm_gather_stats.cpp
 * \brief SyncBatchNormGatherStats 算子 kernel 入口
 */

#include "sync_batch_norm_gather_stats.h"

template <uint32_t schMode>
__global__ __aicore__ void sync_batch_norm_gather_stats(GM_ADDR total_sum, GM_ADDR total_square_sum, GM_ADDR sample_count, GM_ADDR mean, GM_ADDR variance, GM_ADDR batch_mean, GM_ADDR batch_invstd, GM_ADDR new_mean, GM_ADDR new_variance, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SyncBatchNormGatherStatsTilingData);
    GET_TILING_DATA_WITH_STRUCT(SyncBatchNormGatherStatsTilingData, tilingData, tiling);
    constexpr bool shortRow = schMode == SYNCBATCHNORMGATHERSTATS_SHORT_HALF || schMode == SYNCBATCHNORMGATHERSTATS_SHORT_FLOAT;
    if constexpr (schMode == SYNCBATCHNORMGATHERSTATS_SHORT_HALF || schMode == SYNCBATCHNORMGATHERSTATS_STREAM_HALF) {
        NsSyncBatchNormGatherStats::SyncBatchNormGatherStats<half> op;
        op.Run<shortRow>(total_sum, total_square_sum, sample_count, mean, variance, batch_mean, batch_invstd, new_mean, new_variance, &tilingData);
    } else {
        NsSyncBatchNormGatherStats::SyncBatchNormGatherStats<float> op;
        op.Run<shortRow>(total_sum, total_square_sum, sample_count, mean, variance, batch_mean, batch_invstd, new_mean, new_variance, &tilingData);
    }
}
