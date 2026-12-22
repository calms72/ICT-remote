#ifndef SYNC_BATCH_NORM_GATHER_STATS_TILING_DATA_H
#define SYNC_BATCH_NORM_GATHER_STATS_TILING_DATA_H

#include <cstdint>

struct SyncBatchNormGatherStatsTilingData {
    static constexpr uint32_t localPlaneCount = 35;
    int64_t totalNum;       // Number of channels (one element per output channel).
    int64_t blockFactor;    // Aligned channel range assigned to one vector core.
    int64_t ubFactor;       // Aligned capacity of a channel tile.
    float momentum;
    float eps;
    uint32_t countIsInt64;
    uint32_t splitOutputs;  // Short single-row case, one vector core per output group.
    int64_t rows;           // Number of rows of partial sums.
    int64_t countLength;    // One global count, or one count per row.
    float oldWeight;        // FP32 high part of 1 - decimal momentum.
    float momentumLow;      // Low parts for the running variance update.
    float oldWeightLow;
    uint32_t singleTileCapacity; // Maximum single-pass pitch supported by this UB.
};

#endif
