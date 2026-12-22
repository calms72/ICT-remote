#include <algorithm>
#include <cmath>
#include <limits>

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/tiling_context.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/sync_batch_norm_gather_stats_tiling_data.h"
#include "../op_kernel/sync_batch_norm_gather_stats_tiling_key.h"

namespace optiling {
namespace {

constexpr int64_t kChannelAlign = 64;     // One FP32 vector repeat.
constexpr int64_t kChannelsPerCore = 256;
constexpr int64_t kMaxTileChannels = 2048;
constexpr uint64_t kBytesPerChannel = 72; // Upper bound for queues and temporary tensors.
constexpr uint64_t kUbReserve = 8192 + 32;     // Select on 910B requires shared temporary space.

int64_t CeilDivPositive(int64_t x, int64_t y)
{
    return x / y + (x % y != 0);
}

// Scale an integer significand in exact powers of ten (up to 10^18 per
// step). Retain the division/product residual across steps for tiny weights.
double ScaleDecimal(double significand, int exponent)
{
    double high = significand;
    double low = 0.0;
    while (exponent != 0) {
        const int step = std::max(-18, std::min(exponent, 18));
        const double scale = std::pow(10.0, std::abs(step));
        const double next = step < 0 ? high / scale : high * scale;
        low = step < 0 ? (std::fma(-next, scale, high) + low) / scale
                       : std::fma(high, scale, -next) + low * scale;
        high = next;
        exponent -= step;
    }
    return high + low;
}

// GE stores an attribute in FP32, while the reference evaluates 1 - momentum
// and the unbiased variance coefficient from a Python float (binary64).
// Recover a shortest decimal that maps to the advertised FP32 value.
double RoundTripMomentum(float momentum)
{
    const double value = momentum;
    if (value == 0.0 || !std::isfinite(value)) {
        return value;
    }
    const int exponent = static_cast<int>(std::floor(std::log10(std::fabs(value))));
    long double scale = std::pow(10.0L, -exponent);
    for (int digit = 0; digit < std::numeric_limits<float>::max_digits10; ++digit, scale *= 10.0L) {
        const long double scaled = value * scale;
        const long double nearest = std::nearbyint(scaled);
        const double candidate = static_cast<double>(nearest / scale);
        if (static_cast<float>(candidate) == momentum) {
            return ScaleDecimal(static_cast<double>(nearest), exponent - digit);
        }
        // At powers of two the two halves of a float's rounding interval can differ.
        const long double direction = nearest > scaled ? -1.0L : 1.0L;
        const double neighbor = static_cast<double>((nearest + direction) / scale);
        if (static_cast<float>(neighbor) == momentum) {
            return ScaleDecimal(static_cast<double>(nearest + direction), exponent - digit);
        }
    }
    return value;
}

bool ReadShape(gert::TilingContext* context, SyncBatchNormGatherStatsTilingData& tiling)
{
    const auto* sum = context->GetInputShape(0);
    const auto* square = context->GetInputShape(1);
    const auto* count = context->GetInputShape(2);
    const auto* mean = context->GetInputShape(3);
    const auto* variance = context->GetInputShape(4);
    if (!sum || !square || !count || !mean || !variance) {
        return false;
    }
    const auto& stats = sum->GetStorageShape();
    const auto& running = mean->GetStorageShape();
    const auto rank = stats.GetDimNum();
    if ((rank != 1 && rank != 2) || running.GetDimNum() != 1 ||
        square->GetStorageShape() != stats || variance->GetStorageShape() != running) {
        return false;
    }
    const int64_t channels = running.GetDim(0);
    const int64_t rows = (rank == 2) ? stats.GetDim(0) : 1;
    const int64_t countLength = count->GetStorageShape().GetShapeSize();
    if (rows <= 0 || channels < 0 || stats.GetDim(rank - 1) != channels ||
        (countLength != 1 && countLength != rows)) {
        return false;
    }
    // The kernel addresses every row as row * channels + channelOffset.
    if (channels > std::numeric_limits<int64_t>::max() / rows ||
        channels > std::numeric_limits<int64_t>::max() - kChannelAlign) {
        return false;
    }
    // The kernel writes C contiguous values into each output. A graph
    // frontend can supply [1,C], but a count-shaped [1] cannot hold C > 1.
    for (size_t i = 0; i < 4; ++i) {
        const auto* output = context->GetOutputShape(i);
        if (output == nullptr || output->GetStorageShape().GetShapeSize() < channels) {
            return false;
        }
    }
    tiling.totalNum = channels;
    tiling.rows = rows;
    tiling.countLength = countLength;
    return true;
}

ge::graphStatus SyncBatchNormGatherStatsTilingFunc(gert::TilingContext* context)
{
    auto* platformInfo = context->GetPlatformInfo();
    auto* tiling = context->GetTilingData<SyncBatchNormGatherStatsTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    const auto* statsDesc = context->GetInputDesc(0);
    const auto* countDesc = context->GetInputDesc(2);
    if (!platformInfo || !tiling || !workspace || !statsDesc || !countDesc || !ReadShape(context, *tiling)) {
        return ge::GRAPH_FAILED;
    }
    const auto statsType = statsDesc->GetDataType();
    const auto countType = countDesc->GetDataType();
    if ((statsType != ge::DT_FLOAT16 && statsType != ge::DT_FLOAT) ||
        (countType != ge::DT_INT32 && countType != ge::DT_INT64)) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (ubBytes < kUbReserve + kBytesPerChannel * kChannelAlign) {
        return ge::GRAPH_FAILED;
    }
    const int64_t aiv = std::max<int64_t>(1, platform.GetCoreNumAiv());
    const int64_t liveChannels = std::max<int64_t>(1, tiling->totalNum);
    const int64_t targetCores = std::min(aiv, CeilDivPositive(liveChannels, kChannelsPerCore));
    const int64_t channelsPerCore = CeilDivPositive(liveChannels, targetCores);
    tiling->blockFactor = CeilDivPositive(channelsPerCore, kChannelAlign) * kChannelAlign;
    const int64_t tileCapacity = std::min<uint64_t>((ubBytes - kUbReserve) / kBytesPerChannel, kMaxTileChannels);
    tiling->ubFactor = std::min(tiling->blockFactor, tileCapacity / kChannelAlign * kChannelAlign);

    const auto* attrs = context->GetAttrs();
    const float* momentum = (attrs && attrs->GetAttrNum() > 0) ? attrs->GetFloat(0) : nullptr;
    const float* eps = (attrs && attrs->GetAttrNum() > 1) ? attrs->GetFloat(1) : nullptr;
    tiling->momentum = momentum ? *momentum : 0.1f;
    const double decimalMomentum = RoundTripMomentum(tiling->momentum);
    const double oldWeight = 1.0 - decimalMomentum;
    tiling->oldWeight = static_cast<float>(oldWeight);
    tiling->momentumLow = std::isfinite(decimalMomentum) ? static_cast<float>(decimalMomentum - tiling->momentum) : 0.0f;
    tiling->oldWeightLow = std::isfinite(oldWeight) ? static_cast<float>(oldWeight - tiling->oldWeight) : 0.0f;
    uint64_t available = ubBytes - kUbReserve;
    uint64_t bytesPerLane = SyncBatchNormGatherStatsTilingData::localPlaneCount * sizeof(float);
    if (tiling->rows >= 2 && tiling->rows <= 8) {
        const uint64_t rows = static_cast<uint64_t>(tiling->rows);
        const uint64_t inputBytes = statsType == ge::DT_FLOAT ? sizeof(float) : sizeof(uint16_t);
        bytesPerLane = (2 * rows + 2) * inputBytes + 4 * sizeof(float)
            + std::max<uint64_t>(10, 2 * rows) * sizeof(float);
        if (statsType == ge::DT_FLOAT) bytesPerLane += (2 * rows + 2) * sizeof(uint16_t);
        available -= 64; // Up to eight int64 counts, including DMA alignment.
    }
    tiling->singleTileCapacity = available >= bytesPerLane * 256 ? 256
                                : available >= bytesPerLane * 128 ? 128
                                : available >= bytesPerLane * 64 ? 64 : 0;
    tiling->eps = eps ? *eps : 1e-5f;
    tiling->countIsInt64 = countType == ge::DT_INT64;
    // Every pair of AIVs owns one aligned 64-channel tile. Use the
    // streaming schedule if the entire role grid will not fit on the device.
    const int64_t roleBlocks = 2 * CeilDivPositive(liveChannels, kChannelAlign);
    tiling->splitOutputs = tiling->totalNum > 0 && tiling->totalNum <= 256 &&
        tiling->rows == 1 && tiling->countLength == 1 && roleBlocks <= aiv;
    if (tiling->splitOutputs) {
        tiling->blockFactor = kChannelAlign;
        tiling->ubFactor = kChannelAlign;
    }

    context->GetRawTilingData()->SetDataSize(sizeof(*tiling));
    workspace[0] = 0;
    context->SetBlockDim(tiling->splitOutputs ? static_cast<uint32_t>(roleBlocks)
        : static_cast<uint32_t>(CeilDivPositive(liveChannels, tiling->blockFactor)));
    if (tiling->splitOutputs) {
        context->SetTilingKey(statsType == ge::DT_FLOAT16
            ? GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_SHORT_HALF)
            : GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_SHORT_FLOAT));
    } else {
        context->SetTilingKey(statsType == ge::DT_FLOAT16
            ? GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_STREAM_HALF)
            : GET_TPL_TILING_KEY(SYNCBATCHNORMGATHERSTATS_STREAM_FLOAT));
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingParseForSyncBatchNormGatherStats(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}

struct SyncBatchNormGatherStatsCompileInfo {};

} // namespace

IMPL_OP_OPTILING(SyncBatchNormGatherStats)
    .Tiling(SyncBatchNormGatherStatsTilingFunc)
    .TilingParse<SyncBatchNormGatherStatsCompileInfo>(TilingParseForSyncBatchNormGatherStats);

} // namespace optiling
