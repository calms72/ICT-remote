#ifndef SYNCBATCHNORMGATHERSTATS_H
#define SYNCBATCHNORMGATHERSTATS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sync_batch_norm_gather_stats_tiling_data.h"
#include "sync_batch_norm_gather_stats_tiling_key.h"

namespace NsSyncBatchNormGatherStats {
using namespace AscendC;

// Every core owns a disjoint interval of channels. One queue entry groups
// the four tensors, so each DMA stage only needs one queue event.
struct StreamBuffers {
    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> input_;
    TQue<QuePosition::VECOUT, 1> output_;
    TBuf<QuePosition::VECCALC> work_;
    TBuf<QuePosition::VECIN> countBuffer_;
};

template <typename T>
class SyncBatchNormGatherStats {
public:
    template<bool shortRow>
    __aicore__ inline void Run(GM_ADDR totalSum, GM_ADDR totalSquareSum, GM_ADDR sampleCount,
        GM_ADDR mean, GM_ADDR variance, GM_ADDR batchMean, GM_ADDR batchInvstd,
        GM_ADDR newMean, GM_ADDR newVariance, const SyncBatchNormGatherStatsTilingData* t)
    {
        if constexpr (shortRow) {
            const uint32_t block = GetBlockIdx();
            const uint32_t offset = (block >> 1U) * 64U;
            const int64_t remaining = t->totalNum - offset;
            if (remaining <= 0) return;
            length_ = remaining < 64 ? remaining : 64;
            rows_ = 1;
            InitSocState();
            sum_.SetGlobalBuffer((__gm__ T*)totalSum + offset, length_);
            square_.SetGlobalBuffer((__gm__ T*)totalSquareSum + offset, length_);
            if ((block & 1U) == 0) {
                batchMean_.SetGlobalBuffer((__gm__ T*)batchMean + offset, length_);
                invstd_.SetGlobalBuffer((__gm__ T*)batchInvstd + offset, length_);
                ProcessOneTile<true>(sampleCount, t);
            } else {
                mean_.SetGlobalBuffer((__gm__ T*)mean + offset, length_);
                variance_.SetGlobalBuffer((__gm__ T*)variance + offset, length_);
                newMean_.SetGlobalBuffer((__gm__ float*)newMean + offset, length_);
                newVariance_.SetGlobalBuffer((__gm__ float*)newVariance + offset, length_);
                ProcessOneTile<false>(sampleCount, t);
            }
            PipeBarrier<PIPE_ALL>();
        } else {
            RunStreaming(totalSum, totalSquareSum, sampleCount, mean, variance, batchMean,
                batchInvstd, newMean, newVariance, t);
        }
    }

private:
    __aicore__ inline void RunStreaming(GM_ADDR totalSum, GM_ADDR totalSquareSum, GM_ADDR sampleCount,
        GM_ADDR mean, GM_ADDR variance, GM_ADDR batchMean, GM_ADDR batchInvstd,
        GM_ADDR newMean, GM_ADDR newVariance, const SyncBatchNormGatherStatsTilingData* t)
    {
        channels_ = t->totalNum;
        rows_ = t->rows;
        const uint32_t block = GetBlockIdx();
        begin_ = static_cast<int64_t>(block) * t->blockFactor;
        const int64_t remaining = channels_ - begin_;
        length_ = remaining < t->blockFactor ? remaining : t->blockFactor;
        if (length_ <= 0) {
            return;
        }
        tile_ = static_cast<uint32_t>(t->ubFactor);
        momentum_ = t->momentum;
        oldWeight_ = t->oldWeight;
        eps_ = t->eps;
        sum_.SetGlobalBuffer((__gm__ T*)totalSum, rows_ * channels_);
        square_.SetGlobalBuffer((__gm__ T*)totalSquareSum, rows_ * channels_);
        mean_.SetGlobalBuffer((__gm__ T*)mean, channels_);
        variance_.SetGlobalBuffer((__gm__ T*)variance, channels_);
        batchMean_.SetGlobalBuffer((__gm__ T*)batchMean, channels_);
        invstd_.SetGlobalBuffer((__gm__ T*)batchInvstd, channels_);
        newMean_.SetGlobalBuffer((__gm__ float*)newMean, channels_);
        newVariance_.SetGlobalBuffer((__gm__ float*)newVariance, channels_);
        momentumLow_ = t->momentumLow;
        if (channels_ > 256 && rows_ == 1 && t->countLength == 1 &&
            length_ <= t->singleTileCapacity) {
            const bool wide = t->countIsInt64 != 0;
            if (length_ <= 64) {
                ProcessMediumTile<64>(sampleCount, wide);
            } else if (length_ <= 128) {
                ProcessMediumTile<128>(sampleCount, wide);
            } else {
                ProcessMediumTile<256>(sampleCount, wide);
            }
            return;
        }
        StreamBuffers streaming;
        stream_ = &streaming;
        if (rows_ >= 2 && rows_ <= 8 && length_ <= t->singleTileCapacity &&
            static_cast<uint64_t>(channels_ - length_) <= 0xffffffffULL / sizeof(T)) {
            if (t->countIsInt64) ProcessRows<int64_t>(sampleCount, t->countLength);
            else ProcessRows<int32_t>(sampleCount, t->countLength);
            return;
        }
        stream_->pipe_.InitBuffer(stream_->input_, 1, 4 * tile_ * sizeof(T));
        stream_->pipe_.InitBuffer(stream_->output_, 1, 4 * tile_ * sizeof(float));
        stream_->pipe_.InitBuffer(stream_->work_, 10 * tile_ * sizeof(float));
        singleCount_ = t->countLength == 1;
        wideCount_ = t->countIsInt64 != 0;
        if (singleCount_) {
            // Schedule the small count read before the four statistics streams.
            // Its value is first needed in Compute, after the first Gather.
            stream_->pipe_.InitBuffer(stream_->countBuffer_, 32);
            if (wideCount_) {
                StartSingleCount<int64_t>(sampleCount);
            } else {
                StartSingleCount<int32_t>(sampleCount);
            }
        } else {
            count_ = wideCount_ ? ReadCount<int64_t>(sampleCount, t->countLength)
                                : ReadCount<int32_t>(sampleCount, t->countLength);
            PrepareCount();
        }
        Process();
    }

    template<typename Count>
    __aicore__ inline void ProcessRows(GM_ADDR sampleCount, uint32_t countLength)
    {
        const uint32_t n = static_cast<uint32_t>(length_);
        const uint32_t pitch = (n + 63U) & ~63U;
        const uint32_t rows = static_cast<uint32_t>(rows_);
        const uint32_t statsPlanes = 2 * rows;
        const uint32_t workPlanes = statsPlanes > 10 ? statsPlanes : 10;
        const uint32_t inputElements = (statsPlanes + 2) * pitch;
        const uint32_t halfBytes = sizeof(T) == sizeof(float) ? inputElements * sizeof(half) : 0;
        stream_->pipe_.InitBuffer(stream_->input_, 1, inputElements * sizeof(T));
        stream_->pipe_.InitBuffer(stream_->work_, workPlanes * pitch * sizeof(float) + halfBytes);
        stream_->pipe_.InitBuffer(stream_->output_, 1, 4 * pitch * sizeof(float));
        stream_->pipe_.InitBuffer(stream_->countBuffer_, 64);

        GlobalTensor<Count> counts;
        counts.SetGlobalBuffer((__gm__ Count*)sampleCount, countLength);
        auto localCounts = stream_->countBuffer_.Get<Count>();
        Read(localCounts, counts, 0, countLength);
        const auto countReady = static_cast<int32_t>(stream_->pipe_.FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(countReady);

        auto raw = stream_->input_.AllocTensor<T>();
        // GM rows are C elements apart. In UB the sums and squares are
        // interleaved with a 64-lane-aligned pitch. Local stride excludes
        // the implicitly 32-byte-rounded transfer length of each row.
        const uint32_t rowBytes = n * sizeof(T);
        const uint32_t localStride = 2 * pitch * sizeof(T) / 32 - (rowBytes + 31U) / 32;
        const uint32_t globalStride = static_cast<uint32_t>((channels_ - n) * sizeof(T));
        DataCopyExtParams copy{static_cast<uint16_t>(rows), rowBytes, globalStride, localStride, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(raw, sum_[begin_], copy, pad);
        DataCopyPad(raw[pitch], square_[begin_], copy, pad);
        Read(raw[statsPlanes * pitch], mean_, begin_, n);
        Read(raw[(statsPlanes + 1) * pitch], variance_, begin_, n);
        stream_->input_.EnQue(raw);
        auto ready = stream_->input_.DeQue<T>();

        auto work = stream_->work_.Get<float>();
        auto halves = ready.template ReinterpretCast<half>();
        if constexpr (sizeof(T) == sizeof(float)) {
            halves = work[workPlanes * pitch].template ReinterpretCast<half>();
            Cast(halves, ready, RoundMode::CAST_RINT, inputElements);
            PipeBarrier<PIPE_V>();
        }
        Cast(work, halves, RoundMode::CAST_NONE, statsPlanes * pitch);
        PipeBarrier<PIPE_V>();
        for (uint32_t row = 1; row < rows; ++row) {
            Add(work, work, work[2 * row * pitch], n);
            Add(work[pitch], work[pitch], work[(2 * row + 1) * pitch], n);
            PipeBarrier<PIPE_V>();
        }
        Cast(work[2 * pitch], halves[statsPlanes * pitch], RoundMode::CAST_NONE, 2 * pitch);
        PipeBarrier<PIPE_V>();
        stream_->input_.FreeTensor(ready);

        WaitFlag<HardEvent::MTE2_S>(countReady);
        if (countLength == 1 && sizeof(Count) == sizeof(int32_t)) {
            count_ = static_cast<float>(static_cast<int32_t>(localCounts.GetValue(0)));
        } else {
            uint64_t total = 0;
            float carry = 0.0f;
            for (uint32_t i = 0; i < countLength; ++i) {
                const uint64_t next = static_cast<uint64_t>(localCounts.GetValue(i));
                if (next > ~uint64_t{0} - total) {
                    carry += CountToFloat(total);
                    total = 0;
                }
                total += next;
            }
            count_ = carry + CountToFloat(total);
        }
        PrepareCount();
        auto out = stream_->output_.AllocTensor<float>();
        Compute(work, out, n, pitch);
        auto temp = work[6 * pitch].template ReinterpretCast<half>();
        Store(begin_, n, pitch, work, temp, out);
    }

    __aicore__ inline void Process()
    {
        for (int64_t i = 0; i < length_; i += tile_) {
            const int64_t left = length_ - i;
            const uint32_t n = left < tile_ ? static_cast<uint32_t>(left) : tile_;
            // The FP32 comparison mask requires a whole 256-byte repeat.
            const uint32_t pitch = (n + 63U) & ~63U;
            auto work = stream_->work_.Get<float>();
            auto halfTmp = work[6 * pitch].template ReinterpretCast<half>();
            Gather(0, begin_ + i, n, pitch, work, halfTmp);
            if (singleCount_ && i == 0) {
                WaitFlag<HardEvent::MTE2_S>(countEvent_);
                count_ = wideCount_ ? CountToFloat(static_cast<uint64_t>(stream_->countBuffer_.Get<int64_t>().GetValue(0)))
                                    : static_cast<float>(stream_->countBuffer_.Get<int32_t>().GetValue(0));
                PrepareCount();
            }
            for (int64_t row = 1; row < rows_; ++row) {
                Gather(row, begin_ + i, n, pitch, work[4 * pitch], halfTmp);
                Add(work, work, work[4 * pitch], n);
                Add(work[pitch], work[pitch], work[5 * pitch], n);
                PipeBarrier<PIPE_V>();
            }
            auto out = stream_->output_.AllocTensor<float>();
            Compute(work, out, n, pitch);
            Store(begin_ + i, n, pitch, work, halfTmp, out);
        }
    }

    // For a single 64-lane vector, four inputs, implicit scratch and four
    // outputs share one allocation. Numerical stages have disjoint writes,
    // so all independent instructions within each stage can be issued together.
    static constexpr uint32_t smallPlanes_ = 35;
    template<bool inverseOnly>
    __aicore__ inline void ProcessOneTile(GM_ADDR sampleCount, const SyncBatchNormGatherStatsTilingData* t)
    {
        constexpr uint32_t pitch = 64;
        constexpr uint32_t n = pitch;
        const uint32_t active = static_cast<uint32_t>(length_);
        // All arithmetic is lane-wise in private UB. Only active lanes are
        // transferred between GM and UB on the final tile.
        // Fixed, per-core UB addresses. The streaming path owns its own TPipe.
        LocalTensor<float> scratch(TPosition::VECCALC, 0, smallPlanes_ * pitch);
        auto io = scratch[10 * pitch];
        auto raw = io.template ReinterpretCast<T>();
        auto halves = scratch[6 * pitch].template ReinterpretCast<half>();
        Read(raw, sum_, 0, active);
        Read(raw[pitch], square_, 0, active);
        if constexpr (!inverseOnly) {
            Read(raw[2 * pitch], mean_, 0, active);
            Read(raw[3 * pitch], variance_, 0, active);
        }
        constexpr int read = 0;
        SetFlag<HardEvent::MTE2_V>(read);
        // Arrange only this role's scalar coefficients while MTE2 reads input.
        if constexpr (inverseOnly) {
            eps_ = t->eps;
        } else {
            momentum_ = t->momentum;
            oldWeight_ = t->oldWeight;
            momentumLow_ = t->momentumLow;
        }
        if (t->countIsInt64) {
            GlobalTensor<int64_t> counts;
            counts.SetGlobalBuffer((__gm__ int64_t*)sampleCount, 1);
            count_ = CountToFloat(static_cast<uint64_t>(counts.GetValue(0)));
        } else {
            GlobalTensor<int32_t> counts;
            counts.SetGlobalBuffer((__gm__ int32_t*)sampleCount, 1);
            count_ = static_cast<float>(counts.GetValue(0));
        }
        PrepareCount<!inverseOnly>();
        Duplicate(scratch[14 * pitch].template ReinterpretCast<uint32_t>(), 0xfffff000U, pitch);
        if constexpr (inverseOnly) {
            Duplicate(scratch[15 * pitch], 1.0f, pitch);
        }
        WaitFlag<HardEvent::MTE2_V>(read);
        constexpr uint32_t inputLength = (inverseOnly ? 2 : 4) * pitch;
        if constexpr (sizeof(T) == sizeof(float)) {
            Cast(halves, raw, RoundMode::CAST_RINT, inputLength);
            PipeBarrier<PIPE_V>();
            Cast(scratch, halves, RoundMode::CAST_NONE, inputLength);
        } else {
            Cast(scratch, raw, RoundMode::CAST_NONE, inputLength);
        }
        PipeBarrier<PIPE_V>();
        DivideStatistics<true>(scratch, io, pitch);

        auto meanSquare = scratch[16 * pitch];
        auto var = scratch[20 * pitch];
        PipeBarrier<PIPE_V>();
        Mul(meanSquare, scratch, scratch, n);
        Sub(var, scratch[pitch], meanSquare, n);
        PipeBarrier<PIPE_V>();

        auto h = scratch[6 * pitch].template ReinterpretCast<half>();
        if constexpr (inverseOnly) {
            auto arg = scratch[21 * pitch];
            auto sqrt0 = scratch[26 * pitch];
            auto sqrtHi = scratch[29 * pitch];
            auto sqrtLo = scratch[32 * pitch];
            auto square = scratch[30 * pitch];
            auto sqHi = scratch[33 * pitch];
            auto sqMix = scratch[25 * pitch];
            auto sqLo = scratch[21 * pitch];
            auto squareError0 = scratch[19 * pitch];
            auto twiceMix = scratch[31 * pitch];
            auto squareError1 = scratch[27 * pitch];
            auto squareError = scratch[32 * pitch];
            auto resid0 = scratch[34 * pitch];
            auto resid = scratch[25 * pitch];
            auto dq = scratch[31 * pitch];
            auto dqHalf = scratch[25 * pitch];
            auto sqrtCorrect = scratch[31 * pitch];
            auto sqrt1 = scratch[32 * pitch];
            auto inverse = scratch[25 * pitch];
            auto sqrt1Hi = scratch[31 * pitch];
            auto sqrt1Lo = scratch[26 * pitch];
            auto inverseHi = scratch[27 * pitch];
            auto inverseLo = scratch[32 * pitch];
            auto ip = scratch[22 * pitch];
            auto ih = scratch[34 * pitch];
            auto im0 = scratch[33 * pitch];
            auto im1 = scratch[27 * pitch];
            auto il = scratch[19 * pitch];
            auto ie0 = scratch[16 * pitch];
            auto ir0 = scratch[21 * pitch];
            auto ie1 = scratch[34 * pitch];
            auto ie2 = scratch[16 * pitch];
            auto ie = scratch[34 * pitch];
            auto ir = scratch[16 * pitch];
            auto iy = scratch[34 * pitch];
            auto inverseCorrect = scratch[16 * pitch];
            auto newInv = scratch[1 * pitch];
            Adds(arg, var, eps_, n);
            PipeBarrier<PIPE_V>();
            Sqrt(sqrt0, arg, n);
            PipeBarrier<PIPE_V>();
            And(sqrtHi.template ReinterpretCast<uint16_t>(), sqrt0.template ReinterpretCast<uint16_t>(), scratch[14 * pitch].template ReinterpretCast<uint16_t>(), 2 * n);
            Mul(square, sqrt0, sqrt0, n);
            PipeBarrier<PIPE_V>();
            Sub(sqrtLo, sqrt0, sqrtHi, n);
            Mul(sqHi, sqrtHi, sqrtHi, n);
            Sub(resid0, arg, square, n);
            Mul(sqMix, sqrtHi, sqrtLo, n);
            Mul(sqLo, sqrtLo, sqrtLo, n);
            Sub(squareError0, sqHi, square, n);
            Muls(twiceMix, sqMix, 2.0f, n);
            Add(squareError1, squareError0, twiceMix, n);
            Add(squareError, squareError1, sqLo, n);
            Sub(resid, resid0, squareError, n);
            PipeBarrier<PIPE_V>();
            Div(dq, resid, sqrt0, n);
            PipeBarrier<PIPE_V>();
            Muls(dqHalf, dq, 0.5f, n);
            PipeBarrier<PIPE_V>();
            Add(sqrtCorrect, sqrt0, dqHalf, n);
            PipeBarrier<PIPE_V>();
            SelectOneRepeat(sqrt1, sqrtCorrect, sqrt0);
            PipeBarrier<PIPE_V>();
            Div(inverse, scratch[15 * pitch], sqrt1, n);
            And(sqrt1Hi.template ReinterpretCast<uint16_t>(), sqrt1.template ReinterpretCast<uint16_t>(), scratch[14 * pitch].template ReinterpretCast<uint16_t>(), 2 * n);
            PipeBarrier<PIPE_V>();
            Sub(sqrt1Lo, sqrt1, sqrt1Hi, n);
            And(inverseHi.template ReinterpretCast<uint16_t>(), inverse.template ReinterpretCast<uint16_t>(), scratch[14 * pitch].template ReinterpretCast<uint16_t>(), 2 * n);
            Mul(ip, inverse, sqrt1, n);
            PipeBarrier<PIPE_V>();
            Sub(inverseLo, inverse, inverseHi, n);
            Mul(ih, inverseHi, sqrt1Hi, n);
            Mul(im0, inverseHi, sqrt1Lo, n);
            Sub(ir0, scratch[15 * pitch], ip, n);
            Mul(im1, inverseLo, sqrt1Hi, n);
            Mul(il, inverseLo, sqrt1Lo, n);
            Sub(ie0, ih, ip, n);
            Add(ie1, ie0, im0, n);
            Add(ie2, ie1, im1, n);
            Add(ie, ie2, il, n);
            Sub(ir, ir0, ie, n);
            Mul(iy, ir, inverse, n);
            Add(inverseCorrect, inverse, iy, n);
            PipeBarrier<PIPE_V>();
            SelectOneRepeat(newInv, inverseCorrect, inverse);
            PipeBarrier<PIPE_V>();
            Cast(h, scratch, RoundMode::CAST_RINT, 2 * pitch);
            if constexpr (sizeof(T) == sizeof(float)) {
                PipeBarrier<PIPE_V>();
                Cast(io, h, RoundMode::CAST_NONE, 2 * pitch);
            }
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            if constexpr (sizeof(T) == sizeof(float)) {
                Write(batchMean_, 0, io, active);
                Write(invstd_, 0, io[pitch], active);
            } else {
                Write(batchMean_, 0, h, active);
                Write(invstd_, 0, h[pitch], active);
            }
        } else {
            const float wh = HighPart(unbiasedWeight_), wl = unbiasedWeight_ - wh;
            auto meanOldTerm = scratch[17 * pitch];
            auto meanNowTerm = scratch[18 * pitch];
            auto newMean = scratch[2 * pitch];
            auto p = scratch[18 * pitch];
            auto q = scratch[19 * pitch];
            auto sum = scratch[22 * pitch];
            auto varHi = scratch[17 * pitch];
            auto varLo = scratch[23 * pitch];
            auto highProduct = scratch[24 * pitch];
            auto cross0 = scratch[25 * pitch];
            auto cross1 = scratch[17 * pitch];
            auto lowProduct = scratch[20 * pitch];
            auto addRight = scratch[27 * pitch];
            auto addLeft = scratch[24 * pitch];
            auto rightTail = scratch[23 * pitch];
            auto leftTail = scratch[28 * pitch];
            auto addTail = scratch[33 * pitch];
            auto productTail0 = scratch[28 * pitch];
            auto productTail1 = scratch[31 * pitch];
            auto productTail2 = scratch[27 * pitch];
            auto productTail3 = scratch[32 * pitch];
            auto weightTail = scratch[16 * pitch];
            auto tail0 = scratch[25 * pitch];
            auto tail1 = scratch[31 * pitch];
            auto sumCorrect = scratch[27 * pitch];
            auto newVar = scratch[3 * pitch];
            Muls(meanOldTerm, scratch[2 * pitch], oldWeight_, n);
            Muls(meanNowTerm, scratch, momentum_, n);
            Muls(q, scratch[3 * pitch], oldWeight_, n);
            Add(newMean, meanOldTerm, meanNowTerm, n);
            PipeBarrier<PIPE_V>();
            Muls(p, var, unbiasedWeight_, n);
            And(varHi.template ReinterpretCast<uint16_t>(), var.template ReinterpretCast<uint16_t>(), scratch[14 * pitch].template ReinterpretCast<uint16_t>(), 2 * n);
            Muls(weightTail, var, unbiasedWeightLow_, n);
            PipeBarrier<PIPE_V>();
            Add(sum, p, q, n);
            Sub(varLo, var, varHi, n);
            Muls(highProduct, varHi, wh, n);
            Muls(cross0, varHi, wl, n);
            PipeBarrier<PIPE_V>();
            Muls(cross1, varLo, wh, n);
            Muls(lowProduct, varLo, wl, n);
            Sub(addRight, sum, p, n);
            Sub(productTail0, highProduct, p, n);
            PipeBarrier<PIPE_V>();
            Sub(addLeft, sum, addRight, n);
            Sub(rightTail, q, addRight, n);
            Add(productTail1, productTail0, cross0, n);
            Sub(leftTail, p, addLeft, n);
            Add(productTail2, productTail1, cross1, n);
            Add(addTail, leftTail, rightTail, n);
            Add(productTail3, productTail2, lowProduct, n);
            Add(tail0, productTail3, weightTail, n);
            Add(tail1, tail0, addTail, n);
            // Subtract the negated correction. Both signs of zero residual
            // leave the original sum sign intact under round-to-nearest.
            Duplicate(sumCorrect, 0.0f, n);
            Sub(sumCorrect, sumCorrect, tail1, n);
            Sub(sumCorrect, sum, sumCorrect, n);
            PipeBarrier<PIPE_V>();
            SelectOneRepeat(newVar, sumCorrect, sum);
            PipeBarrier<PIPE_V>();
            Cast(h[2 * pitch], scratch[2 * pitch], RoundMode::CAST_RINT, 2 * pitch);
            PipeBarrier<PIPE_V>();
            Cast(io[2 * pitch], h[2 * pitch], RoundMode::CAST_NONE, 2 * pitch);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            Write(newMean_, 0, io[2 * pitch], active);
            Write(newVariance_, 0, io[3 * pitch], active);
        }
    }

    __aicore__ inline void ReadScalarCount(GM_ADDR sampleCount, bool wide)
    {
        if (wide) {
            GlobalTensor<int64_t> counts;
            counts.SetGlobalBuffer((__gm__ int64_t*)sampleCount, 1);
            count_ = CountToFloat(static_cast<uint64_t>(counts.GetValue(0)));
        } else {
            GlobalTensor<int32_t> counts;
            counts.SetGlobalBuffer((__gm__ int32_t*)sampleCount, 1);
            count_ = static_cast<float>(counts.GetValue(0));
        }
    }

    template <uint32_t pitch>
    __aicore__ inline void ProcessMediumTile(GM_ADDR sampleCount, bool wide)
    {
        static_assert(pitch == 64 || pitch == 128 || pitch == 256, "whole vector repeats required");
        TPipe tilePipe;
        TBuf<QuePosition::VECCALC> tileBuffer;
        tilePipe.InitBuffer(tileBuffer, SyncBatchNormGatherStatsTilingData::localPlaneCount * pitch * sizeof(float));
        const uint32_t n = static_cast<uint32_t>(length_);
        auto scratch = tileBuffer.Get<float>();
        auto io = scratch[10 * pitch];
        auto raw = io.template ReinterpretCast<T>();
        auto halves = scratch[6 * pitch].template ReinterpretCast<half>();
        Read(raw, sum_, begin_, n);
        Read(raw[pitch], square_, begin_, n);
        Read(raw[2 * pitch], mean_, begin_, n);
        Read(raw[3 * pitch], variance_, begin_, n);
        const int read = static_cast<int>(tilePipe.FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(read);
        ReadScalarCount(sampleCount, wide);
        PrepareCount();
        Duplicate(scratch[14 * pitch].template ReinterpretCast<uint32_t>(), 0xfffff000U, pitch);
        Duplicate(scratch[15 * pitch], 1.0f, pitch);
        WaitFlag<HardEvent::MTE2_V>(read);
        if constexpr (sizeof(T) == sizeof(float)) {
            Cast(halves, raw, RoundMode::CAST_RINT, 4 * pitch);
            PipeBarrier<PIPE_V>();
            Cast(scratch, halves, RoundMode::CAST_NONE, 4 * pitch);
        } else {
            Cast(scratch, raw, RoundMode::CAST_NONE, 4 * pitch);
        }
        PipeBarrier<PIPE_V>();
        DivideStatistics<false>(scratch, io, pitch);

        auto meanSquare = scratch[16 * pitch];
        auto meanOldTerm = scratch[17 * pitch];
        auto meanNowTerm = scratch[18 * pitch];
        auto newMean = scratch[2 * pitch];
        auto var = scratch[20 * pitch];
        auto p = scratch[18 * pitch];
        auto q = scratch[19 * pitch];
        auto sum = scratch[22 * pitch];
        auto varHi = scratch[17 * pitch];
        auto varLo = scratch[23 * pitch];
        auto highProduct = scratch[24 * pitch];
        auto cross0 = scratch[25 * pitch];
        auto cross1 = scratch[17 * pitch];
        auto lowProduct = scratch[20 * pitch];
        auto addRight = scratch[27 * pitch];
        auto addLeft = scratch[24 * pitch];
        auto rightTail = scratch[23 * pitch];
        auto leftTail = scratch[28 * pitch];
        auto addTail = scratch[33 * pitch];
        auto productTail0 = scratch[28 * pitch];
        auto productTail1 = scratch[31 * pitch];
        auto productTail2 = scratch[27 * pitch];
        auto productTail3 = scratch[32 * pitch];
        auto weightTail = scratch[16 * pitch];
        auto tail0 = scratch[25 * pitch];
        auto tail1 = scratch[31 * pitch];
        auto sumCorrect = scratch[27 * pitch];
        auto sumMask = scratch[32 * pitch];
        auto newVar = scratch[3 * pitch];
        auto arg = scratch[21 * pitch];
        auto sqrt0 = scratch[26 * pitch];
        auto sqrtHi = scratch[29 * pitch];
        auto sqrtLo = scratch[32 * pitch];
        auto square = scratch[30 * pitch];
        auto sqHi = scratch[33 * pitch];
        auto sqMix = scratch[25 * pitch];
        auto sqLo = scratch[21 * pitch];
        auto squareError0 = scratch[19 * pitch];
        auto twiceMix = scratch[31 * pitch];
        auto squareError1 = scratch[27 * pitch];
        auto squareError = scratch[32 * pitch];
        auto resid0 = scratch[34 * pitch];
        auto resid = scratch[25 * pitch];
        auto dq = scratch[31 * pitch];
        auto dqHalf = scratch[25 * pitch];
        auto sqrtCorrect = scratch[31 * pitch];
        auto sqrtMask = scratch[25 * pitch];
        auto sqrt1 = scratch[32 * pitch];
        auto inverse = scratch[25 * pitch];
        auto sqrt1Hi = scratch[31 * pitch];
        auto sqrt1Lo = scratch[26 * pitch];
        auto inverseHi = scratch[27 * pitch];
        auto inverseLo = scratch[32 * pitch];
        auto ip = scratch[22 * pitch];
        auto ih = scratch[34 * pitch];
        auto im0 = scratch[33 * pitch];
        auto im1 = scratch[27 * pitch];
        auto il = scratch[19 * pitch];
        auto ie0 = scratch[16 * pitch];
        auto ir0 = scratch[21 * pitch];
        auto ie1 = scratch[34 * pitch];
        auto ie2 = scratch[16 * pitch];
        auto ie = scratch[34 * pitch];
        auto ir = scratch[16 * pitch];
        auto iy = scratch[34 * pitch];
        auto inverseCorrect = scratch[16 * pitch];
        auto inverseMask = scratch[34 * pitch];
        auto newInv = scratch[1 * pitch];
        const float wh = HighPart(unbiasedWeight_), wl = unbiasedWeight_ - wh;
        PipeBarrier<PIPE_V>();
        Mul(meanSquare, scratch, scratch, n);
        Muls(meanOldTerm, scratch[2 * pitch], oldWeight_, n);
        Muls(meanNowTerm, scratch, momentum_, n);
        Muls(q, scratch[3 * pitch], oldWeight_, n);
        Add(newMean, meanOldTerm, meanNowTerm, n);
        Sub(var, scratch[1 * pitch], meanSquare, n);
        PipeBarrier<PIPE_V>();
        Muls(p, var, unbiasedWeight_, n);
        And(varHi.template ReinterpretCast<uint16_t>(), var.template ReinterpretCast<uint16_t>(), scratch[14 * pitch].template ReinterpretCast<uint16_t>(), 2 * n);
        Muls(weightTail, var, unbiasedWeightLow_, n);
        Adds(arg, var, eps_, n);
        PipeBarrier<PIPE_V>();
        Add(sum, p, q, n);
        Sub(varLo, var, varHi, n);
        Muls(highProduct, varHi, wh, n);
        Muls(cross0, varHi, wl, n);
        Sqrt(sqrt0, arg, n);
        PipeBarrier<PIPE_V>();
        Muls(cross1, varLo, wh, n);
        Muls(lowProduct, varLo, wl, n);
        Sub(addRight, sum, p, n);
        Sub(productTail0, highProduct, p, n);
        And(sqrtHi.template ReinterpretCast<uint16_t>(), sqrt0.template ReinterpretCast<uint16_t>(), scratch[14 * pitch].template ReinterpretCast<uint16_t>(), 2 * n);
        Mul(square, sqrt0, sqrt0, n);
        PipeBarrier<PIPE_V>();
        Sub(addLeft, sum, addRight, n);
        Sub(rightTail, q, addRight, n);
        Add(productTail1, productTail0, cross0, n);
        Sub(sqrtLo, sqrt0, sqrtHi, n);
        Mul(sqHi, sqrtHi, sqrtHi, n);
        Sub(resid0, arg, square, n);
        Sub(leftTail, p, addLeft, n);
        Add(productTail2, productTail1, cross1, n);
        Mul(sqMix, sqrtHi, sqrtLo, n);
        Mul(sqLo, sqrtLo, sqrtLo, n);
        Sub(squareError0, sqHi, square, n);
        Add(addTail, leftTail, rightTail, n);
        Add(productTail3, productTail2, lowProduct, n);
        Muls(twiceMix, sqMix, 2.0f, n);
        Add(tail0, productTail3, weightTail, n);
        Add(squareError1, squareError0, twiceMix, n);
        Add(tail1, tail0, addTail, n);
        Add(squareError, squareError1, sqLo, n);
        // Subtract the negated correction. Both signs of zero residual
        // leave the original sum sign intact under round-to-nearest.
        Duplicate(sumCorrect, 0.0f, n);
        Sub(sumCorrect, sumCorrect, tail1, n);
        Sub(sumCorrect, sum, sumCorrect, n);
        Sub(resid, resid0, squareError, n);
        PipeBarrier<PIPE_V>();
        Compare(sumMask.template ReinterpretCast<uint8_t>(), sumCorrect, sumCorrect, CMPMODE::EQ, pitch);
        Div(dq, resid, sqrt0, n);
        PipeBarrier<PIPE_V>();
        Select(newVar, sumMask.template ReinterpretCast<uint8_t>(), sumCorrect, sum, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        Muls(dqHalf, dq, 0.5f, n);
        PipeBarrier<PIPE_V>();
        Add(sqrtCorrect, sqrt0, dqHalf, n);
        PipeBarrier<PIPE_V>();
        Compare(sqrtMask.template ReinterpretCast<uint8_t>(), sqrtCorrect, sqrtCorrect, CMPMODE::EQ, pitch);
        PipeBarrier<PIPE_V>();
        Select(sqrt1, sqrtMask.template ReinterpretCast<uint8_t>(), sqrtCorrect, sqrt0, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
        Div(inverse, scratch[15 * pitch], sqrt1, n);
        And(sqrt1Hi.template ReinterpretCast<uint16_t>(), sqrt1.template ReinterpretCast<uint16_t>(), scratch[14 * pitch].template ReinterpretCast<uint16_t>(), 2 * n);
        PipeBarrier<PIPE_V>();
        Sub(sqrt1Lo, sqrt1, sqrt1Hi, n);
        And(inverseHi.template ReinterpretCast<uint16_t>(), inverse.template ReinterpretCast<uint16_t>(), scratch[14 * pitch].template ReinterpretCast<uint16_t>(), 2 * n);
        Mul(ip, inverse, sqrt1, n);
        PipeBarrier<PIPE_V>();
        Sub(inverseLo, inverse, inverseHi, n);
        Mul(ih, inverseHi, sqrt1Hi, n);
        Mul(im0, inverseHi, sqrt1Lo, n);
        Sub(ir0, scratch[15 * pitch], ip, n);
        Mul(im1, inverseLo, sqrt1Hi, n);
        Mul(il, inverseLo, sqrt1Lo, n);
        Sub(ie0, ih, ip, n);
        Add(ie1, ie0, im0, n);
        Add(ie2, ie1, im1, n);
        Add(ie, ie2, il, n);
        Sub(ir, ir0, ie, n);
        Mul(iy, ir, inverse, n);
        Add(inverseCorrect, inverse, iy, n);
        PipeBarrier<PIPE_V>();
        Compare(inverseMask.template ReinterpretCast<uint8_t>(), inverseCorrect, inverseCorrect, CMPMODE::EQ, pitch);
        PipeBarrier<PIPE_V>();
        Select(newInv, inverseMask.template ReinterpretCast<uint8_t>(), inverseCorrect, inverse, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
        // Gather the four results in their declared output types. Cast only
        // the active channels and schedule independent casts together.
        auto h = scratch[6 * pitch].template ReinterpretCast<half>();
        Cast(h, scratch, RoundMode::CAST_RINT, 4 * pitch);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == sizeof(float)) {
            Cast(io, h, RoundMode::CAST_NONE, 4 * pitch);
        } else {
            Cast(io[2 * pitch], h[2 * pitch], RoundMode::CAST_NONE, 2 * pitch);
        }
        const int write = static_cast<int>(tilePipe.FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(write);
        WaitFlag<HardEvent::V_MTE3>(write);
        if constexpr (sizeof(T) == sizeof(float)) {
            Write(batchMean_, begin_, raw, n);
            Write(invstd_, begin_, raw[pitch], n);
        } else {
            Write(batchMean_, begin_, h, n);
            Write(invstd_, begin_, h[pitch], n);
        }
        Write(newMean_, begin_, io[2 * pitch], n);
        Write(newVariance_, begin_, io[3 * pitch], n);
    }

    template <typename Count>
    __aicore__ inline void StartSingleCount(GM_ADDR address)
    {
        GlobalTensor<Count> counts;
        counts.SetGlobalBuffer((__gm__ Count*)address, 1);
        auto local = stream_->countBuffer_.Get<Count>();
        Read(local, counts, 0, 1);
        countEvent_ = static_cast<int32_t>(stream_->pipe_.FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(countEvent_);
    }

    __aicore__ inline float CountToFloat(uint64_t value)
    {
        if (value <= 0x7fffffffU) {
            return static_cast<float>(static_cast<int32_t>(value));
        }
        // Round to the FP32 significand width before casting a signed scalar.
        uint64_t significand = value;
        uint32_t shift = 0;
        float scale = 1.0f;
        while (significand > 0xFFFFFFU) {
            significand >>= 1U;
            ++shift;
            scale *= 2.0f;
        }
        if (shift != 0) {
            const uint64_t halfway = uint64_t{1} << (shift - 1);
            const uint64_t remainder = value - (significand << shift);
            if (remainder > halfway || (remainder == halfway && (significand & 1U) != 0)) {
                ++significand;
            }
        }
        const int32_t rounded = static_cast<int32_t>(significand);
        return static_cast<float>(rounded) * scale;
    }

    template <typename Count>
    __aicore__ inline float ReadCount(GM_ADDR address, int64_t length)
    {
        GlobalTensor<Count> counts;
        counts.SetGlobalBuffer((__gm__ Count*)address, length);
        // Reuse the channel input queue before it starts streaming statistics.
        // Only copy the bytes belonging to the count tensor, including when
        // it consists of a single int32 or int64.
        const uint32_t capacity = 4 * tile_ * sizeof(T) / sizeof(Count);
        const auto copyDone = static_cast<int32_t>(stream_->pipe_.FetchEventID(HardEvent::MTE2_S));
        const auto readDone = static_cast<int32_t>(stream_->pipe_.FetchEventID(HardEvent::S_MTE2));
        uint64_t total = 0;
        float carry = 0.0f;
        for (int64_t offset = 0; offset < length; offset += capacity) {
            const int64_t remaining = length - offset;
            const uint32_t n = remaining < capacity ? static_cast<uint32_t>(remaining) : capacity;
            auto local = stream_->input_.template AllocTensor<Count>();
            Read(local, counts, offset, n);
            stream_->input_.EnQue(local);
            auto ready = stream_->input_.template DeQue<Count>();
            SetFlag<HardEvent::MTE2_S>(copyDone);
            WaitFlag<HardEvent::MTE2_S>(copyDone);
            for (uint32_t i = 0; i < n; ++i) {
                const uint64_t next = static_cast<uint64_t>(ready.GetValue(i));
                // Valid sample counts are nonnegative. Carry before an
                // unsigned wrap if several large int64 counts are combined.
                if (next > ~uint64_t(0) - total) {
                    carry += CountToFloat(total);
                    total = 0;
                }
                total += next;
            }
            SetFlag<HardEvent::S_MTE2>(readDone);
            WaitFlag<HardEvent::S_MTE2>(readDone);
            stream_->input_.FreeTensor(ready);
        }
        return carry + CountToFloat(total);
    }

    template <typename U>
    __aicore__ inline void Read(LocalTensor<U> dst, GlobalTensor<U>& src, int64_t offset, uint32_t n)
    {
        const uint32_t bytes = n * sizeof(U);
        if (bytes % 32 == 0 && (offset * sizeof(U)) % 32 == 0) {
            DataCopy(dst, src[offset], n);
        } else {
            DataCopyExtParams copy{1, bytes, 0, 0, 0};
            DataCopyPadExtParams<U> pad{false, 0, 0, 0};
            DataCopyPad(dst, src[offset], copy, pad);
        }
    }

    template <typename U>
    __aicore__ inline void Write(GlobalTensor<U>& dst, int64_t offset, LocalTensor<U> src, uint32_t n)
    {
        const uint32_t bytes = n * sizeof(U);
        if (bytes % 32 == 0 && (offset * sizeof(U)) % 32 == 0) {
            DataCopy(dst[offset], src, n);
        } else {
            DataCopyExtParams copy{1, bytes, 0, 0, 0};
            DataCopyPad(dst[offset], src, copy);
        }
    }

    __aicore__ inline void Gather(int64_t row, int64_t channel, uint32_t n, uint32_t pitch,
        LocalTensor<float> dst, LocalTensor<half> halfTmp)
    {
        auto in = stream_->input_.AllocTensor<T>();
        const int64_t offset = row * channels_ + channel;
        Read(in, sum_, offset, n);
        Read(in[pitch], square_, offset, n);
        if (row == 0) {
            Read(in[2 * pitch], mean_, channel, n);
            Read(in[3 * pitch], variance_, channel, n);
        }
        stream_->input_.EnQue(in);
        auto ready = stream_->input_.DeQue<T>();
        // The padded lanes are private UB storage. Only the first n lanes
        // of each plane participate in the formulas and leave the core.
        const uint32_t values = (row == 0 ? 4U : 2U) * pitch;
        if constexpr (sizeof(T) == sizeof(float)) {
            Cast(halfTmp, ready, RoundMode::CAST_RINT, values);
            PipeBarrier<PIPE_V>();
            Cast(dst, halfTmp, RoundMode::CAST_NONE, values);
        } else {
            Cast(dst, ready, RoundMode::CAST_NONE, values);
        }
        PipeBarrier<PIPE_V>();
        stream_->input_.FreeTensor(ready);
    }

    __aicore__ inline float FromBits(uint32_t value)
    {
        union Bits { uint32_t u; float f; } bits{value};
        return bits.f;
    }

    template<bool updateRunningVariance = true>
    __aicore__ inline void PrepareCount()
    {
        if constexpr (updateRunningVariance) SetVarianceWeight(momentumLow_);
        fastDivide_ = false;
        binaryCount_ = false;
        if (count_ == 0.0f) {
            return;
        }
        reciprocal_ = 1.0f / count_;
        if (count_ < 0.0f) {
            return;
        }
        union Bits { float f; uint32_t u; } countBits{count_};
        const uint32_t mantissa = countBits.u & 0x7fffffU;
        binaryCount_ = mantissa == 0;
        if (binaryCount_ || rows_ != 1 || (mantissa & 0x7fffU) != 0) {
            return;
        }
        // Write count as d * 2^(e-8), where 256 < d <= 511. Truncating
        // the reciprocal to 13 significant bits makes the high product exact
        // for every binary16 input and leaves a strictly positive low part.
        const uint32_t d = 256U + (mantissa >> 15);
        const int32_t e = static_cast<int32_t>(countBits.u >> 23) - 127;
        const uint32_t h = (1U << 21) / d;
        const uint32_t r = (1U << 21) - h * d;
        reciprocalHi_ = FromBits((static_cast<uint32_t>(126 - e) << 23)
                                | ((h - 4096U) << 11));

        // Compute RN32(r/d * 2^(-e-13)) once per core using integer
        // arithmetic. Normalize r/d before rounding its 24-bit significand.
        union Bits rBits{static_cast<float>(static_cast<int32_t>(r))};
        uint32_t shift = 8U - ((rBits.u >> 23) - 127U);
        if ((r << shift) < d) {
            ++shift;
        }
        const uint64_t scaled = static_cast<uint64_t>(r) << (23U + shift);
        uint32_t significand = static_cast<uint32_t>(scaled / d);
        const uint32_t remainder = static_cast<uint32_t>(scaled - static_cast<uint64_t>(significand) * d);
        if (2U * remainder > d || (2U * remainder == d && (significand & 1U) != 0)) {
            ++significand;
        }
        const uint32_t baseExponent = static_cast<uint32_t>(127 - e - 13 - static_cast<int32_t>(shift));
        // Addition also propagates a mantissa carry into the exponent.
        reciprocalLo_ = FromBits((baseExponent << 23) + (significand - (1U << 23)));
        fastDivide_ = true;
    }

    // Compute a high and a low part of m*n/(n-1) once per core. The
    // decomposition m + m/(n-1) also works when n-1 rounds to n in FP32.
    __aicore__ inline void SetVarianceWeight(float momentumLow)
    {
        if (count_ <= 1.0f) {
            // For one sample the unbiased correction is +inf under IEEE division.
            unbiasedWeight_ = (count_ / (count_ - 1.0f)) * momentum_;
            unbiasedWeightLow_ = 0.0f;
            return;
        }
        const float d = count_ - 1.0f;
        const float fraction = momentum_ / d;
        // Recover the division residual with Dekker's product split on the
        // scalar unit. Each split operand has at most 12 significant bits.
        const float qh = HighPart(fraction);
        const float ql = fraction - qh;
        const float dh = HighPart(d);
        const float dl = d - dh;
        const float prod = fraction * d;
        const float err = ((qh * dh - prod) + qh * dl + ql * dh) + ql * dl;
        const float rem = (momentum_ - prod) - err;
        unbiasedWeight_ = momentum_ + fraction;
        unbiasedWeightLow_ = ((momentum_ - unbiasedWeight_) + fraction)
                           + (momentumLow + (momentumLow + rem) / d);
    }

    __aicore__ inline float HighPart(float x)
    {
        union Bits { float f; uint32_t u; } bits{x};
        bits.u &= 0xfffff000U;
        return bits.f;
    }

    // BiSheng tracks same-width elementwise V-to-V dependencies inside these
    // inline routines. Packed masks and changes of tensor layout below have
    // explicit phase boundaries.
    __aicore__ inline void Split(LocalTensor<float> x, LocalTensor<float> hi,
        LocalTensor<float> lo, uint32_t n)
    {
        auto src = x.template ReinterpretCast<uint32_t>();
        auto dst = hi.template ReinterpretCast<uint32_t>();
        ShiftRight(dst, src, 12U, n);
        ShiftLeft(dst, dst, 12U, n);
        Sub(lo, x, hi, n);
    }

    // One complete FP32 repeat per plane. Mode 0 consumes the CMPMASK
    // register directly and needs no mode-2 intermediate storage.
    __aicore__ inline void SelectOneRepeat(LocalTensor<float> result, LocalTensor<float> corrected,
        LocalTensor<float> original)
    {
        constexpr uint64_t lanes = 64;
        BinaryRepeatParams repeat{1, 1, 1, 8, 8, 8};
        Compare(corrected, corrected, CMPMODE::EQ, lanes, repeat);
        PipeBarrier<PIPE_V>();
        SetVectorMask<float>(lanes);
        Select<float, SELMODE::VSEL_CMPMASK_SPR>(result, corrected, original, 1, repeat);
    }

    __aicore__ inline void SelectCorrection(LocalTensor<float> result, LocalTensor<float> corrected,
        LocalTensor<float> original, LocalTensor<float> maskStorage, uint32_t n, uint32_t padded)
    {
        auto mask = maskStorage.template ReinterpretCast<uint8_t>();
        PipeBarrier<PIPE_V>();
        Compare(mask, corrected, corrected, CMPMODE::EQ, padded);
        PipeBarrier<PIPE_V>();
        Select(result, mask, corrected, original, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
    }

    // Statistics occupy two contiguous pitch-sized planes. Restore the exact
    // product q*count as a high and low pair before correcting both quotients.
    template<bool smallTile = false>
    __aicore__ inline void DivideStatistics(LocalTensor<float> base, LocalTensor<float> out,
        uint32_t pitch)
    {
        const uint32_t n = 2 * pitch;
        auto q = base[4 * pitch];
        auto hi = base[6 * pitch];
        auto lo = base[8 * pitch];
        auto p = out;
        auto err = out[2 * pitch];
        if (count_ == 0.0f) {
            Duplicate(p, 0.0f, n);
            Div(base, base, p, n);
            return;
        }
        if (binaryCount_) {
            Muls(base, base, reciprocal_, n);
            return;
        }
        if (fastDivide_) {
            Muls(hi, base, reciprocalHi_, n);
            Muls(lo, base, reciprocalLo_, n);
            Add(base, hi, lo, n);
            return;
        }
        const float inv = reciprocal_;
        const float ch = HighPart(count_);
        const float cl = count_ - ch;
        Muls(q, base, inv, n);
        Muls(p, q, count_, n);
        Split(q, hi, lo, n);
        Muls(err, hi, ch, n);
        Sub(base, base, p, n);
        Sub(err, err, p, n);
        Muls(p, hi, cl, n);
        Add(err, err, p, n);
        Muls(hi, lo, ch, n);
        Muls(p, lo, cl, n);
        Add(err, err, hi, n);
        Add(err, err, p, n);
        Sub(base, base, err, n);
        Muls(base, base, inv, n);
        Add(base, q, base, n);
        if constexpr (smallTile) {
            PipeBarrier<PIPE_V>();
            SelectOneRepeat(base, base, q);
            PipeBarrier<PIPE_V>();
            SelectOneRepeat(base[pitch], base[pitch], q[pitch]);
            PipeBarrier<PIPE_V>();
        } else {
            SelectCorrection(base, base, q, hi, n, n);
        }
    }

    __aicore__ inline void UpdateVariance(LocalTensor<float> base, LocalTensor<float> out,
        uint32_t n, uint32_t pitch)
    {
        auto x = base[pitch];
        auto running = base[3 * pitch];
        auto p = base[4 * pitch];
        auto q = base[5 * pitch];
        auto s = base[6 * pitch];
        auto e = base[7 * pitch];
        auto hi = base[8 * pitch];
        auto lo = base[9 * pitch];
        auto cross = out;
        auto work = out[pitch];
        auto right = out[2 * pitch];
        auto sumError = out[3 * pitch];
        Muls(p, x, unbiasedWeight_, n);
        // NumPy 1.26 array/scalar promotion rounds the complete old term here.
        Muls(q, running, oldWeight_, n);
        if (count_ <= 1.0f || momentum_ == 0.0f) {
            Add(running, p, q, n);
            return;
        }
        const float wh = HighPart(unbiasedWeight_);
        const float wl = unbiasedWeight_ - wh;
        Add(s, p, q, n);
        Split(x, hi, lo, n);
        Muls(e, hi, wh, n);
        Muls(cross, hi, wl, n);
        Muls(work, lo, wh, n);
        Muls(hi, lo, wl, n);
        // Recover the rounding error of p + q independently.
        Sub(right, s, p, n);
        Sub(e, e, p, n);
        Sub(sumError, s, right, n);
        Sub(right, q, right, n);
        Add(e, e, cross, n);
        Sub(sumError, p, sumError, n);
        Muls(cross, x, unbiasedWeightLow_, n);
        Add(e, e, work, n);
        Add(sumError, sumError, right, n);
        Add(e, e, hi, n);
        Add(e, e, cross, n);
        Add(e, e, sumError, n);
        // Subtract the negated correction. Both signs of zero residual
        // leave the original sum sign intact under round-to-nearest.
        Duplicate(work, 0.0f, n);
        Sub(work, work, e, n);
        Sub(work, s, work, n);
        SelectCorrection(running, work, s, lo, n, pitch);
    }

    __aicore__ inline void InverseStd(LocalTensor<float> base, LocalTensor<float> out,
        uint32_t n, uint32_t pitch)
    {
        auto x = base[pitch];
        auto sh = base[4 * pitch];
        auto sl = base[5 * pitch];
        auto yh = base[6 * pitch];
        auto yl = base[7 * pitch];
        auto one = base[8 * pitch];
        auto y = base[9 * pitch];
        auto s = out;
        auto p = out[pitch];
        auto e = out[2 * pitch];
        auto u = out[3 * pitch];
        Adds(x, x, eps_, n);
        Duplicate(one, 1.0f, n);
        Sqrt(s, x, n);
        Mul(p, s, s, n);
        Split(s, sh, sl, n);
        Mul(e, sh, sh, n);
        Mul(u, sh, sl, n);
        Mul(yl, sl, sl, n);
        Sub(e, e, p, n);
        Sub(p, x, p, n);
        Muls(u, u, 2.0f, n);
        Add(e, e, u, n);
        Add(e, e, yl, n);
        Sub(p, p, e, n);
        Div(u, p, s, n);
        Muls(u, u, 0.5f, n);
        Add(u, s, u, n);
        SelectCorrection(s, u, s, sh, n, pitch);
        Div(y, one, s, n);
        Mul(p, y, s, n);
        Split(s, sh, sl, n);
        Split(y, yh, yl, n);
        Mul(e, yh, sh, n);
        Mul(u, yh, sl, n);
        Mul(x, yl, sh, n);
        Mul(yh, yl, sl, n);
        Sub(e, e, p, n);
        Sub(p, one, p, n);
        Add(e, e, u, n);
        Add(e, e, x, n);
        Add(e, e, yh, n);
        Sub(p, p, e, n);
        Mul(p, p, y, n);
        Add(p, p, y, n);
        SelectCorrection(x, p, y, yl, n, pitch);
    }

    __aicore__ inline void Compute(LocalTensor<float> base, LocalTensor<float> tmp, uint32_t n, uint32_t pitch)
    {
        auto batchMean = base;
        auto var = base[pitch];
        auto newMean = base[2 * pitch];
        auto term = base[4 * pitch];
        auto meanSquare = base[5 * pitch];
        DivideStatistics(base, tmp, pitch);
        PipeBarrier<PIPE_V>();
        Mul(meanSquare, batchMean, batchMean, n);
        Muls(newMean, newMean, oldWeight_, n);
        Muls(term, batchMean, momentum_, n);
        Sub(var, var, meanSquare, n);
        Add(newMean, newMean, term, n);
        UpdateVariance(base, tmp, n, pitch);
        InverseStd(base, tmp, n, pitch);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Store(int64_t channel, uint32_t n, uint32_t pitch,
        LocalTensor<float> values, LocalTensor<half> halfTmp, LocalTensor<float> out)
    {
        if constexpr (sizeof(T) == sizeof(float)) {
            Cast(halfTmp, values, RoundMode::CAST_RINT, 4 * pitch);
            PipeBarrier<PIPE_V>();
            Cast(out, halfTmp, RoundMode::CAST_NONE, 4 * pitch);
        } else {
            auto halfOut = out.template ReinterpretCast<half>();
            Cast(halfOut, values, RoundMode::CAST_RINT, 4 * pitch);
            PipeBarrier<PIPE_V>();
            Cast(out[2 * pitch], halfOut[2 * pitch], RoundMode::CAST_NONE, 2 * pitch);
        }
        PipeBarrier<PIPE_V>();
        stream_->output_.EnQue(out);
        auto ready = stream_->output_.DeQue<float>();
        auto typed = ready.template ReinterpretCast<T>();
        Write(batchMean_, channel, typed, n);
        Write(invstd_, channel, typed[pitch], n);
        Write(newMean_, channel, ready[2 * pitch], n);
        Write(newVariance_, channel, ready[3 * pitch], n);
        stream_->output_.FreeTensor(ready);
    }

    StreamBuffers* stream_;
    GlobalTensor<T> sum_, square_, mean_, variance_, batchMean_, invstd_;
    GlobalTensor<float> newMean_, newVariance_;
    int64_t channels_, rows_, begin_, length_;
    uint32_t tile_;
    float count_, momentum_, momentumLow_, eps_, oldWeight_, unbiasedWeight_, unbiasedWeightLow_;
    float reciprocal_, reciprocalHi_, reciprocalLo_;
    int32_t countEvent_;
    bool singleCount_, wideCount_, fastDivide_, binaryCount_;
};
} // namespace NsSyncBatchNormGatherStats
#endif
