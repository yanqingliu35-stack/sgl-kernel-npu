// Included inside CamMoeDispatchNormal, only in the opt-in EP8 single-round build.
// A source owns M payload rows followed by two M x 8 int32 tables (expert IDs,
// within-expert ordinals). M is common across the group, local batch sizes need
// not match. For h=4096, this uses M*(4608+64) bytes inside the previous
// M*8*4608-byte region; the epoch, status words and Combine window do not move.
static constexpr uint32_t RD_K = 8;
static constexpr uint32_t RD_TILE = 16;
TBuf<> rdIdsBuf, rdOrdBuf, rdTripleBuf;

__aicore__ inline void RankDedupTable(GlobalTensor<int32_t> &out, GM_ADDR base, bool ordinal)
{
    uint64_t off = static_cast<uint64_t>(realMaxBatchSize) * hOutGMAlignSize;
    if (ordinal) {
        off += realMaxBatchSize * RD_K * sizeof(int32_t);
    }
    out.SetGlobalBuffer((__gm__ int32_t *)(base + off));
}

__aicore__ inline void RankDedupPublish()
{
    tpipe_->Reset();
    QuantInit();
    tpipe_->InitBuffer(rdIdsBuf, RD_TILE * RD_K * sizeof(int32_t));
    tpipe_->InitBuffer(rdOrdBuf, RD_TILE * RD_K * sizeof(int32_t));
    LocalTensor<int32_t> ids = rdIdsBuf.Get<int32_t>();
    LocalTensor<int32_t> ord = rdOrdBuf.Get<int32_t>();
    GlobalTensor<int32_t> outIds, outOrd;
    RankDedupTable(outIds, shareGM, false);
    RankDedupTable(outOrd, shareGM, true);
    const uint32_t first = realMaxBatchSize * blockIdx / blockNum;
    const uint32_t limit = realMaxBatchSize * (blockIdx + 1) / blockNum;
    DataCopyExtParams copyIn{1U, static_cast<uint32_t>(h * sizeof(XType)), 0U, 0U, 0U};
    DataCopyExtParams copyPayload{1U, static_cast<uint32_t>(hUBAlignSize + sizeof(float)), 0U, 0U, 0U};
    DataCopyPadExtParams<XType> pad{false, 0U, 0U, 0U};
    for (uint32_t t = first; t < limit; t += RD_TILE) {
        const uint32_t rows = min(RD_TILE, limit - t);
        const uint32_t live = t < batchSize ? min(rows, batchSize - t) : 0;
        if (live) {
            DataCopy(ids, expertIdsGT[t * RD_K], live * RD_K);
            DataCopy(ord, sendTokenIdxGT[t * RD_K], live * RD_K);
        }
        SyncFunc<HardEvent::MTE2_S>();
        for (uint32_t i = live * RD_K; i < rows * RD_K; ++i) {
            ids.SetValue(i, -1);
            ord.SetValue(i, 0);
        }
        SyncFunc<HardEvent::S_MTE3>();
        SyncFunc<HardEvent::MTE2_MTE3>();
        DataCopy(outIds[t * RD_K], ids, rows * RD_K);
        DataCopy(outOrd[t * RD_K], ord, rows * RD_K);
        for (uint32_t i = 0; i < live; ++i) {
            // Quantization is per source activation (not per expert/scale).
            xInTensor = xInQueue.template AllocTensor<XType>();
            DataCopyPad(xInTensor, xGT[(t+i)*h], copyIn, pad);
            xInQueue.EnQue(xInTensor);
            xInTensor = xInQueue.template DeQue<XType>();
            xOutTensor = xOutQueue.template AllocTensor<ExpandXOutType>();
            QuantProcess();
            xOutQueue.EnQue(xOutTensor);
            xOutTensor = xOutQueue.template DeQue<ExpandXOutType>();
            // QuantProcess stores the last scale by scalar SetValue. The
            // original FillTriple flushed scalar writes before the MTE3 copy.
            SyncFunc<HardEvent::S_MTE3>();
            dstGT.SetGlobalBuffer((__gm__ ExpandXOutType *)(shareGM + (t+i)*hOutGMAlignSize));
            DataCopyPad(dstGT, xOutTensor, copyPayload);
            xOutQueue.FreeTensor(xOutTensor);
        }
        SyncFunc<HardEvent::MTE3_MTE2>();
        SyncFunc<HardEvent::MTE3_S>();
    }
    // Flush locally produced rows and metadata before SetStatus publishes peer-ready.
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void RankDedupExpand()
{
    // WaitStatus finishes with a device-wide AIV SyncAll: any AIV can now
    // process any source/token, even when another AIV waited on that sender.
    tpipe_->Reset();
    tpipe_->InitBuffer(xQueue, BUFFER_NUM, hOutUBAlignSize);
    tpipe_->InitBuffer(rdIdsBuf, RD_TILE * RD_K * sizeof(int32_t));
    tpipe_->InitBuffer(rdOrdBuf, RD_TILE * RD_K * sizeof(int32_t));
    tpipe_->InitBuffer(rdTripleBuf, RD_K * UB_ALIGN);
    tpipe_->InitBuffer(expertGlobalOffsetBuf, Ceil(moeExpertNumPerRank * sizeof(int32_t), UB_ALIGN) * UB_ALIGN);
    tpipe_->InitBuffer(srcrankInExpertOffsetBuf, moeExpertNum * sizeof(int32_t));
    LocalTensor<int32_t> ids = rdIdsBuf.Get<int32_t>(), ord = rdOrdBuf.Get<int32_t>();
    LocalTensor<int32_t> triples = rdTripleBuf.Get<int32_t>();
    LocalTensor<int32_t> eo = expertGlobalOffsetBuf.Get<int32_t>();
    LocalTensor<int32_t> so = srcrankInExpertOffsetBuf.Get<int32_t>();
    DataCopyExtParams ecopy{1U, static_cast<uint32_t>(moeExpertNumPerRank*sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> ipad{false, 0U, 0U, 0U};
    DataCopyPad(eo, expertGlobalOffsetGT, ecopy, ipad);
    DataCopy(so, srcrankInExpertOffsetGT, moeExpertNum);
    const uint32_t total = realMaxBatchSize * epRankSize;
    uint32_t pos = total * blockIdx / blockNum;
    const uint32_t limit = total * (blockIdx + 1) / blockNum;
    const uint32_t low = epRankId * moeExpertNumPerRank;
    const uint32_t high = low + moeExpertNumPerRank;
    DataCopyExtParams xcopy{1U, static_cast<uint32_t>(h*sizeof(ExpandXOutType)), 0U, 0U, 0U};
    DataCopyExtParams scopy{1U, sizeof(float), 0U, 0U, 0U};
    DataCopyExtParams tcopy{1U, EXPAND_IDX_INFO*sizeof(int32_t), 0U, 0U, 0U};
    DataCopyExtParams pcopy{1U, static_cast<uint32_t>(hUBAlignSize + sizeof(float)), 0U, 0U, 0U};
    DataCopyPadExtParams<ExpandXOutType> xpad{false, 0U, 0U, 0U};
    while (pos < limit) {
        const uint32_t src = pos / realMaxBatchSize;
        const uint32_t t = pos % realMaxBatchSize;
        const uint32_t rows = min(RD_TILE, min(limit-pos, realMaxBatchSize-t));
        GM_ADDR base = GetWindAddrByRankId(COMM_EP_IDX, src);
        GlobalTensor<int32_t> srcIds, srcOrd;
        RankDedupTable(srcIds, base, false);
        RankDedupTable(srcOrd, base, true);
        DataCopy(ids, srcIds[t*RD_K], rows*RD_K);
        DataCopy(ord, srcOrd[t*RD_K], rows*RD_K);
        SyncFunc<HardEvent::MTE2_S>();
        for (uint32_t i = 0; i < rows; ++i) {
            uint32_t mask = 0, out[RD_K];
            for (uint32_t k = 0; k < RD_K; ++k) {
                uint32_t e = static_cast<uint32_t>(ids.GetValue(i*RD_K+k));
                if (e >= low && e < high) {
                    uint32_t local = e-low;
                    // Single round: the round-within-source offset is zero.
                    out[k] = eo.GetValue(local) + so.GetValue(local*epRankSize+src) + ord.GetValue(i*RD_K+k);
                    mask |= 1U << k;
                }
            }
            if (!mask) continue;
            GlobalTensor<ExpandXOutType> from;
            from.SetGlobalBuffer((__gm__ ExpandXOutType *)(base + (t+i)*hOutGMAlignSize));
            xTmpTensor = xQueue.template AllocTensor<ExpandXOutType>();
            DataCopyPad(xTmpTensor, from, pcopy, xpad); // exactly once per (src,t,dst)
            xQueue.EnQue(xTmpTensor);
            xTmpTensor = xQueue.template DeQue<ExpandXOutType>();
            LocalTensor<float> scale = xTmpTensor.template ReinterpretCast<float>();
            SyncFunc<HardEvent::MTE3_S>();  // previous token's triples may still be in flight
            for (uint32_t k = 0; k < RD_K; ++k) if (mask & (1U << k)) {
                uint32_t j = k * (UB_ALIGN/sizeof(int32_t));
                triples.SetValue(j, src);
                triples.SetValue(j+1, t+i);
                triples.SetValue(j+2, k);
            }
            SyncFunc<HardEvent::S_MTE3>();
            for (uint32_t k = 0; k < RD_K; ++k) if (mask & (1U << k)) {
                const uint32_t row = out[k];
                GlobalTensor<ExpandXOutType> to;
                to.SetGlobalBuffer((__gm__ ExpandXOutType *)expandXOutGM + row*h);
                DataCopyPad(to, xTmpTensor, xcopy);
                DataCopyPad(dynamicScalesOutGT[row], scale[hUBAlignSize/sizeof(float)], scopy);
                DataCopyPad(expandIdxOutGT[row*EXPAND_IDX_INFO], triples[k*(UB_ALIGN/sizeof(int32_t))], tcopy);
            }
            xQueue.FreeTensor(xTmpTensor);
        }
        pos += rows;
    }
    PipeBarrier<PIPE_ALL>();
}

// FLR1 only: the private host binding guarantees exactly 1024 source tokens,
// 8 ranks, 8 slots, hidden 4096, and a single round. Input weights are the
// FP32 gate tensor reinterpreted as int32 through the round-offset input.
bool flr1Requested_{false};
TBuf<> flrGateBuf_;
__aicore__ inline void Flr1GateTable(GlobalTensor<int32_t> &out, GM_ADDR base)
{
    const uint64_t off = static_cast<uint64_t>(realMaxBatchSize)*hOutGMAlignSize
                       + 2U*realMaxBatchSize*RD_K*sizeof(int32_t);
    out.SetGlobalBuffer((__gm__ int32_t *)(base + off));
}
__aicore__ inline void Flr1Publish()
{
    tpipe_->Reset();
    QuantInit();
    tpipe_->InitBuffer(rdIdsBuf, RD_TILE * RD_K * sizeof(int32_t));
    tpipe_->InitBuffer(rdOrdBuf, RD_TILE * RD_K * sizeof(int32_t));
    tpipe_->InitBuffer(flrGateBuf_, RD_TILE * RD_K * sizeof(int32_t));
    LocalTensor<int32_t> gates = flrGateBuf_.Get<int32_t>();
    LocalTensor<int32_t> ids = rdIdsBuf.Get<int32_t>();
    LocalTensor<int32_t> ord = rdOrdBuf.Get<int32_t>();
    GlobalTensor<int32_t> outIds, outOrd;
    RankDedupTable(outIds, shareGM, false);
    RankDedupTable(outOrd, shareGM, true);
    GlobalTensor<int32_t> outGate;
    Flr1GateTable(outGate, shareGM);
    const uint32_t first = realMaxBatchSize * blockIdx / blockNum;
    const uint32_t limit = realMaxBatchSize * (blockIdx + 1) / blockNum;
    DataCopyExtParams copyIn{1U, static_cast<uint32_t>(h * sizeof(XType)), 0U, 0U, 0U};
    DataCopyExtParams copyPayload{1U, static_cast<uint32_t>(hUBAlignSize + sizeof(float)), 0U, 0U, 0U};
    DataCopyPadExtParams<XType> pad{false, 0U, 0U, 0U};
    for (uint32_t t = first; t < limit; t += RD_TILE) {
        const uint32_t rows = min(RD_TILE, limit - t);
        const uint32_t live = t < batchSize ? min(rows, batchSize - t) : 0;
        if (live) {
            DataCopy(ids, expertIdsGT[t * RD_K], live * RD_K);
            DataCopy(ord, sendTokenIdxGT[t * RD_K], live * RD_K);
            DataCopy(gates, rInSrcrankOffsetGT[t * RD_K], live * RD_K);
        }
        SyncFunc<HardEvent::MTE2_S>();
        for (uint32_t i = live * RD_K; i < rows * RD_K; ++i) {
            ids.SetValue(i, -1);
            ord.SetValue(i, 0);
            gates.SetValue(i, 0);
        }
        SyncFunc<HardEvent::S_MTE3>();
        SyncFunc<HardEvent::MTE2_MTE3>();
        DataCopy(outIds[t * RD_K], ids, rows * RD_K);
        DataCopy(outOrd[t * RD_K], ord, rows * RD_K);
        DataCopy(outGate[t * RD_K], gates, rows * RD_K);
        for (uint32_t i = 0; i < live; ++i) {
            // Quantization is per source activation (not per expert/scale).
            xInTensor = xInQueue.template AllocTensor<XType>();
            DataCopyPad(xInTensor, xGT[(t+i)*h], copyIn, pad);
            xInQueue.EnQue(xInTensor);
            xInTensor = xInQueue.template DeQue<XType>();
            xOutTensor = xOutQueue.template AllocTensor<ExpandXOutType>();
            QuantProcess();
            xOutQueue.EnQue(xOutTensor);
            xOutTensor = xOutQueue.template DeQue<ExpandXOutType>();
            // QuantProcess stores the last scale by scalar SetValue. The
            // original FillTriple flushed scalar writes before the MTE3 copy.
            SyncFunc<HardEvent::S_MTE3>();
            dstGT.SetGlobalBuffer((__gm__ ExpandXOutType *)(shareGM + (t+i)*hOutGMAlignSize));
            DataCopyPad(dstGT, xOutTensor, copyPayload);
            xOutQueue.FreeTensor(xOutTensor);
        }
        SyncFunc<HardEvent::MTE3_MTE2>();
        SyncFunc<HardEvent::MTE3_S>();
    }
    // Flush locally produced rows and metadata before SetStatus publishes peer-ready.
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void Flr1Expand()
{
    // WaitStatus finishes with a device-wide AIV SyncAll: any AIV can now
    // process any source/token, even when another AIV waited on that sender.
    tpipe_->Reset();
    tpipe_->InitBuffer(xQueue, BUFFER_NUM, hOutUBAlignSize);
    tpipe_->InitBuffer(rdIdsBuf, RD_TILE * RD_K * sizeof(int32_t));
    tpipe_->InitBuffer(rdOrdBuf, RD_TILE * RD_K * sizeof(int32_t));
    tpipe_->InitBuffer(flrGateBuf_, RD_TILE * RD_K * sizeof(int32_t));
    tpipe_->InitBuffer(expertGlobalOffsetBuf, Ceil(moeExpertNumPerRank * sizeof(int32_t), UB_ALIGN) * UB_ALIGN);
    tpipe_->InitBuffer(srcrankInExpertOffsetBuf, moeExpertNum * sizeof(int32_t));
    LocalTensor<int32_t> ids = rdIdsBuf.Get<int32_t>(), ord = rdOrdBuf.Get<int32_t>();
    LocalTensor<int32_t> gates = flrGateBuf_.Get<int32_t>();
    LocalTensor<int32_t> eo = expertGlobalOffsetBuf.Get<int32_t>();
    LocalTensor<int32_t> so = srcrankInExpertOffsetBuf.Get<int32_t>();
    DataCopyExtParams ecopy{1U, static_cast<uint32_t>(moeExpertNumPerRank*sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> ipad{false, 0U, 0U, 0U};
    DataCopyPad(eo, expertGlobalOffsetGT, ecopy, ipad);
    DataCopy(so, srcrankInExpertOffsetGT, moeExpertNum);
    const uint32_t total = realMaxBatchSize * epRankSize;
    uint32_t pos = total * blockIdx / blockNum;
    const uint32_t limit = total * (blockIdx + 1) / blockNum;
    const uint32_t low = epRankId * moeExpertNumPerRank;
    const uint32_t high = low + moeExpertNumPerRank;
    DataCopyExtParams xcopy{1U, static_cast<uint32_t>(h*sizeof(ExpandXOutType)), 0U, 0U, 0U};
    DataCopyExtParams scopy{1U, sizeof(float), 0U, 0U, 0U};

    DataCopyExtParams pcopy{1U, static_cast<uint32_t>(hUBAlignSize + sizeof(float)), 0U, 0U, 0U};
    DataCopyPadExtParams<ExpandXOutType> xpad{false, 0U, 0U, 0U};
    while (pos < limit) {
        const uint32_t src = pos / realMaxBatchSize;
        const uint32_t t = pos % realMaxBatchSize;
        const uint32_t rows = min(RD_TILE, min(limit-pos, realMaxBatchSize-t));
        GM_ADDR base = GetWindAddrByRankId(COMM_EP_IDX, src);
        GlobalTensor<int32_t> srcIds, srcOrd;
        RankDedupTable(srcIds, base, false);
        RankDedupTable(srcOrd, base, true);
        GlobalTensor<int32_t> srcGate;
        Flr1GateTable(srcGate, base);
        DataCopy(gates, srcGate[t*RD_K], rows*RD_K);
        DataCopy(ids, srcIds[t*RD_K], rows*RD_K);
        DataCopy(ord, srcOrd[t*RD_K], rows*RD_K);
        SyncFunc<HardEvent::MTE2_S>();
        for (uint32_t i = 0; i < rows; ++i) {
            uint32_t mask = 0, out[RD_K];
            for (uint32_t k = 0; k < RD_K; ++k) {
                uint32_t e = static_cast<uint32_t>(ids.GetValue(i*RD_K+k));
                if (e >= low && e < high) {
                    uint32_t local = e-low;
                    // Single round: the round-within-source offset is zero.
                    out[k] = eo.GetValue(local) + so.GetValue(local*epRankSize+src) + ord.GetValue(i*RD_K+k);
                    ids.SetValue(i*RD_K+k, static_cast<int32_t>(out[k]));
                    mask |= 1U << k;
                } else {
                    ids.SetValue(i*RD_K+k, -1);
                    gates.SetValue(i*RD_K+k, 0);
                }
            }
            if (!mask) continue;
            GlobalTensor<ExpandXOutType> from;
            from.SetGlobalBuffer((__gm__ ExpandXOutType *)(base + (t+i)*hOutGMAlignSize));
            xTmpTensor = xQueue.template AllocTensor<ExpandXOutType>();
            DataCopyPad(xTmpTensor, from, pcopy, xpad); // exactly once per (src,t,dst)
            xQueue.EnQue(xTmpTensor);
            xTmpTensor = xQueue.template DeQue<ExpandXOutType>();
            LocalTensor<float> scale = xTmpTensor.template ReinterpretCast<float>();
            for (uint32_t k = 0; k < RD_K; ++k) if (mask & (1U << k)) {
                const uint32_t row = out[k];
                GlobalTensor<ExpandXOutType> to;
                to.SetGlobalBuffer((__gm__ ExpandXOutType *)expandXOutGM + row*h);
                DataCopyPad(to, xTmpTensor, xcopy);
                DataCopyPad(dynamicScalesOutGT[row], scale[hUBAlignSize/sizeof(float)], scopy);

            }
            xQueue.FreeTensor(xTmpTensor);
        }
        // The flat token partitions are disjoint. One token is exactly a 32 B
        // unit in each plane. No shared line, tail overrun, atomic or stale slot.
        SyncFunc<HardEvent::MTE2_MTE3>();
        SyncFunc<HardEvent::S_MTE3>();
        DataCopy(expandIdxOutGT[pos*RD_K], ids, rows*RD_K);
        DataCopy(expandIdxOutGT[65536U+pos*RD_K], gates, rows*RD_K);
        SyncFunc<HardEvent::MTE3_MTE2>();
        pos += rows;
    }
    PipeBarrier<PIPE_ALL>();
}
