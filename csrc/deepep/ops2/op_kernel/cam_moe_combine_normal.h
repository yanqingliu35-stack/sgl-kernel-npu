#ifndef CAM_MOE_COMBINE_NORMAL_H
#define CAM_MOE_COMBINE_NORMAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "moe_distribute_base.h"
#include "cam_moe_combine_normal_tiling.h"
#include "comm_args.h"

namespace CamMoeCombineNormalImpl {
constexpr uint32_t RANK_ID_OFFSET_IN_SRC_INFO = 0U;
constexpr uint32_t TOKEN_IDX_OFFSET_IN_SRC_INFO = 1U;
constexpr uint32_t TOPK_IDX_OFFSET_IN_SRC_INFO = 2U;
constexpr uint64_t COMBINE_STATE_WIN_OFFSET = 8UL * 1024UL * 1024UL;
constexpr uint64_t MAGIC_WIN_OFFSET = 975UL * 1024UL;
constexpr uint32_t TOKEN_SRC_INFO_LEN = 3U;
constexpr uint32_t UB_32_ALIGN = 32U;
constexpr uint32_t MUL_256_ALIGN = 256U;
constexpr uint64_t WIN_512_ALIGN = 512UL;
constexpr uint32_t FLOAT_NUM_PER_ALIGN = 8U;
constexpr uint8_t DOUBLE_BUFFER = 2;
constexpr int64_t CYCLE_TO_TIME = 50;  // cycle num is converted into a fixed base unit of time, set at 50

template <AscendC::HardEvent event>
__aicore__ inline void SyncFunc()
{
    int32_t eventID = static_cast<int32_t>(GetTPipePtr()->FetchEventID(event));
    AscendC::SetFlag<event>(eventID);
    AscendC::WaitFlag<event>(eventID);
}

#define TemplateMC2TypeClass typename RecvXType, typename XType, typename SrcInfoType
#define TemplateMC2TypeFunc RecvXType, XType, SrcInfoType

using namespace AscendC;
template <TemplateMC2TypeClass>
class CamMoeCombineNormal
{
public:
    __aicore__ inline CamMoeCombineNormal(){};
    __aicore__ inline void Init(GM_ADDR recvX, GM_ADDR tokenSrcInfo, GM_ADDR epRecvCount, GM_ADDR topkWeights,
                                GM_ADDR tokenIdx, GM_ADDR tpRecvCount, GM_ADDR XOut, GM_ADDR sendCostStatsOut,
                                GM_ADDR workspaceGM, TPipe *pipe, GM_ADDR tiling);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitMagic();
    bool flrRequested_{false}, flrEnabled_{false};
    TBuf<> flrRowsBuf_, flrWtBuf_;
    __aicore__ inline void FlrSend();
    __aicore__ inline void FlrReceive();
    __aicore__ inline void FlrWait(uint32_t tokenIndex, uint32_t distinct);
    __aicore__ inline void FlrToken(uint32_t tokenIndex, uint32_t startTokenIndex);
    __aicore__ inline void InitGlobalBuffer(GM_ADDR recvX, GM_ADDR tokenSrcInfo, GM_ADDR epRecvCount,
                                            GM_ADDR topkWeights, GM_ADDR tokenIdx, GM_ADDR XOut,
                                            GM_ADDR sendCostStatsOut);
    __aicore__ inline void InitBuffLen();
    __aicore__ inline void CopyBufferToShareAndSetStatus();
    __aicore__ inline void CopyBufferToShare(uint32_t srcRankId, uint32_t srcTokenId, uint32_t srcTopkId,
                                             uint32_t tkIndex);
    __aicore__ inline void ReadBufferFromRemote();
    __aicore__ inline void WaitBuffCopy(uint32_t tokenIndex, uint32_t startTokenIndex);
    __aicore__ inline void SetStatusBySrcInfo(uint32_t srcRankId, uint32_t srcTokenId, uint32_t srcTopkId);
    __aicore__ inline void ReadBufferAndWeightedSum(uint32_t tokenIndex, uint32_t startTokenIndex);

    __aicore__ GM_ADDR GetStateAddrByRankId(const int32_t rankId)
    {
        return hccl_.GetWindowsInAddr(rankId) + winDataSizeOffset_ + Moe::NOTIFY_DISPATCH_BUFF_OFFSET;
    }

    __aicore__ GM_ADDR GetBufferAddrByRankId(const int32_t rankId)
    {
        return GetStateAddrByRankId(rankId) + COMBINE_STATE_WIN_OFFSET;
    }

    __aicore__ inline void SplitCoreCal(uint32_t totalNum, uint32_t &perCoreNum, uint32_t &startIdx, uint32_t &endIdx)
    {
        perCoreNum = totalNum / aivNum_;
        uint32_t remainderRankNum = totalNum % aivNum_;

        startIdx = perCoreNum * coreIdx_;
        if (coreIdx_ < remainderRankNum) {
            perCoreNum++;
            startIdx += coreIdx_;
        } else {
            startIdx += remainderRankNum;
        }
        endIdx = startIdx + perCoreNum;
    }

    Hccl<HCCL_SERVER_TYPE_AICPU> hccl_;
    __gm__ HcclOpResParam *epWinContext_{nullptr};
    __gm__ HcclOpResParam *tpWinContext_{nullptr};
    uint32_t axisBS_{0};
    uint32_t axisH_{0};
    uint32_t axisK_{0};
    uint32_t aivNum_{0};
    uint32_t epWorldSize_{0};
    uint32_t epRankId_{0};
    uint32_t coreIdx_{0};
    uint32_t moeExpertNum_{0};
    uint32_t moeExpertPerRankNum_{0};
    uint32_t magic_{0};
    uint64_t winDataSizeOffset_{0};
    uint32_t selfSendCnt_{0};
    uint32_t hRecvXTypeLen_{0};
    uint32_t tokenIdx32AlignLen_{0};
    uint32_t h32AlignFloatLen_{0};
    uint32_t h256AlignFloatLen_{0};
    uint32_t h32AlignRecvXLen_{0};
    uint32_t h512AlignRecvXLen_{0};
    uint32_t sendCostStatsBufSize_{0};
    uint64_t totalWinSize_{0};

    bool isEnableDiagnose_{false};

    TPipe *tpipe_{nullptr};
    TQue<QuePosition::VECIN, 1> weightedSumQueue_;
    TQue<QuePosition::VECOUT, 1> sendCostStatsOutQueue_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> localCopyQueue_;
    TBuf<> stateBuf_;
    TBuf<> tokenIdxBuf_;
    TBuf<> topkWeightsBuf_;
    TBuf<> tokenFloatBuf_;
    TBuf<> sumFloatBuf_;
    TBuf<> weightedMulBuf_;
    TBuf<> srcInfoBuf_;
    TBuf<> xOutBuf_;
    TBuf<> tempStateBuf_;

    GlobalTensor<RecvXType> recvXGM_;
    GlobalTensor<SrcInfoType> tokenSrcInfoGM_;
    GlobalTensor<SrcInfoType> epRecvCountGM_;
    GlobalTensor<SrcInfoType> tokenIdxGM_;
    GlobalTensor<float> topkWeightsGM_;
    GlobalTensor<XType> xOutGlobal_;
    GlobalTensor<int32_t> sendCostStatsGT_;
    GM_ADDR localRankGM_;
    GM_ADDR workspaceGM_;
};

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeCombineNormal<TemplateMC2TypeFunc>::InitMagic()
{
    GlobalTensor<int32_t> selfMagicTensor;
    selfMagicTensor.SetGlobalBuffer((__gm__ int32_t *)(hccl_.GetWindowsInAddr(epRankId_) + totalWinSize_ -
                                                       Moe::STATE_SIZE + MAGIC_WIN_OFFSET + coreIdx_ * WIN_512_ALIGN));
    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(selfMagicTensor);
    magic_ = selfMagicTensor(0);
    selfMagicTensor(0) = ((magic_ == 0) ? 1 : 0);
    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(selfMagicTensor);
}

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeCombineNormal<TemplateMC2TypeFunc>::InitGlobalBuffer(GM_ADDR recvX, GM_ADDR tokenSrcInfo,
                                                                                  GM_ADDR epRecvCount,
                                                                                  GM_ADDR topkWeights, GM_ADDR tokenIdx,
                                                                                  GM_ADDR XOut,
                                                                                  GM_ADDR sendCostStatsOut)
{
    recvXGM_.SetGlobalBuffer((__gm__ RecvXType *)recvX);
    tokenSrcInfoGM_.SetGlobalBuffer((__gm__ SrcInfoType *)tokenSrcInfo);
    epRecvCountGM_.SetGlobalBuffer((__gm__ int32_t *)epRecvCount);
    tokenIdxGM_.SetGlobalBuffer((__gm__ int32_t *)tokenIdx);
    topkWeightsGM_.SetGlobalBuffer((__gm__ float *)topkWeights);
    xOutGlobal_.SetGlobalBuffer((__gm__ XType *)XOut);
    if (isEnableDiagnose_) {
        sendCostStatsGT_.SetGlobalBuffer((__gm__ int32_t *)sendCostStatsOut);
    }
}

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeCombineNormal<TemplateMC2TypeFunc>::InitBuffLen()
{
    uint32_t hFloatSize = axisH_ * static_cast<uint32_t>(sizeof(float));
    h32AlignFloatLen_ = Ceil(hFloatSize, UB_32_ALIGN) * UB_32_ALIGN;
    h256AlignFloatLen_ = Ceil(hFloatSize, MUL_256_ALIGN) * MUL_256_ALIGN;
    hRecvXTypeLen_ = axisH_ * sizeof(RecvXType);
    h32AlignRecvXLen_ = Ceil(hRecvXTypeLen_, UB_32_ALIGN) * UB_32_ALIGN;
    h512AlignRecvXLen_ = Ceil(hRecvXTypeLen_, WIN_512_ALIGN) * WIN_512_ALIGN;
    if (isEnableDiagnose_) {
        sendCostStatsBufSize_ = Ceil(epWorldSize_ * sizeof(int32_t), UB_32_ALIGN) * UB_32_ALIGN;
    }
}

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeCombineNormal<TemplateMC2TypeFunc>::Init(GM_ADDR recvX, GM_ADDR tokenSrcInfo,
                                                                      GM_ADDR epRecvCount, GM_ADDR topkWeights,
                                                                      GM_ADDR tokenIdx, GM_ADDR tpRecvCount,
                                                                      GM_ADDR XOut, GM_ADDR sendCostStatsOut,
                                                                      GM_ADDR workspaceGM, TPipe *pipe, GM_ADDR tiling)
{
    workspaceGM_ = workspaceGM;
    tpipe_ = pipe;
    coreIdx_ = GetBlockIdx();

    REGISTER_TILING_DEFAULT(CamMoeCombineNormalTilingData);
    GET_TILING_DATA_WITH_STRUCT(CamMoeCombineNormalTilingData, tilingData, tiling);

    auto contextGM0 = AscendC::GetHcclContext<HCCL_GROUP_ID_0>();

    hccl_.InitV2(contextGM0, &tilingData);
    hccl_.SetCcTilingV2(offsetof(CamMoeCombineNormalTilingData, mc2CcTiling1));
    epWinContext_ = (__gm__ HcclOpResParam *)contextGM0;
    axisBS_ = tilingData.camMoeCombineNormalInfo.bs;
    axisH_ = tilingData.camMoeCombineNormalInfo.h;
    axisK_ = tilingData.camMoeCombineNormalInfo.k;
    aivNum_ = tilingData.camMoeCombineNormalInfo.aivNum;
    moeExpertNum_ = tilingData.camMoeCombineNormalInfo.moeExpertNum;
    moeExpertPerRankNum_ = tilingData.camMoeCombineNormalInfo.moeExpertPerRankNum;
    epWorldSize_ = tilingData.camMoeCombineNormalInfo.epWorldSize;
    epRankId_ = tilingData.camMoeCombineNormalInfo.epRankId;
    isEnableDiagnose_ = tilingData.camMoeCombineNormalInfo.isEnableDiagnose;
    totalWinSize_ = tilingData.camMoeCombineNormalInfo.totalWinSize;
    // The private host checks all dimensions, dtypes and 131072-word view first.
    // Regular stock triples and decode are never interpreted as FLR1 metadata.
    flrRequested_ = tilingData.camMoeCombineNormalInfo.perRoundTokens == 0x46520400U;
    if (flrRequested_) {
#if (ORIG_DTYPE_RECV_X == DT_BF16)
        flrEnabled_ = axisBS_==1024U && axisH_==4096U && axisK_==8U &&
            epWorldSize_==8U && moeExpertNum_==288U && moeExpertPerRankNum_==36U &&
            aivNum_==48U && tilingData.camMoeCombineNormalInfo.maxRound==1U &&
            tilingData.camMoeCombineNormalInfo.realMaxBs==1024U;
#endif
        isEnableDiagnose_=false;  // never access a diagnostic output on a private call
    }
    InitMagic();
    InitGlobalBuffer(recvX, tokenSrcInfo, epRecvCount, topkWeights, tokenIdx, XOut, sendCostStatsOut);
    InitBuffLen();

    PipeBarrier<PIPE_ALL>();
    winDataSizeOffset_ = static_cast<uint64_t>(magic_) * ((totalWinSize_ - 4 * Moe::STATE_SIZE) / 2UL);
    localRankGM_ = GetBufferAddrByRankId(epRankId_);
    DataCacheCleanAndInvalid<SrcInfoType, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(
        epRecvCountGM_[moeExpertNum_ - 1]);
    selfSendCnt_ = epRecvCountGM_(moeExpertNum_ - 1);
}

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeCombineNormal<TemplateMC2TypeFunc>::CopyBufferToShareAndSetStatus()
{
    PipeBarrier<PIPE_ALL>();
    uint32_t perBlockSendNum = 0, startTokenId = 0, endTokenId = 0;
    SplitCoreCal(selfSendCnt_, perBlockSendNum, startTokenId, endTokenId);
    if (perBlockSendNum == 0U) {
        return;
    }

    uint32_t blockLen = static_cast<uint32_t>(perBlockSendNum * TOKEN_SRC_INFO_LEN * sizeof(uint32_t));
    tpipe_->Reset();
    tpipe_->InitBuffer(stateBuf_, UB_32_ALIGN);
    tpipe_->InitBuffer(localCopyQueue_, DOUBLE_BUFFER, h32AlignRecvXLen_);
    tpipe_->InitBuffer(srcInfoBuf_, blockLen);
    LocalTensor<uint32_t> statusTensor = stateBuf_.Get<uint32_t>();
    Duplicate<uint32_t>(statusTensor, 0x3F800000, FLOAT_NUM_PER_ALIGN);

    LocalTensor<SrcInfoType> srcInfoLocal = srcInfoBuf_.Get<SrcInfoType>();
    const DataCopyExtParams dataCopyParams{1U, blockLen, 0U, 0U, 0U};
    const DataCopyPadExtParams<SrcInfoType> padParams{false, 0U, 0U, 0U};
    DataCopyPad(srcInfoLocal, tokenSrcInfoGM_[startTokenId * TOKEN_SRC_INFO_LEN], dataCopyParams, padParams);
    SyncFunc<AscendC::HardEvent::MTE2_S>();

    LocalTensor<int32_t> sendCostStatsTensor;
    if (isEnableDiagnose_) {
        tpipe_->InitBuffer(sendCostStatsOutQueue_, DOUBLE_BUFFER, sendCostStatsBufSize_);
        sendCostStatsTensor = sendCostStatsOutQueue_.AllocTensor<int32_t>();
        Duplicate<int32_t>(sendCostStatsTensor, 0, sendCostStatsBufSize_ / sizeof(int32_t));
    }

    for (uint32_t tokenIndex = startTokenId; tokenIndex < endTokenId; tokenIndex++) {
        uint32_t index = (tokenIndex - startTokenId) * TOKEN_SRC_INFO_LEN;
        uint32_t srcRankId = static_cast<uint32_t>(srcInfoLocal(index + RANK_ID_OFFSET_IN_SRC_INFO));
        uint32_t srcTokenId = static_cast<uint32_t>(srcInfoLocal(index + TOKEN_IDX_OFFSET_IN_SRC_INFO));
        uint32_t srcTopkId = static_cast<uint32_t>(srcInfoLocal(index + TOPK_IDX_OFFSET_IN_SRC_INFO));
        int64_t sendStartCycle = GetSystemCycle();

        CopyBufferToShare(srcRankId, srcTokenId, srcTopkId, tokenIndex);
        PipeBarrier<PIPE_ALL>();
        SetStatusBySrcInfo(srcRankId, srcTokenId, srcTopkId);

        if (isEnableDiagnose_) {
            SyncFunc<AscendC::HardEvent::MTE3_S>();
            int32_t durationTime = static_cast<int32_t>((GetSystemCycle() - sendStartCycle) / CYCLE_TO_TIME);  // us
            int32_t preTime = sendCostStatsTensor.GetValue(srcRankId);
            sendCostStatsTensor.SetValue(srcRankId, preTime + durationTime);
        }
    }

    if (isEnableDiagnose_) {
        SyncFunc<AscendC::HardEvent::S_MTE3>();
        AscendC::SetAtomicAdd<int32_t>();
        DataCopyExtParams statsCopyOutParams = {1U, static_cast<uint32_t>(epWorldSize_ * sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPad<int32_t>(sendCostStatsGT_, sendCostStatsTensor, statsCopyOutParams);
        AscendC::SetAtomicNone();
        sendCostStatsOutQueue_.FreeTensor<int32_t>(sendCostStatsTensor);
    }

    SyncFunc<AscendC::HardEvent::MTE3_S>();
}

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeCombineNormal<TemplateMC2TypeFunc>::CopyBufferToShare(uint32_t srcRankId,
                                                                                   uint32_t srcTokenId,
                                                                                   uint32_t srcTopkId, uint32_t tkIndex)
{
    uint32_t tokenOffset = tkIndex * axisH_;
    GM_ADDR dstGM = GetBufferAddrByRankId(srcRankId) + (srcTokenId * axisK_ + srcTopkId) * h512AlignRecvXLen_;
    GlobalTensor<XType> dstWindow;
    dstWindow.SetGlobalBuffer((__gm__ XType *)dstGM);
    DataCopyExtParams xOutCopyParams{1U, static_cast<uint32_t>(hRecvXTypeLen_), 0U, 0U, 0U};
    DataCopyPadExtParams<RecvXType> copyPadExtParams{false, 0U, 0U, 0U};

    LocalTensor<RecvXType> localCopyTensor;
    localCopyTensor = localCopyQueue_.AllocTensor<RecvXType>();
    DataCopyPad(localCopyTensor, recvXGM_[tokenOffset], xOutCopyParams, copyPadExtParams);
    localCopyQueue_.EnQue(localCopyTensor);
    localCopyTensor = localCopyQueue_.DeQue<RecvXType>();
    DataCopyPad(dstWindow, localCopyTensor, xOutCopyParams);
    localCopyQueue_.FreeTensor<RecvXType>(localCopyTensor);
}

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeCombineNormal<TemplateMC2TypeFunc>::SetStatusBySrcInfo(uint32_t srcRankId,
                                                                                    uint32_t srcTokenId,
                                                                                    uint32_t srcTopkId)
{
    LocalTensor<uint32_t> statusTensor = stateBuf_.Get<uint32_t>();
    GM_ADDR stateGM = GetStateAddrByRankId(srcRankId) + (srcTokenId * axisK_ + srcTopkId) * UB_32_ALIGN;
    GlobalTensor<uint32_t> stateGMTensor;
    stateGMTensor.SetGlobalBuffer((__gm__ uint32_t *)stateGM);
    DataCopy<uint32_t>(stateGMTensor, statusTensor, FLOAT_NUM_PER_ALIGN);
}

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeCombineNormal<TemplateMC2TypeFunc>::WaitBuffCopy(uint32_t tokenIndex,
                                                                              uint32_t startTokenIndex)
{
    LocalTensor<int32_t> tokenIdxLocal = tokenIdxBuf_.Get<int32_t>();
    int tempValidCount = 0;
    for (int topkId = 0; topkId < axisK_; ++topkId) {
        int expertId = tokenIdxLocal.GetValue((tokenIndex - startTokenIndex) * axisK_ + topkId);
        if (expertId < 0 || expertId >= moeExpertNum_) {
            continue;
        }
        ++tempValidCount;
    }
    uint32_t calCount = axisK_ * FLOAT_NUM_PER_ALIGN;
    GM_ADDR stateGM = GetStateAddrByRankId(epRankId_) + tokenIndex * axisK_ * UB_32_ALIGN;  // 计算地址偏移
    GlobalTensor<float> stateGMTensor;
    stateGMTensor.SetGlobalBuffer((__gm__ float *)stateGM);
    float current = (float)0.0;
    float target = (float)1.0 * tempValidCount * FLOAT_NUM_PER_ALIGN;
    SumParams sumPerKParams{1, calCount, calCount};
    LocalTensor<float> stateTensorLocal = stateBuf_.Get<float>();
    LocalTensor<float> tempStateTensorLocal = tempStateBuf_.Get<float>();
    while (current != target) {
        SyncFunc<AscendC::HardEvent::S_MTE2>();
        DataCopy<float>(stateTensorLocal, stateGMTensor, calCount);
        SyncFunc<AscendC::HardEvent::MTE2_V>();
        Sum(tempStateTensorLocal, stateTensorLocal, sumPerKParams);
        SyncFunc<AscendC::HardEvent::V_S>();
        current = tempStateTensorLocal(0);
    }
    SyncFunc<AscendC::HardEvent::S_V>();
    Duplicate<float>(tempStateTensorLocal, (float)0.0, calCount);
    SyncFunc<AscendC::HardEvent::V_MTE3>();
    DataCopy<float>(stateGMTensor, tempStateTensorLocal, calCount);
}

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeCombineNormal<TemplateMC2TypeFunc>::ReadBufferAndWeightedSum(uint32_t tokenIndex,
                                                                                          uint32_t startTokenIndex)
{
    LocalTensor<float> tokenFloatLocal = tokenFloatBuf_.Get<float>();
    LocalTensor<float> weightedMulBufLocal = weightedMulBuf_.Get<float>();
    LocalTensor<float> sumFloatBufLocal = sumFloatBuf_.Get<float>();
    LocalTensor<float> topkWeightsLocal = topkWeightsBuf_.Get<float>();
    LocalTensor<uint32_t> stateTensorLocal = stateBuf_.Get<uint32_t>();
    LocalTensor<int32_t> tokenIdxLocal = tokenIdxBuf_.Get<int32_t>();
    Duplicate(sumFloatBufLocal, static_cast<float>(0), axisH_);
    const DataCopyExtParams xOutCopyParams{1U, static_cast<uint32_t>(hRecvXTypeLen_), 0U, 0U, 0U};

    for (uint32_t topkId = 0U; topkId < axisK_; topkId++) {
        int expertId = tokenIdxLocal.GetValue((tokenIndex - startTokenIndex) * axisK_ + topkId);
        if (expertId < 0 || expertId >= moeExpertNum_) {
            continue;
        }
        float scale = topkWeightsLocal.GetValue((tokenIndex - startTokenIndex) * axisK_ + topkId);
        GM_ADDR localTokenAddr = localRankGM_ + (tokenIndex * axisK_ + topkId) * h512AlignRecvXLen_;
        GlobalTensor<XType> localTokenTensor;
        localTokenTensor.SetGlobalBuffer((__gm__ XType *)localTokenAddr);

        LocalTensor<XType> tmpToken = weightedSumQueue_.AllocTensor<XType>();
        const DataCopyPadExtParams<RecvXType> copyPadExtParams{false, 0U, 0U, 0U};
        DataCopyPad(tmpToken, localTokenTensor, xOutCopyParams, copyPadExtParams);
        weightedSumQueue_.EnQue(tmpToken);
        tmpToken = weightedSumQueue_.DeQue<XType>();
        Cast(tokenFloatLocal, tmpToken, AscendC::RoundMode::CAST_NONE, axisH_);
        PipeBarrier<PIPE_V>();
        AscendC::Muls(weightedMulBufLocal, tokenFloatLocal, scale, axisH_);
        PipeBarrier<PIPE_V>();
        AscendC::Add(sumFloatBufLocal, sumFloatBufLocal, weightedMulBufLocal, axisH_);
        weightedSumQueue_.FreeTensor<XType>(tmpToken);
    }
    PipeBarrier<PIPE_V>();
    LocalTensor<XType> xOutLocal = xOutBuf_.Get<XType>();
    Cast(xOutLocal, sumFloatBufLocal, AscendC::RoundMode::CAST_RINT, axisH_);
    SyncFunc<AscendC::HardEvent::V_MTE3>();
    SyncFunc<AscendC::HardEvent::S_MTE3>();
    DataCopyPad(xOutGlobal_[tokenIndex * axisH_], xOutLocal, xOutCopyParams);
}

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeCombineNormal<TemplateMC2TypeFunc>::ReadBufferFromRemote()
{
    if (axisBS_ == 0U) {
        return;
    }
    uint32_t tokenPerBlock = 0U, startTokenIndex = 0U, endTokenIndex = 0U;
    SplitCoreCal(axisBS_, tokenPerBlock, startTokenIndex, endTokenIndex);

    if (tokenPerBlock == 0U) {
        return;
    }

    tokenIdx32AlignLen_ = Ceil(tokenPerBlock * axisK_ * sizeof(int32_t), UB_32_ALIGN) * UB_32_ALIGN;

    tpipe_->Reset();
    tpipe_->InitBuffer(xOutBuf_, h32AlignRecvXLen_);
    tpipe_->InitBuffer(tokenFloatBuf_, h32AlignFloatLen_);
    tpipe_->InitBuffer(weightedMulBuf_, h256AlignFloatLen_);
    tpipe_->InitBuffer(sumFloatBuf_, h32AlignFloatLen_);
    tpipe_->InitBuffer(weightedSumQueue_, DOUBLE_BUFFER, h32AlignRecvXLen_);
    tpipe_->InitBuffer(stateBuf_, (axisK_)*UB_32_ALIGN);
    tpipe_->InitBuffer(tempStateBuf_, (axisK_)*UB_32_ALIGN);
    tpipe_->InitBuffer(topkWeightsBuf_, tokenPerBlock * axisK_ * sizeof(float));
    tpipe_->InitBuffer(tokenIdxBuf_, tokenIdx32AlignLen_);

    LocalTensor<float> topkWeightsLocal = topkWeightsBuf_.Get<float>();
    LocalTensor<int32_t> tokenIdxLocal = tokenIdxBuf_.Get<int32_t>();
    const DataCopyExtParams bskParams{1U, static_cast<uint32_t>(tokenPerBlock * axisK_ * sizeof(float)), 0U, 0U, 0U};
    const DataCopyExtParams tokenIdxParams{1U, tokenIdx32AlignLen_, 0U, 0U, 0U};
    const DataCopyPadExtParams<float> copyPadFloatParams{false, 0U, 0U, 0U};
    const DataCopyPadExtParams<int32_t> copyPadIntParams{false, 0U, 0U, 0U};
    DataCopyPad(topkWeightsLocal, topkWeightsGM_[startTokenIndex * axisK_], bskParams, copyPadFloatParams);
    DataCopyPad(tokenIdxLocal, tokenIdxGM_[startTokenIndex * axisK_], tokenIdxParams, copyPadIntParams);
    SyncFunc<AscendC::HardEvent::MTE2_S>();

    for (uint32_t tokenIndex = startTokenIndex; tokenIndex < endTokenIndex; tokenIndex++) {
        WaitBuffCopy(tokenIndex, startTokenIndex);
        SyncFunc<AscendC::HardEvent::MTE3_V>();  // 与结果搬出datacopy同tensor
        ReadBufferAndWeightedSum(tokenIndex, startTokenIndex);
    }
}

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeCombineNormal<TemplateMC2TypeFunc>::FlrWait(uint32_t tokenIndex,
                                                                              uint32_t tempValidCount)
{
    uint32_t calCount = axisK_ * FLOAT_NUM_PER_ALIGN;
    GM_ADDR stateGM = GetStateAddrByRankId(epRankId_) + tokenIndex * axisK_ * UB_32_ALIGN;  // 计算地址偏移
    GlobalTensor<float> stateGMTensor;
    stateGMTensor.SetGlobalBuffer((__gm__ float *)stateGM);
    float current = (float)0.0;
    float target = (float)1.0 * tempValidCount * FLOAT_NUM_PER_ALIGN;
    SumParams sumPerKParams{1, calCount, calCount};
    LocalTensor<float> stateTensorLocal = stateBuf_.Get<float>();
    LocalTensor<float> tempStateTensorLocal = tempStateBuf_.Get<float>();
    while (current != target) {
        SyncFunc<AscendC::HardEvent::S_MTE2>();
        DataCopy<float>(stateTensorLocal, stateGMTensor, calCount);
        SyncFunc<AscendC::HardEvent::MTE2_V>();
        Sum(tempStateTensorLocal, stateTensorLocal, sumPerKParams);
        SyncFunc<AscendC::HardEvent::V_S>();
        current = tempStateTensorLocal(0);
    }
    SyncFunc<AscendC::HardEvent::S_V>();
    Duplicate<float>(tempStateTensorLocal, (float)0.0, calCount);
    SyncFunc<AscendC::HardEvent::V_MTE3>();
    DataCopy<float>(stateGMTensor, tempStateTensorLocal, calCount);
}

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeCombineNormal<TemplateMC2TypeFunc>::FlrReceive()
{
    if (axisBS_ == 0U) {
        return;
    }
    uint32_t tokenPerBlock = 0U, startTokenIndex = 0U, endTokenIndex = 0U;
    SplitCoreCal(axisBS_, tokenPerBlock, startTokenIndex, endTokenIndex);

    if (tokenPerBlock == 0U) {
        return;
    }

    tokenIdx32AlignLen_ = Ceil(tokenPerBlock * axisK_ * sizeof(int32_t), UB_32_ALIGN) * UB_32_ALIGN;

    tpipe_->Reset();
    tpipe_->InitBuffer(xOutBuf_, h32AlignRecvXLen_);
    tpipe_->InitBuffer(tokenFloatBuf_, h32AlignFloatLen_);
    tpipe_->InitBuffer(weightedMulBuf_, h256AlignFloatLen_);
    tpipe_->InitBuffer(sumFloatBuf_, h32AlignFloatLen_);
    tpipe_->InitBuffer(weightedSumQueue_, DOUBLE_BUFFER, h32AlignRecvXLen_);
    tpipe_->InitBuffer(stateBuf_, (axisK_)*UB_32_ALIGN);
    tpipe_->InitBuffer(tempStateBuf_, (axisK_)*UB_32_ALIGN);
    tpipe_->InitBuffer(topkWeightsBuf_, tokenPerBlock * axisK_ * sizeof(float));
    tpipe_->InitBuffer(tokenIdxBuf_, tokenIdx32AlignLen_);

    LocalTensor<float> topkWeightsLocal = topkWeightsBuf_.Get<float>();
    LocalTensor<int32_t> tokenIdxLocal = tokenIdxBuf_.Get<int32_t>();
    const DataCopyExtParams bskParams{1U, static_cast<uint32_t>(tokenPerBlock * axisK_ * sizeof(float)), 0U, 0U, 0U};
    const DataCopyExtParams tokenIdxParams{1U, tokenIdx32AlignLen_, 0U, 0U, 0U};
    const DataCopyPadExtParams<float> copyPadFloatParams{false, 0U, 0U, 0U};
    const DataCopyPadExtParams<int32_t> copyPadIntParams{false, 0U, 0U, 0U};
    DataCopyPad(topkWeightsLocal, topkWeightsGM_[startTokenIndex * axisK_], bskParams, copyPadFloatParams);
    DataCopyPad(tokenIdxLocal, tokenIdxGM_[startTokenIndex * axisK_], tokenIdxParams, copyPadIntParams);
    SyncFunc<AscendC::HardEvent::MTE2_S>();

    for (uint32_t tokenIndex = startTokenIndex; tokenIndex < endTokenIndex; tokenIndex++) {
        FlrToken(tokenIndex, startTokenIndex);
    }
}

// Private single-round FLR1: each AIV owns whole source tokens, not expert slots.
// The two device-resident planes were written by the same Dispatch as these GMM results.
template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeCombineNormal<TemplateMC2TypeFunc>::FlrSend()
{
    if (selfSendCnt_ == 0U) {
        return;  // This rank must still run FlrReceive for its own tokens.
    }
    uint32_t n, begin, end;
    SplitCoreCal(axisBS_, n, begin, end);
    tpipe_->Reset();
    tpipe_->InitBuffer(flrRowsBuf_, n * 8U * sizeof(int32_t));
    tpipe_->InitBuffer(flrWtBuf_, n * 8U * sizeof(float));
    tpipe_->InitBuffer(localCopyQueue_, DOUBLE_BUFFER, h32AlignRecvXLen_);
    tpipe_->InitBuffer(weightedSumQueue_, DOUBLE_BUFFER, h32AlignRecvXLen_);
    tpipe_->InitBuffer(xOutBuf_, h32AlignRecvXLen_);
    tpipe_->InitBuffer(tokenFloatBuf_, h32AlignFloatLen_);
    tpipe_->InitBuffer(weightedMulBuf_, h256AlignFloatLen_);
    tpipe_->InitBuffer(sumFloatBuf_, h32AlignFloatLen_);
    tpipe_->InitBuffer(stateBuf_, UB_32_ALIGN);
    LocalTensor<uint32_t> ready = stateBuf_.Get<uint32_t>();
    Duplicate<uint32_t>(ready, 0x3F800000U, FLOAT_NUM_PER_ALIGN);
    SyncFunc<HardEvent::V_MTE3>();
    LocalTensor<SrcInfoType> rows = flrRowsBuf_.Get<SrcInfoType>();
    LocalTensor<SrcInfoType> wtBits = flrWtBuf_.Get<SrcInfoType>();
    LocalTensor<float> weights = wtBits.template ReinterpretCast<float>();
    LocalTensor<float> converted = tokenFloatBuf_.Get<float>();
    LocalTensor<float> weighted = weightedMulBuf_.Get<float>();
    LocalTensor<float> partial = sumFloatBuf_.Get<float>();
    LocalTensor<XType> bf = xOutBuf_.Get<XType>();
    const DataCopyExtParams rowCopy{1U,hRecvXTypeLen_,0U,0U,0U};
    const DataCopyPadExtParams<RecvXType> rowPad{false,0U,0U,0U};
    for (uint32_t turn = 0; turn != 8U; ++turn) {
        const uint32_t s = (epRankId_ + coreIdx_ + turn) & 7U;
        const uint32_t base = (s*1024U + begin)*8U;
        SyncFunc<HardEvent::S_MTE2>();
        DataCopy(rows, tokenSrcInfoGM_[base], n*8U);
        DataCopy(wtBits, tokenSrcInfoGM_[65536U+base], n*8U);
        SyncFunc<HardEvent::MTE2_S>();
        for (uint32_t t = begin; t != end; ++t) {
            const uint32_t loc = (t-begin)*8U;
            uint32_t live = 0U, phys[8], slot[8];
            for (uint32_t k=0; k!=8U; ++k) {
                const int32_t r = rows.GetValue(loc+k);
                if (r >= 0) {
                    phys[live] = static_cast<uint32_t>(r);
                    slot[live++] = k;
                }
            }
            if (live == 0U) continue;
            const uint32_t leader = slot[0];
            if (live == 1U) {
                // No extra BF16 rounding for a singleton: owner applies its weight.
                CopyBufferToShare(s,t,leader,phys[0]);
            } else {
                Duplicate<float>(partial, 0.0f, axisH_);
                PipeBarrier<PIPE_V>();
                for (uint32_t j=0; j!=live; ++j) {
                    LocalTensor<RecvXType> in = weightedSumQueue_.template AllocTensor<RecvXType>();
                    DataCopyPad(in, recvXGM_[phys[j]*axisH_], rowCopy, rowPad);
                    weightedSumQueue_.EnQue(in);
                    in = weightedSumQueue_.template DeQue<RecvXType>();
                    Cast(converted, in, RoundMode::CAST_NONE, axisH_);
                    PipeBarrier<PIPE_V>();
                    Muls(weighted, converted, weights.GetValue(loc+slot[j]), axisH_);
                    PipeBarrier<PIPE_V>();
                    Add(partial, partial, weighted, axisH_);
                    PipeBarrier<PIPE_V>();
                    weightedSumQueue_.template FreeTensor<RecvXType>(in);
                }
                Cast(bf, partial, RoundMode::CAST_RINT, axisH_);
                SyncFunc<HardEvent::V_MTE3>();
                GlobalTensor<XType> dst;
                dst.SetGlobalBuffer((__gm__ XType*)(GetBufferAddrByRankId(s) +
                    static_cast<uint64_t>(t*8U+leader)*h512AlignRecvXLen_));
                DataCopyPad(dst,bf,rowCopy);
            }
            // Retain the stock payload-before-ready ordering. Each flag has one writer.
            PipeBarrier<PIPE_ALL>();
            SetStatusBySrcInfo(s,t,leader);
        }
    }
    PipeBarrier<PIPE_ALL>();
    SyncFunc<HardEvent::MTE3_S>();
}

template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeCombineNormal<TemplateMC2TypeFunc>::FlrToken(uint32_t t, uint32_t first)
{
    LocalTensor<int32_t> ids = tokenIdxBuf_.Get<int32_t>();
    LocalTensor<float> weights = topkWeightsBuf_.Get<float>();
    const uint32_t off = (t-first)*8U;
    uint32_t seen=0U, multi=0U, leaderMask=0U, distinct=0U, peerBit[8];
    for (uint32_t k=0; k!=8U; ++k) {
        const uint32_t e = static_cast<uint32_t>(ids.GetValue(off+k));
        if (e>=288U) continue;
        const uint32_t b = 1U << (e/36U);
        if (seen & b) { multi |= b; continue; }
        seen |= b;
        leaderMask |= 1U<<k;
        peerBit[k] = b;
        ++distinct;
    }
    FlrWait(t,distinct);
    SyncFunc<HardEvent::MTE3_V>();  // completed state clear before scratch reuse
    LocalTensor<float> converted=tokenFloatBuf_.Get<float>();
    LocalTensor<float> weighted=weightedMulBuf_.Get<float>();
    LocalTensor<float> sum=sumFloatBuf_.Get<float>();
    LocalTensor<XType> out=xOutBuf_.Get<XType>();
    Duplicate(sum,0.0f,axisH_);
    PipeBarrier<PIPE_V>();
    const DataCopyExtParams cp{1U,hRecvXTypeLen_,0U,0U,0U};
    const DataCopyPadExtParams<XType> pad{false,0U,0U,0U};
    for (uint32_t k=0; k!=8U; ++k) {
        if (!(leaderMask & (1U<<k))) continue;
        GlobalTensor<XType> slotGM;
        slotGM.SetGlobalBuffer((__gm__ XType*)(localRankGM_+
            static_cast<uint64_t>(t*8U+k)*h512AlignRecvXLen_));
        LocalTensor<XType> in=weightedSumQueue_.template AllocTensor<XType>();
        DataCopyPad(in,slotGM,cp,pad);
        weightedSumQueue_.EnQue(in);
        in=weightedSumQueue_.template DeQue<XType>();
        Cast(converted,in,RoundMode::CAST_NONE,axisH_);
        PipeBarrier<PIPE_V>();
        if (multi & peerBit[k]) {
            Add(sum,sum,converted,axisH_);  // already weighted in FP32 by the expert card
        } else {
            Muls(weighted,converted,weights.GetValue(off+k),axisH_);
            PipeBarrier<PIPE_V>();
            Add(sum,sum,weighted,axisH_);
        }
        PipeBarrier<PIPE_V>();
        weightedSumQueue_.template FreeTensor<XType>(in);
    }
    Cast(out,sum,RoundMode::CAST_RINT,axisH_);
    SyncFunc<HardEvent::V_MTE3>();
    DataCopyPad(xOutGlobal_[t*axisH_],out,cp);
    // The same UB output is reused on this AIV for the following source token.
    SyncFunc<HardEvent::MTE3_V>();
}


template <TemplateMC2TypeClass>
__aicore__ inline void CamMoeCombineNormal<TemplateMC2TypeFunc>::Process()
{
    if ASCEND_IS_AIV {  // 全aiv处理
        if (flrRequested_) {
            if (flrEnabled_) {
                FlrSend();
                FlrReceive();
            }
        } else {
            CopyBufferToShareAndSetStatus();
            ReadBufferFromRemote();
        }
    }
    hccl_.Finalize();
}

}  // namespace CamMoeCombineNormalImpl
#endif  // MOE_COMBINE_IMPL_H
