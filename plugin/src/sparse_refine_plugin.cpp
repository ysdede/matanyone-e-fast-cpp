// TensorRT plugin "MaeSparseRefine": one coarse-to-fine step of MatAnyone-E's sparse memory
// propagation (query pruning, memory pruning, top-k matching and readout) as a single layer.
// With the attribute `subtract` it takes one more input, the previous frame's value, and returns
// the readout minus that: the difference is what the layers after the last step work with, and
// the kernels write every output value exactly once anyway. Its second output is the number of
// coarse cells it refined, which the pipeline watches.
//
#include "plugin_common.h"
#include "sparse_refine_kernels.h"

#include <cstring>
#include <new>
#include <vector>

namespace mae
{
using namespace nvinfer1;

namespace
{
char const* const kPluginName = "MaeSparseRefine";
char const* const kPluginVersion = "1";
char const* const kPluginNamespace = "";

struct IntField
{
    char const* name;
    int RefineParams::* member;
};

// Node attributes of the ONNX op, which are also the fields serialized into the engine.
IntField const kIntFields[] = {
    {"hp", &RefineParams::hp}, {"wp", &RefineParams::wp}, {"hs", &RefineParams::hs}, {"ws", &RefineParams::ws},
    {"h0", &RefineParams::h0}, {"w0", &RefineParams::w0}, {"r", &RefineParams::r}, {"rq", &RefineParams::rq},
    {"frames", &RefineParams::frames}, {"ck", &RefineParams::ck}, {"cv", &RefineParams::cv},
    {"top_k", &RefineParams::topk}, {"max_keep", &RefineParams::maxKeep}, {"q_half", &RefineParams::qHalf},
    {"mem_half", &RefineParams::memHalf}, {"value_half", &RefineParams::valueHalf},
    {"coarse_half", &RefineParams::coarseHalf}, {"fine_half", &RefineParams::fineHalf},
    {"uncert_half", &RefineParams::uncertHalf}, {"feat0_half", &RefineParams::feat0Half},
    {"subtract", &RefineParams::subtract}, {"last_half", &RefineParams::lastHalf},
    {"affinity_half", &RefineParams::affinityHalf}, {"coarse_scaled", &RefineParams::coarseScaled},
    {"last_packed", &RefineParams::lastPacked}, {"sel_logits", &RefineParams::selLogits},
};
char const* const kTauField = "tau";
// Serialized into engines only: the scratch memory TensorRT reserved for the plugin when the engine
// was built. A library whose kernels need a different amount must not run that engine.
char const* const kWorkspaceField = "workspace";

// `kLast` only exists with `subtract`; the inputs before it always do.
enum Input { kUncert, kCoarse, kQKey, kQSel, kAffinity0, kFactors0, kMemFeat0, kMemKey, kMemValue, kMemKeep, kLast, kMaxInputs };
enum Output { kFine, kCount, kNumOutputs };

class SparseRefinePlugin final : public IPluginV3,
                                 public IPluginV3OneCore,
                                 public IPluginV3OneBuild,
                                 public IPluginV3OneRuntime
{
public:
    //! `usable` is false for an engine built with another version of this library (see the creator).
    explicit SparseRefinePlugin(RefineParams const& params, bool usable = true)
        : mParams(params)
        , mUsable(usable)
    {
        for (IntField const& f : kIntFields)
            mFields.emplace_back(f.name, &(mParams.*f.member), PluginFieldType::kINT32, 1);
        mFields.emplace_back(kTauField, &mParams.tau, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back(kWorkspaceField, &mWorkspace, PluginFieldType::kINT64, 1);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    // ---- IPluginV3 ----
    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override
    {
        if (type == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (type == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return static_cast<IPluginV3OneCore*>(this);
    }

    IPluginV3* clone() noexcept override { return new (std::nothrow) SparseRefinePlugin(mParams, mUsable); }

    // ---- core ----
    AsciiChar const* getPluginName() const noexcept override { return kPluginName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kPluginVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kPluginNamespace; }

    // ---- build ----
    int32_t getNbOutputs() const noexcept override { return kNumOutputs; }

    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override
    {
        return 0;
    }

    int32_t getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs, DataType const*, int32_t nbInputs) const noexcept override
    {
        if (nbOutputs != kNumOutputs || nbInputs != numInputs()) return 1;
        outputTypes[kFine] = floatType(mParams.fineHalf);
        outputTypes[kCount] = DataType::kFLOAT;
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const*, int32_t nbInputs, DimsExprs const*, int32_t, DimsExprs* outputs,
        int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept override
    {
        if (nbOutputs != kNumOutputs || nbInputs != numInputs()) return 1;
        outputs[kFine].nbDims = 4;
        outputs[kFine].d[0] = exprBuilder.constant(1);
        outputs[kFine].d[1] = exprBuilder.constant(mParams.cv);
        outputs[kFine].d[2] = exprBuilder.constant(mParams.hs);
        outputs[kFine].d[3] = exprBuilder.constant(mParams.ws);
        outputs[kCount].nbDims = 1;
        outputs[kCount].d[0] = exprBuilder.constant(1);
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != numInputs() || nbOutputs != kNumOutputs || pos < 0 || pos >= nbInputs + kNumOutputs) return false;
        PluginTensorDesc const& desc = inOut[pos].desc;
        // `last` in the layout the node says (it only exists with `subtract`), everything else channel-first.
        bool const packed = mParams.subtract && mParams.lastPacked && pos == kLast;
        if (desc.format != (packed ? TensorFormat::kHWC8 : TensorFormat::kLINEAR)) return false;
        if (pos < nbInputs) return desc.type == expectedType(pos);
        return desc.type == (pos - nbInputs == kFine ? floatType(mParams.fineHalf) : DataType::kFLOAT);
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override
    {
        return refineWorkspaceSize(mParams);
    }

    // ---- runtime ----
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const*, int32_t nbOutputs) noexcept override
    {
        if (!mUsable || nbInputs != numInputs() || nbOutputs != kNumOutputs) return 1;
        RefineParams const& p = mParams;
        int64_t n0 = static_cast<int64_t>(p.h0) * p.w0, ns = static_cast<int64_t>(p.hs) * p.ws;
        bool ok = volume(in[kUncert]) == static_cast<int64_t>(p.hp) * p.wp
            && volume(in[kCoarse]) == static_cast<int64_t>(p.cv) * p.hp * p.wp
            && volume(in[kQKey]) == p.ck * ns && volume(in[kQSel]) == p.ck * ns
            // The coarsest tables: [queries, locations] and [features, locations], the locations
            // being those of every frame followed by any number that never hold data.
            && in[kAffinity0].dims.nbDims == 2 && in[kAffinity0].dims.d[0] == n0
            && in[kAffinity0].dims.d[1] >= p.frames * n0 && in[kAffinity0].dims.d[1] <= 0x7fffffff
            && volume(in[kFactors0]) == n0
            && in[kMemFeat0].dims.nbDims == 2 && in[kMemFeat0].dims.d[0] >= 1
            && in[kMemFeat0].dims.d[1] == in[kAffinity0].dims.d[1]
            && volume(in[kMemKey]) == (p.frames * ns + 1) * (p.ck + 1)
            && volume(in[kMemValue]) == (p.frames * ns + 1) * p.cv && volume(in[kMemKeep]) == 1
            && (!p.subtract || volume(in[kLast]) == p.cv * ns);
        return ok ? 0 : 1;
    }

    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const*, void const* const* inputs,
        void* const* outputs, void* workspace, cudaStream_t stream) noexcept override
    {
        if (!mUsable) return 1;
        RefineTensors t{};
        t.uncert = inputs[kUncert];
        t.coarse = inputs[kCoarse];
        t.qKey = inputs[kQKey];
        t.qSel = inputs[kQSel];
        t.affinity0 = inputs[kAffinity0];
        t.factors0 = static_cast<float const*>(inputs[kFactors0]);
        // The last row of the coarsest memory table says whether a location holds data (0) or not.
        t.locations0 = static_cast<int>(inputDesc[kMemFeat0].dims.d[1]);
        t.invalid0 = static_cast<char const*>(inputs[kMemFeat0])
            + static_cast<size_t>(inputDesc[kMemFeat0].dims.d[0] - 1) * t.locations0 * (mParams.feat0Half ? 2 : 4);
        t.memKey = inputs[kMemKey];
        t.memValue = inputs[kMemValue];
        t.memKeep = inputs[kMemKeep];
        t.last = mParams.subtract ? inputs[kLast] : nullptr;
        t.fine = outputs[kFine];
        t.count = static_cast<float*>(outputs[kCount]);
        return refineEnqueue(mParams, t, workspace, stream);
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mCollection; }

private:
    int32_t numInputs() const { return mParams.subtract ? kMaxInputs : kLast; }

    //! Type of input `pos`.
    DataType expectedType(int32_t pos) const
    {
        switch (pos)
        {
        case kUncert: return floatType(mParams.uncertHalf);
        case kMemFeat0: return floatType(mParams.feat0Half);
        case kAffinity0: return floatType(mParams.affinityHalf);
        case kFactors0: return DataType::kFLOAT;
        case kQKey: case kQSel: return floatType(mParams.qHalf);
        case kMemKey: return floatType(mParams.memHalf);
        case kMemValue: return floatType(mParams.valueHalf);
        case kMemKeep: return DataType::kINT32;
        case kLast: return floatType(mParams.lastHalf);
        default: return floatType(mParams.coarseHalf); // the coarse readout
        }
    }

    RefineParams mParams;
    bool mUsable;
    int64_t mWorkspace = static_cast<int64_t>(refineWorkspaceSize(mParams));
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};

class SparseRefineCreator final : public IPluginCreatorV3One
{
public:
    SparseRefineCreator()
    {
        for (IntField const& f : kIntFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back(kTauField, nullptr, PluginFieldType::kFLOAT32, 1);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase phase) noexcept override
    {
        if (fc == nullptr) return nullptr;
        RefineParams params{};
        size_t found = 0;
        bool haveTau = false;
        int64_t workspace = -1; // only engines carry it
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            PluginField const& field = fc->fields[i];
            if (field.name == nullptr) continue;
            if (std::strcmp(field.name, kTauField) == 0)
            {
                haveTau = readFloat(field, params.tau);
                continue;
            }
            if (std::strcmp(field.name, kWorkspaceField) == 0)
            {
                if (field.data != nullptr && field.type == PluginFieldType::kINT64 && field.length == 1)
                    workspace = *static_cast<int64_t const*>(field.data);
                continue;
            }
            for (IntField const& f : kIntFields)
                if (std::strcmp(field.name, f.name) == 0 && readInt(field, params.*f.member)) ++found;
        }
        if (!haveTau || found != sizeof(kIntFields) / sizeof(kIntFields[0]) || refineUnsupported(params)) return nullptr;
        // TensorRT reserved the scratch memory when it built the engine. Kernels that need another
        // amount must not run on it, and TensorRT does not survive a creator that returns nothing
        // here, so the plugin is created in a state in which every call fails.
        bool usable = phase != TensorRTPhase::kRUNTIME || workspace == static_cast<int64_t>(refineWorkspaceSize(params));
        if (!usable)
            logError("MaeSparseRefine: this engine was built with a different version of the plugin library and "
                     "cannot run; build the engines again");
        return new (std::nothrow) SparseRefinePlugin(params, usable);
    }

    PluginFieldCollection const* getFieldNames() noexcept override { return &mCollection; }
    AsciiChar const* getPluginName() const noexcept override { return kPluginName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kPluginVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kPluginNamespace; }

private:
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};
} // namespace

IPluginCreatorInterface* sparseRefineCreator()
{
    static SparseRefineCreator creator;
    return &creator;
}
} // namespace mae
