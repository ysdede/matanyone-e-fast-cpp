// TensorRT plugin "MaeCoarseAffinity": the low-resolution matching pass of the memory readout as
// one layer on the GPU's tensor cores. See coarse_affinity_kernels.h.
#include "coarse_affinity_kernels.h"
#include "plugin_common.h"

#include <cstring>
#include <new>
#include <vector>

namespace mae
{
using namespace nvinfer1;

namespace
{
char const* const kPluginName = "MaeCoarseAffinity";
char const* const kPluginVersion = "1";
char const* const kPluginNamespace = "";

struct IntField
{
    char const* name;
    int CoarseParams::* member;
};

// Node attributes of the ONNX op, which are also the fields serialized into the engine.
IntField const kIntFields[] = {
    {"h", &CoarseParams::h}, {"w", &CoarseParams::w}, {"s", &CoarseParams::s}, {"frames", &CoarseParams::frames},
    {"ck", &CoarseParams::ck}, {"exact", &CoarseParams::exact}, {"q_half", &CoarseParams::qHalf},
    {"locations", &CoarseParams::locations}, {"sel_logits", &CoarseParams::selLogits},
};
char const* const kPenaltyField = "penalty";
// Serialized into engines only: the scratch memory TensorRT reserved for the plugin when the engine
// was built. A library whose kernels need a different amount must not run that engine.
char const* const kWorkspaceField = "workspace";

enum Input { kKey, kSelection, kTable, kNumInputs };
// The factors are FP32: the layers that multiply with them are this library's, and what one of
// its layers hands to another keeps its type.
enum Output { kWeights, kFactors, kNumOutputs };

int64_t cellsOf(CoarseParams const& p)
{
    return static_cast<int64_t>((p.h + p.s - 1) / p.s) * ((p.w + p.s - 1) / p.s);
}

DataType outputType(int32_t output) { return output == kFactors ? DataType::kFLOAT : DataType::kHALF; }

class CoarseAffinityPlugin final : public IPluginV3,
                                   public IPluginV3OneCore,
                                   public IPluginV3OneBuild,
                                   public IPluginV3OneRuntime
{
public:
    //! `usable` is false for an engine built with another version of this library (see the creator).
    explicit CoarseAffinityPlugin(CoarseParams const& params, bool usable = true)
        : mParams(params)
        , mUsable(usable)
    {
        for (IntField const& f : kIntFields)
            mFields.emplace_back(f.name, &(mParams.*f.member), PluginFieldType::kINT32, 1);
        mFields.emplace_back(kPenaltyField, &mParams.penalty, PluginFieldType::kFLOAT32, 1);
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

    IPluginV3* clone() noexcept override { return new (std::nothrow) CoarseAffinityPlugin(mParams, mUsable); }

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
        if (nbOutputs != kNumOutputs || nbInputs != kNumInputs) return 1;
        for (int32_t i = 0; i < kNumOutputs; ++i) outputTypes[i] = outputType(i);
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const*, int32_t nbInputs, DimsExprs const*, int32_t, DimsExprs* outputs,
        int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept override
    {
        if (nbOutputs != kNumOutputs || nbInputs != kNumInputs) return 1;
        IDimensionExpr const* const cells = exprBuilder.constant(static_cast<int32_t>(cellsOf(mParams)));
        outputs[kWeights].nbDims = 2;
        outputs[kWeights].d[0] = cells;
        outputs[kWeights].d[1] = exprBuilder.constant(mParams.locations);
        outputs[kFactors].nbDims = 1;
        outputs[kFactors].d[0] = cells;
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != kNumInputs || nbOutputs != kNumOutputs || pos < 0 || pos >= kNumInputs + kNumOutputs) return false;
        PluginTensorDesc const& desc = inOut[pos].desc;
        if (desc.format != TensorFormat::kLINEAR) return false;
        if (pos == kTable) return desc.type == DataType::kHALF;
        if (pos < kNumInputs) return desc.type == floatType(mParams.qHalf);
        return desc.type == outputType(pos - kNumInputs);
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override
    {
        return coarseWorkspaceSize(mParams);
    }

    // ---- runtime ----
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept override
    {
        if (!mUsable || nbInputs != kNumInputs || nbOutputs != kNumOutputs) return 1;
        CoarseParams const& p = mParams;
        int64_t const cells = cellsOf(p), plane = static_cast<int64_t>(p.h) * p.w;
        bool ok = volume(in[kKey]) == p.ck * plane && volume(in[kSelection]) == p.ck * plane
            && in[kTable].dims.nbDims == 2 && in[kTable].dims.d[0] == p.ck + 2 && in[kTable].dims.d[1] == p.locations
            && volume(out[kWeights]) == cells * p.locations && volume(out[kFactors]) == cells;
        return ok ? 0 : 1;
    }

    int32_t enqueue(PluginTensorDesc const*, PluginTensorDesc const*, void const* const* inputs, void* const* outputs,
        void* workspace, cudaStream_t stream) noexcept override
    {
        if (!mUsable) return 1;
        CoarseTensors t{};
        t.key = inputs[kKey];
        t.selection = inputs[kSelection];
        t.table = inputs[kTable];
        t.weights = outputs[kWeights];
        t.factors = static_cast<float*>(outputs[kFactors]);
        return launched(kPluginName, coarseEnqueue(mParams, t, workspace, stream));
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mCollection; }

private:
    CoarseParams mParams;
    bool mUsable;
    int64_t mWorkspace = static_cast<int64_t>(coarseWorkspaceSize(mParams));
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};

class CoarseAffinityCreator final : public IPluginCreatorV3One
{
public:
    CoarseAffinityCreator()
    {
        for (IntField const& f : kIntFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back(kPenaltyField, nullptr, PluginFieldType::kFLOAT32, 1);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase phase) noexcept override
    {
        if (fc == nullptr) return nullptr;
        CoarseParams params{};
        size_t found = 0;
        bool havePenalty = false;
        int64_t workspace = -1; // only engines carry it
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            PluginField const& field = fc->fields[i];
            if (field.name == nullptr) continue;
            if (std::strcmp(field.name, kPenaltyField) == 0)
            {
                havePenalty = readFloat(field, params.penalty);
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
        if (!havePenalty || found != sizeof(kIntFields) / sizeof(kIntFields[0])) return nullptr;
        params.exact = params.exact ? 1 : 0;
        params.qHalf = params.qHalf ? 1 : 0;
        params.selLogits = params.selLogits ? 1 : 0;
        if (char const* const why = coarseUnsupported(params))
        {
            logError(why);
            return nullptr;
        }
        // As for MaeSparseRefine: an engine whose scratch memory was reserved for other kernels
        // gets a plugin in which every call fails.
        bool const usable = phase != TensorRTPhase::kRUNTIME || workspace == static_cast<int64_t>(coarseWorkspaceSize(params));
        if (!usable)
            logError("MaeCoarseAffinity: this engine was built with a different version of the plugin library and "
                     "cannot run; build the engines again");
        return new (std::nothrow) CoarseAffinityPlugin(params, usable);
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

IPluginCreatorInterface* coarseAffinityCreator()
{
    static CoarseAffinityCreator creator;
    return &creator;
}
} // namespace mae
