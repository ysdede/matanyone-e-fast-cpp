// TensorRT plugin "MaeUncertainty": the uncertainty head of the memory readout for one level of
// the matching grid, as one layer on the GPU's tensor cores. See uncertainty_kernels.h.
#include "plugin_common.h"
#include "uncertainty_kernels.h"

#include <cstring>
#include <new>
#include <vector>

namespace mae
{
using namespace nvinfer1;

namespace
{
char const* const kPluginName = "MaeUncertainty";
char const* const kPluginVersion = "1";
char const* const kPluginNamespace = "";

struct IntField
{
    char const* name;
    int UncertaintyParams::* member;
};

// Node attributes of the ONNX op, which are also the fields serialized into the engine.
IntField const kIntFields[] = {
    {"h", &UncertaintyParams::h}, {"w", &UncertaintyParams::w}, {"fh", &UncertaintyParams::fh},
    {"fw", &UncertaintyParams::fw}, {"s", &UncertaintyParams::s}, {"cv", &UncertaintyParams::cv},
    {"u", &UncertaintyParams::u}, {"m", &UncertaintyParams::m}, {"scaled", &UncertaintyParams::scaled},
    {"subtract", &UncertaintyParams::subtract}, {"out_half", &UncertaintyParams::outHalf},
};
// Serialized into engines only: the scratch memory TensorRT reserved for the plugin when the engine
// was built. A library whose kernels need a different amount must not run that engine.
char const* const kWorkspaceField = "workspace";

// The inputs in the node's order: value, [factors], [last], cur, prev, mask, weights.
struct Inputs
{
    int value = 0, factors = -1, last = -1, cur, prev, mask, weights, count;

    explicit Inputs(UncertaintyParams const& p)
    {
        int next = 1;
        if (p.scaled) factors = next++;
        if (p.subtract) last = next++;
        cur = next++;
        prev = next++;
        mask = next++;
        weights = next++;
        count = next;
    }
};

class UncertaintyPlugin final : public IPluginV3,
                                public IPluginV3OneCore,
                                public IPluginV3OneBuild,
                                public IPluginV3OneRuntime
{
public:
    //! `usable` is false for an engine built with another version of this library (see the creator).
    explicit UncertaintyPlugin(UncertaintyParams const& params, bool usable = true)
        : mParams(params)
        , mIn(params)
        , mUsable(usable)
    {
        for (IntField const& f : kIntFields)
            mFields.emplace_back(f.name, &(mParams.*f.member), PluginFieldType::kINT32, 1);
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

    IPluginV3* clone() noexcept override { return new (std::nothrow) UncertaintyPlugin(mParams, mUsable); }

    // ---- core ----
    AsciiChar const* getPluginName() const noexcept override { return kPluginName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kPluginVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kPluginNamespace; }

    // ---- build ----
    int32_t getNbOutputs() const noexcept override { return 1; }

    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override
    {
        return 0;
    }

    int32_t getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs, DataType const*, int32_t nbInputs) const noexcept override
    {
        if (nbOutputs != 1 || nbInputs != mIn.count) return 1;
        outputTypes[0] = floatType(mParams.outHalf);
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const*, int32_t nbInputs, DimsExprs const*, int32_t, DimsExprs* outputs,
        int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept override
    {
        if (nbOutputs != 1 || nbInputs != mIn.count) return 1;
        outputs[0].nbDims = 4;
        outputs[0].d[0] = exprBuilder.constant(1);
        outputs[0].d[1] = exprBuilder.constant(1);
        outputs[0].d[2] = exprBuilder.constant(mParams.h);
        outputs[0].d[3] = exprBuilder.constant(mParams.w);
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != mIn.count || nbOutputs != 1 || pos < 0 || pos > mIn.count) return false;
        PluginTensorDesc const& desc = inOut[pos].desc;
        if (desc.format != TensorFormat::kLINEAR) return false;
        if (pos == mIn.count) return desc.type == floatType(mParams.outHalf);
        // The factors come from MaeCoarseAffinity in FP32; everything else is stored in FP16.
        return desc.type == (pos == mIn.factors ? DataType::kFLOAT : DataType::kHALF);
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override
    {
        return uncertaintyWorkspaceSize(mParams);
    }

    // ---- runtime ----
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept override
    {
        if (!mUsable || nbInputs != mIn.count || nbOutputs != 1) return 1;
        UncertaintyParams const& p = mParams;
        int64_t const cells = static_cast<int64_t>(p.h) * p.w, full = static_cast<int64_t>(p.fh) * p.fw;
        bool ok = volume(in[mIn.value]) == p.cv * cells && volume(in[mIn.cur]) == p.u * full
            && volume(in[mIn.prev]) == p.u * full && volume(in[mIn.mask]) == cells
            && volume(in[mIn.weights]) == static_cast<int64_t>(uncertaintyWeightCount(p)) && volume(out[0]) == cells
            && (!p.scaled || volume(in[mIn.factors]) == cells) && (!p.subtract || volume(in[mIn.last]) == p.cv * cells);
        return ok ? 0 : 1;
    }

    int32_t enqueue(PluginTensorDesc const*, PluginTensorDesc const*, void const* const* inputs, void* const* outputs,
        void* workspace, cudaStream_t stream) noexcept override
    {
        if (!mUsable) return 1;
        UncertaintyTensors t{};
        t.value = inputs[mIn.value];
        t.factors = mParams.scaled ? static_cast<float const*>(inputs[mIn.factors]) : nullptr;
        t.last = mParams.subtract ? inputs[mIn.last] : nullptr;
        t.cur = inputs[mIn.cur];
        t.prev = inputs[mIn.prev];
        t.mask = inputs[mIn.mask];
        t.weights = inputs[mIn.weights];
        t.out = outputs[0];
        return launched(kPluginName, uncertaintyEnqueue(mParams, t, workspace, stream));
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mCollection; }

private:
    UncertaintyParams mParams;
    Inputs mIn;
    bool mUsable;
    int64_t mWorkspace = static_cast<int64_t>(uncertaintyWorkspaceSize(mParams));
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};

class UncertaintyCreator final : public IPluginCreatorV3One
{
public:
    UncertaintyCreator()
    {
        for (IntField const& f : kIntFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase phase) noexcept override
    {
        if (fc == nullptr) return nullptr;
        UncertaintyParams params{};
        size_t found = 0;
        int64_t workspace = -1; // only engines carry it
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            PluginField const& field = fc->fields[i];
            if (field.name == nullptr) continue;
            if (std::strcmp(field.name, kWorkspaceField) == 0)
            {
                if (field.data != nullptr && field.type == PluginFieldType::kINT64 && field.length == 1)
                    workspace = *static_cast<int64_t const*>(field.data);
                continue;
            }
            for (IntField const& f : kIntFields)
                if (std::strcmp(field.name, f.name) == 0 && readInt(field, params.*f.member)) ++found;
        }
        if (found != sizeof(kIntFields) / sizeof(kIntFields[0])) return nullptr;
        params.scaled = params.scaled ? 1 : 0;
        params.subtract = params.subtract ? 1 : 0;
        params.outHalf = params.outHalf ? 1 : 0;
        if (char const* const why = uncertaintyUnsupported(params))
        {
            logError(why);
            return nullptr;
        }
        // As for MaeSparseRefine: an engine whose scratch memory was reserved for other kernels
        // gets a plugin in which every call fails.
        bool const usable = phase != TensorRTPhase::kRUNTIME
            || workspace == static_cast<int64_t>(uncertaintyWorkspaceSize(params));
        if (!usable)
            logError("MaeUncertainty: this engine was built with a different version of the plugin library and "
                     "cannot run; build the engines again");
        return new (std::nothrow) UncertaintyPlugin(params, usable);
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

IPluginCreatorInterface* uncertaintyCreator()
{
    static UncertaintyCreator creator;
    return &creator;
}
} // namespace mae
