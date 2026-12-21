// TensorRT plugin "MaeBlend": out = base + delta * weight as one layer, the last step of the
// memory readout. See blend_kernels.h.
#include "blend_kernels.h"
#include "plugin_common.h"

#include <cstring>
#include <new>
#include <vector>

namespace mae
{
using namespace nvinfer1;

namespace
{
char const* const kPluginName = "MaeBlend";
char const* const kPluginVersion = "1";
char const* const kPluginNamespace = "";

struct IntField
{
    char const* name;
    int BlendParams::* member;
};

// Node attributes of the ONNX op, which are also the fields serialized into the engine.
IntField const kIntFields[] = {
    {"c", &BlendParams::c}, {"h", &BlendParams::h}, {"w", &BlendParams::w},
    {"base_half", &BlendParams::baseHalf}, {"out_half", &BlendParams::outHalf},
    {"delta_half", &BlendParams::deltaHalf}, {"weight_half", &BlendParams::weightHalf},
    {"base_packed", &BlendParams::basePacked}, {"out_packed", &BlendParams::outPacked},
};

enum Input { kBase, kDelta, kWeight, kNumInputs };

class BlendPlugin final : public IPluginV3,
                          public IPluginV3OneCore,
                          public IPluginV3OneBuild,
                          public IPluginV3OneRuntime
{
public:
    explicit BlendPlugin(BlendParams const& params)
        : mParams(params)
    {
        for (IntField const& f : kIntFields)
            mFields.emplace_back(f.name, &(mParams.*f.member), PluginFieldType::kINT32, 1);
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

    IPluginV3* clone() noexcept override { return new (std::nothrow) BlendPlugin(mParams); }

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
        if (nbOutputs != 1 || nbInputs != kNumInputs) return 1;
        outputTypes[0] = floatType(mParams.outHalf);
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const*, int32_t nbInputs, DimsExprs const*, int32_t, DimsExprs* outputs,
        int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept override
    {
        if (nbOutputs != 1 || nbInputs != kNumInputs) return 1;
        int const dims[4] = {1, mParams.c, mParams.h, mParams.w};
        outputs[0].nbDims = 4;
        for (int i = 0; i < 4; ++i) outputs[0].d[i] = exprBuilder.constant(dims[i]);
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != kNumInputs || nbOutputs != 1 || pos < 0 || pos > kNumInputs) return false;
        // The layouts are the node's, not TensorRT's choice (see `convFormat` in plugin_common.h).
        PluginTensorDesc const& desc = inOut[pos].desc;
        auto is = [&desc](int half, int packed) {
            return desc.type == floatType(half) && desc.format == (packed ? TensorFormat::kHWC8 : TensorFormat::kLINEAR);
        };
        if (pos == kBase) return is(mParams.baseHalf, mParams.basePacked);
        if (pos == kDelta) return is(mParams.deltaHalf, 0);
        if (pos == kWeight) return is(mParams.weightHalf, 0);
        return is(mParams.outHalf, mParams.outPacked);
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override
    {
        return 0;
    }

    // ---- runtime ----
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != kNumInputs || nbOutputs != 1) return 1;
        int64_t const pixels = static_cast<int64_t>(mParams.h) * mParams.w;
        bool ok = volume(in[kBase]) == mParams.c * pixels && volume(in[kDelta]) == mParams.c * pixels
            && volume(in[kWeight]) == pixels && volume(out[0]) == mParams.c * pixels;
        return ok ? 0 : 1;
    }

    int32_t enqueue(PluginTensorDesc const*, PluginTensorDesc const*, void const* const* inputs, void* const* outputs,
        void*, cudaStream_t stream) noexcept override
    {
        return launched(kPluginName,
            blendEnqueue(mParams, inputs[kBase], inputs[kDelta], inputs[kWeight], outputs[0], stream));
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mCollection; }

private:
    BlendParams mParams;
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};

class BlendCreator final : public IPluginCreatorV3One
{
public:
    BlendCreator()
    {
        for (IntField const& f : kIntFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override
    {
        if (fc == nullptr) return nullptr;
        BlendParams params{};
        size_t found = 0;
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            PluginField const& field = fc->fields[i];
            if (field.name == nullptr) continue;
            for (IntField const& f : kIntFields)
                if (std::strcmp(field.name, f.name) == 0 && readInt(field, params.*f.member)) ++found;
        }
        if (found != sizeof(kIntFields) / sizeof(kIntFields[0])) return nullptr;
        params.baseHalf = params.baseHalf ? 1 : 0;
        params.outHalf = params.outHalf ? 1 : 0;
        params.deltaHalf = params.deltaHalf ? 1 : 0;
        params.weightHalf = params.weightHalf ? 1 : 0;
        params.basePacked = params.basePacked ? 1 : 0;
        params.outPacked = params.outPacked ? 1 : 0;
        if (blendUnsupported(params)) return nullptr;
        return new (std::nothrow) BlendPlugin(params);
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

IPluginCreatorInterface* blendCreator()
{
    static BlendCreator creator;
    return &creator;
}
} // namespace mae
