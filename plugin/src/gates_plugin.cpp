// TensorRT plugin "MaeGates": the arithmetic of a recurrent update of the sensory memory as one
// layer, with the result in FP32 and in FP16. See gates_kernels.h.
#include "gates_kernels.h"
#include "plugin_common.h"

#include <cstring>
#include <new>
#include <vector>

namespace mae
{
using namespace nvinfer1;

namespace
{
char const* const kPluginName = "MaeGates";
char const* const kPluginVersion = "1";
char const* const kPluginNamespace = "";

struct IntField
{
    char const* name;
    int GatesParams::* member;
};

// Node attributes of the ONNX op, which are also the fields serialized into the engine.
IntField const kIntFields[] = {
    {"c", &GatesParams::c}, {"h", &GatesParams::h}, {"w", &GatesParams::w}, {"values_half", &GatesParams::valuesHalf},
};

enum Input { kValues, kState, kNumInputs };
enum Output { kOut, kOutHalf, kNumOutputs };

class GatesPlugin final : public IPluginV3,
                          public IPluginV3OneCore,
                          public IPluginV3OneBuild,
                          public IPluginV3OneRuntime
{
public:
    explicit GatesPlugin(GatesParams const& params)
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

    IPluginV3* clone() noexcept override { return new (std::nothrow) GatesPlugin(mParams); }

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
        outputTypes[kOut] = DataType::kFLOAT;
        outputTypes[kOutHalf] = DataType::kHALF;
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const*, int32_t nbInputs, DimsExprs const*, int32_t, DimsExprs* outputs,
        int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept override
    {
        if (nbOutputs != kNumOutputs || nbInputs != kNumInputs) return 1;
        int const dims[4] = {1, mParams.c, mParams.h, mParams.w};
        for (int o = 0; o < kNumOutputs; ++o)
        {
            outputs[o].nbDims = 4;
            for (int i = 0; i < 4; ++i) outputs[o].d[i] = exprBuilder.constant(dims[i]);
        }
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != kNumInputs || nbOutputs != kNumOutputs || pos < 0 || pos >= kNumInputs + kNumOutputs) return false;
        PluginTensorDesc const& desc = inOut[pos].desc;
        if (pos == kValues) return convFormat(desc, mParams.valuesHalf);
        if (pos == kNumInputs + kOutHalf) return convFormat(desc, 1);
        return desc.type == DataType::kFLOAT && desc.format == TensorFormat::kLINEAR; // the memory, in and out
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override
    {
        return 0;
    }

    // ---- runtime ----
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != kNumInputs || nbOutputs != kNumOutputs) return 1;
        int64_t const state = static_cast<int64_t>(mParams.c) * mParams.h * mParams.w;
        bool ok = volume(in[kValues]) == 3 * state && volume(in[kState]) == state && volume(out[kOut]) == state
            && volume(out[kOutHalf]) == state;
        return ok ? 0 : 1;
    }

    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc, void const* const* inputs,
        void* const* outputs, void*, cudaStream_t stream) noexcept override
    {
        GatesParams const& p = mParams;
        return launched(kPluginName, gatesEnqueue(p, inputs[kValues], stridesOf(inputDesc[kValues], 3 * p.c, p.h, p.w),
            static_cast<float const*>(inputs[kState]), static_cast<float*>(outputs[kOut]), outputs[kOutHalf],
            stridesOf(outputDesc[kOutHalf], p.c, p.h, p.w), stream));
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mCollection; }

private:
    GatesParams mParams;
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};

class GatesCreator final : public IPluginCreatorV3One
{
public:
    GatesCreator()
    {
        for (IntField const& f : kIntFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override
    {
        if (fc == nullptr) return nullptr;
        GatesParams params{};
        size_t found = 0;
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            PluginField const& field = fc->fields[i];
            if (field.name == nullptr) continue;
            for (IntField const& f : kIntFields)
                if (std::strcmp(field.name, f.name) == 0 && readInt(field, params.*f.member)) ++found;
        }
        if (found != sizeof(kIntFields) / sizeof(kIntFields[0])) return nullptr;
        params.valuesHalf = params.valuesHalf ? 1 : 0;
        if (gatesUnsupported(params)) return nullptr;
        return new (std::nothrow) GatesPlugin(params);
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

IPluginCreatorInterface* gatesCreator()
{
    static GatesCreator creator;
    return &creator;
}
} // namespace mae
