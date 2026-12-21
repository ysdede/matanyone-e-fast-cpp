// TensorRT plugin "MaeTokenLogits": a linear layer with one output on relu(tokens), summed in
// FP32. See token_logits_kernels.h.
#include "token_logits_kernels.h"
#include "plugin_common.h"

#include <cstring>
#include <new>
#include <vector>

namespace mae
{
using namespace nvinfer1;

namespace
{
char const* const kPluginName = "MaeTokenLogits";
char const* const kPluginVersion = "1";
char const* const kPluginNamespace = "";

struct IntField
{
    char const* name;
    int TokenLogitsParams::* member;
};

// Node attributes of the ONNX op, which are also the fields serialized into the engine.
IntField const kIntFields[] = {
    {"n", &TokenLogitsParams::n}, {"c", &TokenLogitsParams::c}, {"half", &TokenLogitsParams::half},
};
char const* const kWeightField = "weight"; // one number per channel
char const* const kBiasField = "bias";

class TokenLogitsPlugin final : public IPluginV3,
                                public IPluginV3OneCore,
                                public IPluginV3OneBuild,
                                public IPluginV3OneRuntime
{
public:
    explicit TokenLogitsPlugin(TokenLogitsParams const& params)
        : mParams(params)
    {
        for (IntField const& f : kIntFields)
            mFields.emplace_back(f.name, &(mParams.*f.member), PluginFieldType::kINT32, 1);
        mFields.emplace_back(kWeightField, mParams.weight, PluginFieldType::kFLOAT32, mParams.c);
        mFields.emplace_back(kBiasField, &mParams.bias, PluginFieldType::kFLOAT32, 1);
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

    IPluginV3* clone() noexcept override { return new (std::nothrow) TokenLogitsPlugin(mParams); }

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
        if (nbOutputs != 1 || nbInputs != 1) return 1;
        outputTypes[0] = DataType::kFLOAT;
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const*, int32_t nbInputs, DimsExprs const*, int32_t, DimsExprs* outputs,
        int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept override
    {
        if (nbOutputs != 1 || nbInputs != 1) return 1;
        int const dims[3] = {1, 1, mParams.n};
        outputs[0].nbDims = 3;
        for (int i = 0; i < 3; ++i) outputs[0].d[i] = exprBuilder.constant(dims[i]);
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != 1 || nbOutputs != 1 || pos < 0 || pos > 1) return false;
        PluginTensorDesc const& desc = inOut[pos].desc;
        if (desc.format != TensorFormat::kLINEAR) return false;
        return desc.type == (pos == 0 ? floatType(mParams.half) : DataType::kFLOAT);
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override
    {
        return 0;
    }

    // ---- runtime ----
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != 1 || nbOutputs != 1) return 1;
        bool const ok = volume(in[0]) == static_cast<int64_t>(mParams.n) * mParams.c && volume(out[0]) == mParams.n;
        return ok ? 0 : 1;
    }

    int32_t enqueue(PluginTensorDesc const*, PluginTensorDesc const*, void const* const* inputs, void* const* outputs,
        void*, cudaStream_t stream) noexcept override
    {
        return launched(kPluginName, tokenLogitsEnqueue(mParams, inputs[0], static_cast<float*>(outputs[0]), stream));
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mCollection; }

private:
    TokenLogitsParams mParams;
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};

class TokenLogitsCreator final : public IPluginCreatorV3One
{
public:
    TokenLogitsCreator()
    {
        for (IntField const& f : kIntFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back(kWeightField, nullptr, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back(kBiasField, nullptr, PluginFieldType::kFLOAT32, 1);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override
    {
        if (fc == nullptr) return nullptr;
        TokenLogitsParams params{};
        size_t found = 0;
        PluginField const* weight = nullptr;
        PluginField const* bias = nullptr;
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            PluginField const& field = fc->fields[i];
            if (field.name == nullptr) continue;
            if (std::strcmp(field.name, kWeightField) == 0)
                weight = &field;
            else if (std::strcmp(field.name, kBiasField) == 0)
                bias = &field;
            else
                for (IntField const& f : kIntFields)
                    if (std::strcmp(field.name, f.name) == 0 && readInt(field, params.*f.member)) ++found;
        }
        if (weight == nullptr || bias == nullptr || found != sizeof(kIntFields) / sizeof(kIntFields[0])) return nullptr;
        params.half = params.half ? 1 : 0;
        if (tokenLogitsUnsupported(params) || weight->length != params.c || !readFloat(*bias, params.bias, 0)) return nullptr;
        for (int32_t i = 0; i < params.c; ++i)
            if (!readFloat(*weight, params.weight[i], i)) return nullptr;
        return new (std::nothrow) TokenLogitsPlugin(params);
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

IPluginCreatorInterface* tokenLogitsCreator()
{
    static TokenLogitsCreator creator;
    return &creator;
}
} // namespace mae
