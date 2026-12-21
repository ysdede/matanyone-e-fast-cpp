// TensorRT plugin "MaeTokenMap": a transformer's tokens, after an optional ReLU, as the feature
// map its convolutions read. See token_map_kernels.h.
#include "plugin_common.h"
#include "token_map_kernels.h"

#include <cstring>
#include <new>
#include <vector>

namespace mae
{
using namespace nvinfer1;

namespace
{
char const* const kPluginName = "MaeTokenMap";
char const* const kPluginVersion = "1";
char const* const kPluginNamespace = "";

struct IntField
{
    char const* name;
    int TokenMapParams::* member;
};

// Node attributes of the ONNX op, which are also the fields serialized into the engine.
IntField const kIntFields[] = {
    {"c", &TokenMapParams::c}, {"h", &TokenMapParams::h}, {"w", &TokenMapParams::w},
    {"half", &TokenMapParams::half}, {"relu", &TokenMapParams::relu},
};

class TokenMapPlugin final : public IPluginV3,
                             public IPluginV3OneCore,
                             public IPluginV3OneBuild,
                             public IPluginV3OneRuntime
{
public:
    explicit TokenMapPlugin(TokenMapParams const& params)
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

    IPluginV3* clone() noexcept override { return new (std::nothrow) TokenMapPlugin(mParams); }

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
        outputTypes[0] = floatType(mParams.half);
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const*, int32_t nbInputs, DimsExprs const*, int32_t, DimsExprs* outputDims,
        int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept override
    {
        if (nbOutputs != 1 || nbInputs != 1) return 1;
        int const dims[4] = {1, mParams.c, mParams.h, mParams.w};
        outputDims[0].nbDims = 4;
        for (int i = 0; i < 4; ++i) outputDims[0].d[i] = exprBuilder.constant(dims[i]);
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != 1 || nbOutputs != 1) return false;
        PluginTensorDesc const& d = inOut[pos].desc;
        if (pos == 0) return d.type == floatType(mParams.half) && d.format == TensorFormat::kLINEAR; // tokens
        return pos == 1 && convFormat(d, mParams.half);
    }

    // ---- runtime ----
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != 1 || nbOutputs != 1) return 1;
        int64_t const map = static_cast<int64_t>(mParams.c) * mParams.h * mParams.w;
        return volume(in[0]) == map && volume(out[0]) == map ? 0 : 1;
    }

    int32_t enqueue(PluginTensorDesc const*, PluginTensorDesc const* outputDesc, void const* const* inputs,
        void* const* outputs, void*, cudaStream_t stream) noexcept override
    {
        TokenMapParams const& p = mParams;
        return launched(kPluginName,
            tokenMapEnqueue(p, inputs[0], outputs[0], stridesOf(outputDesc[0], p.c, p.h, p.w), stream));
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mCollection; }

private:
    TokenMapParams mParams;
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};

class TokenMapCreator final : public IPluginCreatorV3One
{
public:
    TokenMapCreator()
    {
        for (IntField const& f : kIntFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override
    {
        if (fc == nullptr) return nullptr;
        TokenMapParams params{};
        size_t found = 0;
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            PluginField const& field = fc->fields[i];
            if (field.name == nullptr) continue;
            for (IntField const& f : kIntFields)
                if (std::strcmp(field.name, f.name) == 0 && readInt(field, params.*f.member)) ++found;
        }
        if (found != sizeof(kIntFields) / sizeof(kIntFields[0])) return nullptr;
        params.half = params.half ? 1 : 0;
        params.relu = params.relu ? 1 : 0;
        if (tokenMapUnsupported(params)) return nullptr;
        return new (std::nothrow) TokenMapPlugin(params);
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

IPluginCreatorInterface* tokenMapCreator()
{
    static TokenMapCreator creator;
    return &creator;
}
} // namespace mae
