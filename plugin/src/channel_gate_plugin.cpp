// TensorRT plugin "MaeChannelGate": the channel attention and shortcut at the end of a residual
// block as one layer. See channel_gate_kernels.h.
#include "channel_gate_kernels.h"
#include "plugin_common.h"

#include <cstring>
#include <new>
#include <vector>

namespace mae
{
using namespace nvinfer1;

namespace
{
char const* const kPluginName = "MaeChannelGate";
char const* const kPluginVersion = "1";
char const* const kPluginNamespace = "";

struct IntField
{
    char const* name;
    int ChannelGateParams::* member;
};

// Node attributes of the ONNX op, which are also the fields serialized into the engine.
IntField const kIntFields[] = {
    {"c", &ChannelGateParams::c}, {"h", &ChannelGateParams::h}, {"w", &ChannelGateParams::w},
    {"half", &ChannelGateParams::half}, {"relu", &ChannelGateParams::relu},
    {"r_tokens", &ChannelGateParams::rTokens}, {"out_tokens", &ChannelGateParams::outTokens},
};
char const* const kWeightField = "weight"; // the taps of the convolution over the channels
// Only present with the prediction as a further output.
char const* const kPredWeightField = "pred_weight";
char const* const kPredBiasField = "pred_bias";

enum Input { kX, kR, kNumInputs };

class ChannelGatePlugin final : public IPluginV3,
                                public IPluginV3OneCore,
                                public IPluginV3OneBuild,
                                public IPluginV3OneRuntime
{
public:
    explicit ChannelGatePlugin(ChannelGateParams const& params)
        : mParams(params)
    {
        for (IntField const& f : kIntFields)
            mFields.emplace_back(f.name, &(mParams.*f.member), PluginFieldType::kINT32, 1);
        mFields.emplace_back(kWeightField, mParams.weight, PluginFieldType::kFLOAT32, mParams.taps);
        if (mParams.pred)
        {
            mFields.emplace_back(kPredWeightField, mParams.predWeight, PluginFieldType::kFLOAT32, mParams.c);
            mFields.emplace_back(kPredBiasField, &mParams.predBias, PluginFieldType::kFLOAT32, 1);
        }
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

    IPluginV3* clone() noexcept override { return new (std::nothrow) ChannelGatePlugin(mParams); }

    // ---- core ----
    AsciiChar const* getPluginName() const noexcept override { return kPluginName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kPluginVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kPluginNamespace; }

    // ---- build ----
    int32_t getNbOutputs() const noexcept override { return outputs(); }

    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override
    {
        return 0;
    }

    int32_t getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs, DataType const*, int32_t nbInputs) const noexcept override
    {
        if (nbOutputs != outputs() || nbInputs != kNumInputs) return 1;
        for (int32_t o = 0; o < nbOutputs; ++o) outputTypes[o] = o == predOutput() ? DataType::kFLOAT : floatType(mParams.half);
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const*, int32_t nbInputs, DimsExprs const*, int32_t, DimsExprs* outputDims,
        int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept override
    {
        if (nbOutputs != outputs() || nbInputs != kNumInputs) return 1;
        int const map[4] = {1, mParams.c, mParams.h, mParams.w};
        int const tokens[3] = {1, mParams.h * mParams.w, mParams.c};
        int const logits[3] = {1, 1, mParams.h * mParams.w};
        for (int32_t o = 0; o < nbOutputs; ++o)
        {
            bool const pred = o == predOutput();
            outputDims[o].nbDims = pred || mParams.outTokens ? 3 : 4;
            for (int i = 0; i < outputDims[o].nbDims; ++i)
                outputDims[o].d[i] = exprBuilder.constant(pred ? logits[i] : mParams.outTokens ? tokens[i] : map[i]);
        }
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != kNumInputs || nbOutputs != outputs() || pos < 0 || pos >= kNumInputs + nbOutputs) return false;
        PluginTensorDesc const& d = inOut[pos].desc;
        if (mParams.pred && pos - kNumInputs == predOutput()) return d.type == DataType::kFLOAT && d.format == TensorFormat::kLINEAR;
        if (isTokens(pos)) return d.type == floatType(mParams.half) && d.format == TensorFormat::kLINEAR;
        return convFormat(d, mParams.half); // a map, as the convolutions around it keep it
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override
    {
        return channelGateWorkspace(mParams);
    }

    // ---- runtime ----
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != kNumInputs || nbOutputs != outputs()) return 1;
        int64_t const map = static_cast<int64_t>(mParams.c) * mParams.h * mParams.w;
        bool ok = volume(in[kX]) == map && volume(in[kR]) == map;
        for (int32_t o = 0; o < nbOutputs; ++o)
            ok = ok && volume(out[o]) == (o == predOutput() ? static_cast<int64_t>(mParams.h) * mParams.w : map);
        return ok ? 0 : 1;
    }

    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc, void const* const* inputs,
        void* const* outputTensors, void* workspace, cudaStream_t stream) noexcept override
    {
        ChannelGateParams const& p = mParams;
        auto strides = [&p](PluginTensorDesc const& d, bool tokens) {
            return tokens ? Strides{static_cast<size_t>(p.c), 1} : stridesOf(d, p.c, p.h, p.w);
        };
        bool const rt = p.rTokens != 0, ot = p.outTokens != 0;
        return launched(kPluginName, channelGateEnqueue(p, inputs[kX], strides(inputDesc[kX], false), inputs[kR],
            strides(inputDesc[kR], rt), outputTensors[0], strides(outputDesc[0], ot), p.relu ? outputTensors[1] : nullptr,
            p.relu ? strides(outputDesc[1], ot) : Strides{0, 0},
            p.pred ? static_cast<float*>(outputTensors[predOutput()]) : nullptr, workspace, stream));
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mCollection; }

private:
    int32_t outputs() const { return 1 + (mParams.relu ? 1 : 0) + (mParams.pred ? 1 : 0); } // out[, relu(out)][, prediction]
    int32_t predOutput() const { return mParams.pred ? outputs() - 1 : -1; }
    bool isTokens(int32_t pos) const { return pos == kR ? mParams.rTokens != 0 : pos >= kNumInputs && mParams.outTokens != 0; }

    ChannelGateParams mParams;
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};

class ChannelGateCreator final : public IPluginCreatorV3One
{
public:
    ChannelGateCreator()
    {
        for (IntField const& f : kIntFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back(kWeightField, nullptr, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back(kPredWeightField, nullptr, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back(kPredBiasField, nullptr, PluginFieldType::kFLOAT32, 1);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override
    {
        if (fc == nullptr) return nullptr;
        ChannelGateParams params{};
        size_t found = 0;
        PluginField const* weight = nullptr;
        PluginField const* predWeight = nullptr;
        PluginField const* predBias = nullptr;
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            PluginField const& field = fc->fields[i];
            if (field.name == nullptr) continue;
            if (std::strcmp(field.name, kWeightField) == 0)
                weight = &field;
            else if (std::strcmp(field.name, kPredWeightField) == 0)
                predWeight = &field;
            else if (std::strcmp(field.name, kPredBiasField) == 0)
                predBias = &field;
            else
                for (IntField const& f : kIntFields)
                    if (std::strcmp(field.name, f.name) == 0 && readInt(field, params.*f.member)) ++found;
        }
        if (weight == nullptr || found != sizeof(kIntFields) / sizeof(kIntFields[0])) return nullptr;
        if (weight->length < 1 || weight->length > kGateMaxTaps) return nullptr;
        params.half = params.half ? 1 : 0;
        params.relu = params.relu ? 1 : 0;
        params.rTokens = params.rTokens ? 1 : 0;
        params.outTokens = params.outTokens ? 1 : 0;
        params.taps = weight->length;
        for (int32_t i = 0; i < params.taps; ++i)
            if (!readFloat(*weight, params.weight[i], i)) return nullptr;
        if ((predWeight == nullptr) != (predBias == nullptr)) return nullptr;
        params.pred = predWeight != nullptr ? 1 : 0;
        if (channelGateUnsupported(params)) return nullptr;
        if (params.pred)
        {
            if (predWeight->length != params.c || !readFloat(*predBias, params.predBias, 0)) return nullptr;
            for (int32_t i = 0; i < params.c; ++i)
                if (!readFloat(*predWeight, params.predWeight[i], i)) return nullptr;
        }
        return new (std::nothrow) ChannelGatePlugin(params);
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

IPluginCreatorInterface* channelGateCreator()
{
    static ChannelGateCreator creator;
    return &creator;
}
} // namespace mae
