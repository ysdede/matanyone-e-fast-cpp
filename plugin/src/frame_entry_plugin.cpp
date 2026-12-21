// TensorRT plugin "MaeFrameEntry": the frame's bytes -> the normalised frame in 2x2 blocks, in
// the layout of the convolution that reads it. See frame_entry_kernels.h.
#include "frame_entry_kernels.h"
#include "plugin_common.h"

#include <cstring>
#include <new>
#include <vector>

namespace mae
{
using namespace nvinfer1;

namespace
{
char const* const kPluginName = "MaeFrameEntry";
char const* const kPluginVersion = "1";
char const* const kPluginNamespace = "";

struct IntField
{
    char const* name;
    int FrameEntryParams::* member;
};

// Node attributes of the ONNX op, which are also the fields serialized into the engine (together
// with those of `kFrameFields`).
IntField const kIntFields[] = {{"h", &FrameEntryParams::h}, {"w", &FrameEntryParams::w}, {"half", &FrameEntryParams::half}};
char const* const kScaleField = "scale";
char const* const kBiasField = "bias";

class FrameEntryPlugin final : public IPluginV3,
                               public IPluginV3OneCore,
                               public IPluginV3OneBuild,
                               public IPluginV3OneRuntime
{
public:
    explicit FrameEntryPlugin(FrameEntryParams const& params)
        : mParams(params)
    {
        for (IntField const& f : kIntFields)
            mFields.emplace_back(f.name, &(mParams.*f.member), PluginFieldType::kINT32, 1);
        for (FrameField const& f : kFrameFields)
            mFields.emplace_back(f.name, &(mParams.frame.*f.member), PluginFieldType::kINT32, 1);
        mFields.emplace_back(kScaleField, mParams.scale, PluginFieldType::kFLOAT32, 3);
        mFields.emplace_back(kBiasField, mParams.bias, PluginFieldType::kFLOAT32, 3);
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

    IPluginV3* clone() noexcept override { return new (std::nothrow) FrameEntryPlugin(mParams); }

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

    int32_t getOutputShapes(DimsExprs const*, int32_t nbInputs, DimsExprs const*, int32_t, DimsExprs* outputs,
        int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept override
    {
        if (nbOutputs != 1 || nbInputs != 1) return 1;
        int const dims[4] = {1, 12, mParams.h / 2, mParams.w / 2};
        outputs[0].nbDims = 4;
        for (int i = 0; i < 4; ++i) outputs[0].d[i] = exprBuilder.constant(dims[i]);
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != 1 || nbOutputs != 1 || pos < 0 || pos > 1) return false;
        // The image as bytes; the blocks as the convolution that reads them takes them.
        return pos == 0 ? bytesFormat(inOut[pos].desc) : featureFormat(inOut[pos].desc, mParams.half);
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override
    {
        return 0;
    }

    // ---- runtime ----
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != 1 || nbOutputs != 1) return 1;
        if (volume(in[0]) != frameWords(mParams.frame)) return 1;
        return volume(out[0]) == 3LL * mParams.h * mParams.w ? 0 : 1;
    }

    int32_t enqueue(PluginTensorDesc const*, PluginTensorDesc const* outputDesc, void const* const* inputs,
        void* const* outputs, void*, cudaStream_t stream) noexcept override
    {
        FrameEntryParams const& p = mParams;
        return launched(kPluginName,
            frameEntryEnqueue(p, inputs[0], outputs[0], stridesOf(outputDesc[0], 12, p.h / 2, p.w / 2), stream));
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mCollection; }

private:
    FrameEntryParams mParams;
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};

class FrameEntryCreator final : public IPluginCreatorV3One
{
public:
    FrameEntryCreator()
    {
        for (IntField const& f : kIntFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        for (FrameField const& f : kFrameFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back(kScaleField, nullptr, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back(kBiasField, nullptr, PluginFieldType::kFLOAT32, 1);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override
    {
        if (fc == nullptr) return nullptr;
        FrameEntryParams params{};
        size_t found = 0, foundFrame = 0;
        PluginField const* scale = nullptr;
        PluginField const* bias = nullptr;
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            PluginField const& field = fc->fields[i];
            if (field.name == nullptr) continue;
            if (std::strcmp(field.name, kScaleField) == 0)
                scale = &field;
            else if (std::strcmp(field.name, kBiasField) == 0)
                bias = &field;
            else if (!readFrameField(field, params.frame, foundFrame))
                for (IntField const& f : kIntFields)
                    if (std::strcmp(field.name, f.name) == 0 && readInt(field, params.*f.member)) ++found;
        }
        if (found != sizeof(kIntFields) / sizeof(kIntFields[0]) || foundFrame != kNbFrameFields) return nullptr;
        if (scale == nullptr || bias == nullptr || scale->length != 3 || bias->length != 3) return nullptr;
        for (int32_t i = 0; i < 3; ++i)
            if (!readFloat(*scale, params.scale[i], i) || !readFloat(*bias, params.bias[i], i)) return nullptr;
        params.half = params.half ? 1 : 0;
        if (frameEntryUnsupported(params)) return nullptr;
        return new (std::nothrow) FrameEntryPlugin(params);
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

IPluginCreatorInterface* frameEntryCreator()
{
    static FrameEntryCreator creator;
    return &creator;
}
} // namespace mae
