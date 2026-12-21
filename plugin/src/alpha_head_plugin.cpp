// TensorRT plugin "MaeAlphaHead": the decoder's alpha head (ReLU, 3x3 convolution, clamp) with
// FP32 accumulation straight from the FP16 feature map, plus the pooled features of the sensory
// update. With the attribute `shortcut` it has two more inputs, the image's bytes and a
// half-resolution map, and adds the last block's shortcut to the features itself; with
// `encoder_input` on top of that it has a third output, the mask encoder's input. See
// alpha_head_kernels.h.
#include "alpha_head_kernels.h"
#include "plugin_common.h"

#include <cstring>
#include <new>
#include <vector>

namespace mae
{
using namespace nvinfer1;

namespace
{
char const* const kPluginName = "MaeAlphaHead";
char const* const kPluginVersion = "1";
char const* const kPluginNamespace = "";

struct IntField
{
    char const* name;
    int AlphaParams::* member;
};

// Node attributes of the ONNX op, which are also the fields serialized into the engine.
IntField const kIntFields[] = {
    {"c", &AlphaParams::c}, {"h", &AlphaParams::h}, {"w", &AlphaParams::w}, {"pool", &AlphaParams::pool},
    {"x_half", &AlphaParams::xHalf},
};
char const* const kBiasField = "bias";
char const* const kWeightField = "weight";
// Only present with the shortcut, as are the fields that place the image in the frame.
char const* const kShortcutField = "shortcut";
char const* const kShortWeightField = "short_weight";
char const* const kShortBiasField = "short_bias";
// Only present with the mask encoder's input as third output.
char const* const kEncoderField = "encoder_input";
char const* const kImageScaleField = "image_scale";
char const* const kImageBiasField = "image_bias";
// Only present with the matte's window averages as a further output.
char const* const kPooledMatteField = "pooled_matte";

class AlphaHeadPlugin final : public IPluginV3,
                              public IPluginV3OneCore,
                              public IPluginV3OneBuild,
                              public IPluginV3OneRuntime
{
public:
    explicit AlphaHeadPlugin(AlphaParams const& params)
        : mParams(params)
    {
        for (IntField const& f : kIntFields)
            mFields.emplace_back(f.name, &(mParams.*f.member), PluginFieldType::kINT32, 1);
        mFields.emplace_back(kBiasField, &mParams.bias, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back(kWeightField, mParams.weight, PluginFieldType::kFLOAT32, mParams.c * 9);
        if (mParams.shortcut)
        {
            mFields.emplace_back(kShortcutField, &mParams.shortcut, PluginFieldType::kINT32, 1);
            mFields.emplace_back(kShortWeightField, mParams.shortWeight, PluginFieldType::kFLOAT32, mParams.c * 3);
            mFields.emplace_back(kShortBiasField, mParams.shortBias, PluginFieldType::kFLOAT32, mParams.c);
            for (FrameField const& f : kFrameFields)
                mFields.emplace_back(f.name, &(mParams.frame.*f.member), PluginFieldType::kINT32, 1);
        }
        if (mParams.encoderInput)
        {
            mFields.emplace_back(kEncoderField, &mParams.encoderInput, PluginFieldType::kINT32, 1);
            if (mParams.encoderInput == 1) // the matte's blocks alone (2) hold nothing of the image
            {
                mFields.emplace_back(kImageScaleField, mParams.imageScale, PluginFieldType::kFLOAT32, 3);
                mFields.emplace_back(kImageBiasField, mParams.imageBias, PluginFieldType::kFLOAT32, 3);
            }
        }
        if (mParams.pooledMatte) mFields.emplace_back(kPooledMatteField, &mParams.pooledMatte, PluginFieldType::kINT32, 1);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    int32_t inputs() const noexcept { return mParams.shortcut ? 3 : 1; } // x[, image, half-resolution map]
    // alpha, pooled[, mask encoder's input][, pooled matte]
    int32_t outputs() const noexcept { return 2 + (mParams.encoderInput ? 1 : 0) + (mParams.pooledMatte ? 1 : 0); }
    int32_t encoderOutput() const noexcept { return mParams.encoderInput ? 2 : -1; }
    // Channels of the mask encoder's input: frame and matte in 2x2 blocks, or the matte's blocks alone.
    int32_t encoderChannels() const noexcept { return mParams.encoderInput == 2 ? 4 : 16; }
    int32_t matteOutput() const noexcept { return mParams.pooledMatte ? outputs() - 1 : -1; }

    // ---- IPluginV3 ----
    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override
    {
        if (type == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (type == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return static_cast<IPluginV3OneCore*>(this);
    }

    IPluginV3* clone() noexcept override { return new (std::nothrow) AlphaHeadPlugin(mParams); }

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
        if (nbOutputs != outputs() || nbInputs != inputs()) return 1;
        for (int32_t o = 0; o < nbOutputs; ++o)
            outputTypes[o] = o == encoderOutput() ? floatType(mParams.xHalf)
                : o == matteOutput() ? floatType(mParams.pooledMatte == 2) : DataType::kFLOAT;
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const*, int32_t nbInputs, DimsExprs const*, int32_t, DimsExprs* outputs,
        int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept override
    {
        if (nbOutputs != this->outputs() || nbInputs != inputs()) return 1;
        int const hp = mParams.h / mParams.pool, wp = mParams.w / mParams.pool;
        for (int o = 0; o < nbOutputs; ++o)
        {
            int const alpha[4] = {1, 1, mParams.h, mParams.w}, pooled[4] = {1, mParams.c + 1, hp, wp};
            int const encoder[4] = {1, encoderChannels(), mParams.h / 2, mParams.w / 2}, matte[4] = {1, 1, hp, wp};
            int const* dims = o == 0 ? alpha : o == 1 ? pooled : o == encoderOutput() ? encoder : matte;
            outputs[o].nbDims = 4;
            for (int i = 0; i < 4; ++i) outputs[o].d[i] = exprBuilder.constant(dims[i]);
        }
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != inputs() || nbOutputs != outputs() || pos < 0 || pos >= nbInputs + nbOutputs) return false;
        PluginTensorDesc const& desc = inOut[pos].desc;
        if (pos >= nbInputs && pos - nbInputs != encoderOutput())
            return desc.format == TensorFormat::kLINEAR
                && desc.type == (pos - nbInputs == matteOutput() ? floatType(mParams.pooledMatte == 2) : DataType::kFLOAT);
        if (pos == 1 && mParams.shortcut) return bytesFormat(desc); // the image
        // The feature maps as their producers store them, and the mask encoder's input as its reader takes it.
        return convFormat(desc, mParams.xHalf);
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override
    {
        return 0;
    }

    // ---- runtime ----
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const*, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != inputs() || nbOutputs != outputs()) return 1;
        int64_t const pixels = static_cast<int64_t>(mParams.h) * mParams.w;
        if (volume(in[0]) != mParams.c * pixels) return 1;
        if (mParams.shortcut && (volume(in[1]) != frameWords(mParams.frame) || volume(in[2]) != mParams.c * (pixels / 4)))
            return 1;
        return 0;
    }

    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc, void const* const* inputs,
        void* const* outputs, void*, cudaStream_t stream) noexcept override
    {
        AlphaParams const& p = mParams;
        AlphaTensors t{};
        t.x = inputs[0];
        t.xStrides = stridesOf(inputDesc[0], p.c, p.h, p.w);
        if (p.shortcut)
        {
            t.image = inputs[1];
            t.g = inputs[2];
            t.gStrides = stridesOf(inputDesc[2], p.c, p.h / 2, p.w / 2);
        }
        if (p.encoderInput)
        {
            t.encoderInput = outputs[encoderOutput()];
            t.encoderInputStrides = stridesOf(outputDesc[encoderOutput()], encoderChannels(), p.h / 2, p.w / 2);
        }
        if (p.pooledMatte) t.pooledMatte = outputs[matteOutput()];
        return launched(kPluginName,
            alphaEnqueue(p, t, static_cast<float*>(outputs[0]), static_cast<float*>(outputs[1]), stream));
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mCollection; }

private:
    AlphaParams mParams;
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};

class AlphaHeadCreator final : public IPluginCreatorV3One
{
public:
    AlphaHeadCreator()
    {
        for (IntField const& f : kIntFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back(kBiasField, nullptr, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back(kWeightField, nullptr, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back(kShortcutField, nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back(kShortWeightField, nullptr, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back(kShortBiasField, nullptr, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back(kEncoderField, nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back(kPooledMatteField, nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back(kImageScaleField, nullptr, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back(kImageBiasField, nullptr, PluginFieldType::kFLOAT32, 1);
        for (FrameField const& f : kFrameFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override
    {
        if (fc == nullptr) return nullptr;
        AlphaParams params{};
        size_t found = 0, foundFrame = 0;
        bool haveBias = false;
        PluginField const* weight = nullptr;
        PluginField const* shortWeight = nullptr;
        PluginField const* shortBias = nullptr;
        PluginField const* imageScale = nullptr;
        PluginField const* imageBias = nullptr;
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            PluginField const& field = fc->fields[i];
            if (field.name == nullptr) continue;
            if (std::strcmp(field.name, kBiasField) == 0)
                haveBias = readFloat(field, params.bias);
            else if (std::strcmp(field.name, kWeightField) == 0)
                weight = &field;
            else if (std::strcmp(field.name, kShortcutField) == 0)
                readInt(field, params.shortcut);
            else if (std::strcmp(field.name, kShortWeightField) == 0)
                shortWeight = &field;
            else if (std::strcmp(field.name, kShortBiasField) == 0)
                shortBias = &field;
            else if (std::strcmp(field.name, kEncoderField) == 0)
                readInt(field, params.encoderInput);
            else if (std::strcmp(field.name, kPooledMatteField) == 0)
                readInt(field, params.pooledMatte);
            else if (std::strcmp(field.name, kImageScaleField) == 0)
                imageScale = &field;
            else if (std::strcmp(field.name, kImageBiasField) == 0)
                imageBias = &field;
            else if (!readFrameField(field, params.frame, foundFrame))
                for (IntField const& f : kIntFields)
                    if (std::strcmp(field.name, f.name) == 0 && readInt(field, params.*f.member)) ++found;
        }
        if (!haveBias || weight == nullptr || found != sizeof(kIntFields) / sizeof(kIntFields[0])) return nullptr;
        params.shortcut = params.shortcut ? 1 : 0;
        params.encoderInput = params.encoderInput == 2 ? 2 : params.encoderInput ? 1 : 0;
        params.pooledMatte = params.pooledMatte == 2 ? 2 : params.pooledMatte ? 1 : 0;
        if (params.shortcut && foundFrame != kNbFrameFields) return nullptr;
        if (alphaUnsupported(params) || weight->length != params.c * 9) return nullptr;
        for (int32_t i = 0; i < params.c * 9; ++i)
            if (!readFloat(*weight, params.weight[i], i)) return nullptr;
        if (params.shortcut)
        {
            if (shortWeight == nullptr || shortBias == nullptr || shortWeight->length != params.c * 3
                || shortBias->length != params.c)
                return nullptr;
            for (int32_t i = 0; i < params.c * 3; ++i)
                if (!readFloat(*shortWeight, params.shortWeight[i], i)) return nullptr;
            for (int32_t i = 0; i < params.c; ++i)
                if (!readFloat(*shortBias, params.shortBias[i], i)) return nullptr;
        }
        if (params.encoderInput == 1)
        {
            if (imageScale == nullptr || imageBias == nullptr || imageScale->length != 3 || imageBias->length != 3)
                return nullptr;
            for (int32_t i = 0; i < 3; ++i)
                if (!readFloat(*imageScale, params.imageScale[i], i) || !readFloat(*imageBias, params.imageBias[i], i))
                    return nullptr;
        }
        return new (std::nothrow) AlphaHeadPlugin(params);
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

IPluginCreatorInterface* alphaHeadCreator()
{
    static AlphaHeadCreator creator;
    return &creator;
}
} // namespace mae
