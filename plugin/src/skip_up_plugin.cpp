// TensorRT plugin "MaeSkipUp": relu(skip + upsample2(g)) as one layer, the input of a decoder
// block. With the fields `weight` and `bias` the skip is a 1x1 convolution of the frame, whose
// image the first input then holds as bytes; without them it is the first input itself. With
// the field `pool` there is a second output, `g` averaged over windows of that size; with the
// field `linear` there is no activation. See skip_up_kernels.h.
#include "plugin_common.h"
#include "skip_up_kernels.h"

#include <cstring>
#include <new>
#include <vector>

namespace mae
{
using namespace nvinfer1;

namespace
{
char const* const kPluginName = "MaeSkipUp";
char const* const kPluginVersion = "1";
char const* const kPluginNamespace = "";

struct IntField
{
    char const* name;
    int SkipUpParams::* member;
};

// Node attributes of the ONNX op, which are also the fields serialized into the engine.
IntField const kIntFields[] = {
    {"c", &SkipUpParams::c}, {"h", &SkipUpParams::h}, {"w", &SkipUpParams::w}, {"half", &SkipUpParams::half},
};
char const* const kWeightField = "weight";
char const* const kBiasField = "bias";
char const* const kPoolField = "pool"; // only present with the second output
char const* const kLinearField = "linear"; // only present without the activation

class SkipUpPlugin final : public IPluginV3,
                           public IPluginV3OneCore,
                           public IPluginV3OneBuild,
                           public IPluginV3OneRuntime
{
public:
    explicit SkipUpPlugin(SkipUpParams const& params)
        : mParams(params)
    {
        for (IntField const& f : kIntFields)
            mFields.emplace_back(f.name, &(mParams.*f.member), PluginFieldType::kINT32, 1);
        if (mParams.conv)
        {
            mFields.emplace_back(kWeightField, mParams.weight, PluginFieldType::kFLOAT32, mParams.c * 3);
            mFields.emplace_back(kBiasField, mParams.bias, PluginFieldType::kFLOAT32, mParams.c);
            for (FrameField const& f : kFrameFields)
                mFields.emplace_back(f.name, &(mParams.frame.*f.member), PluginFieldType::kINT32, 1);
        }
        if (mParams.pool) mFields.emplace_back(kPoolField, &mParams.pool, PluginFieldType::kINT32, 1);
        if (mParams.linear) mFields.emplace_back(kLinearField, &mParams.linear, PluginFieldType::kINT32, 1);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    int32_t outputs() const noexcept { return mParams.pool ? 2 : 1; } // the block's input[, the averages of g]

    // ---- IPluginV3 ----
    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override
    {
        if (type == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (type == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return static_cast<IPluginV3OneCore*>(this);
    }

    IPluginV3* clone() noexcept override { return new (std::nothrow) SkipUpPlugin(mParams); }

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
        if (nbOutputs != outputs() || nbInputs != 2) return 1;
        for (int32_t o = 0; o < nbOutputs; ++o) outputTypes[o] = floatType(mParams.half);
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const*, int32_t nbInputs, DimsExprs const*, int32_t, DimsExprs* outputs,
        int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept override
    {
        if (nbOutputs != this->outputs() || nbInputs != 2) return 1;
        int const dims[4] = {1, mParams.c, mParams.h, mParams.w};
        outputs[0].nbDims = 4;
        for (int i = 0; i < 4; ++i) outputs[0].d[i] = exprBuilder.constant(dims[i]);
        if (nbOutputs == 2)
        {
            int const pooled[4] = {1, mParams.c, mParams.h / 2 / mParams.pool, mParams.w / 2 / mParams.pool};
            outputs[1].nbDims = 4;
            for (int i = 0; i < 4; ++i) outputs[1].d[i] = exprBuilder.constant(pooled[i]);
        }
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != 2 || nbOutputs != outputs() || pos < 0 || pos >= 2 + nbOutputs) return false;
        if (pos == 0 && mParams.conv) return bytesFormat(inOut[pos].desc); // the image
        return convFormat(inOut[pos].desc, mParams.half); // the skip, g and the outputs alike
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override
    {
        return 0;
    }

    // ---- runtime ----
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != 2 || nbOutputs != outputs()) return 1;
        int64_t const pixels = static_cast<int64_t>(mParams.h) * mParams.w;
        int64_t const skip = mParams.conv ? frameWords(mParams.frame) : mParams.c * pixels;
        if (volume(in[0]) != skip || volume(in[1]) != mParams.c * (pixels / 4)) return 1;
        if (mParams.pool && volume(out[1]) != mParams.c * (pixels / 4 / (mParams.pool * mParams.pool))) return 1;
        return volume(out[0]) == mParams.c * pixels ? 0 : 1;
    }

    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc, void const* const* inputs,
        void* const* outputs, void*, cudaStream_t stream) noexcept override
    {
        SkipUpParams const& p = mParams;
        Strides const skip = p.conv ? Strides{0, 0} : stridesOf(inputDesc[0], p.c, p.h, p.w); // bytes have none
        void* pooled = nullptr;
        Strides pooledStrides{0, 0};
        if (p.pool)
        {
            pooled = outputs[1];
            pooledStrides = stridesOf(outputDesc[1], p.c, p.h / 2 / p.pool, p.w / 2 / p.pool);
        }
        return launched(kPluginName, skipUpEnqueue(p, inputs[0], skip, inputs[1],
            stridesOf(inputDesc[1], p.c, p.h / 2, p.w / 2), outputs[0], stridesOf(outputDesc[0], p.c, p.h, p.w),
            pooled, pooledStrides, stream));
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mCollection; }

private:
    SkipUpParams mParams;
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};

class SkipUpCreator final : public IPluginCreatorV3One
{
public:
    SkipUpCreator()
    {
        for (IntField const& f : kIntFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back(kWeightField, nullptr, PluginFieldType::kFLOAT32, 1);
        mFields.emplace_back(kBiasField, nullptr, PluginFieldType::kFLOAT32, 1);
        for (FrameField const& f : kFrameFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back(kPoolField, nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back(kLinearField, nullptr, PluginFieldType::kINT32, 1);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override
    {
        if (fc == nullptr) return nullptr;
        SkipUpParams params{};
        size_t found = 0, foundFrame = 0;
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
            else if (std::strcmp(field.name, kPoolField) == 0)
                readInt(field, params.pool);
            else if (std::strcmp(field.name, kLinearField) == 0)
                readInt(field, params.linear);
            else if (!readFrameField(field, params.frame, foundFrame))
                for (IntField const& f : kIntFields)
                    if (std::strcmp(field.name, f.name) == 0 && readInt(field, params.*f.member)) ++found;
        }
        if ((weight == nullptr) != (bias == nullptr) || found != sizeof(kIntFields) / sizeof(kIntFields[0])) return nullptr;
        params.half = params.half ? 1 : 0;
        params.linear = params.linear ? 1 : 0;
        params.conv = weight != nullptr ? 1 : 0;
        if (params.conv && foundFrame != kNbFrameFields) return nullptr;
        if (skipUpUnsupported(params)) return nullptr;
        if (params.conv)
        {
            if (weight->length != params.c * 3 || bias->length != params.c) return nullptr;
            for (int32_t i = 0; i < params.c * 3; ++i)
                if (!readFloat(*weight, params.weight[i], i)) return nullptr;
            for (int32_t i = 0; i < params.c; ++i)
                if (!readFloat(*bias, params.bias[i], i)) return nullptr;
        }
        return new (std::nothrow) SkipUpPlugin(params);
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

IPluginCreatorInterface* skipUpCreator()
{
    static SkipUpCreator creator;
    return &creator;
}
} // namespace mae
