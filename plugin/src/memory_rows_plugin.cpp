// TensorRT plugin "MaeMemoryRows": a frame's entry for the memory bank, every table written once
// in the bank's layout. See memory_rows_kernels.h.
#include "memory_rows_kernels.h"
#include "plugin_common.h"

#include <cstring>
#include <new>
#include <vector>

namespace mae
{
using namespace nvinfer1;

namespace
{
char const* const kPluginName = "MaeMemoryRows";
char const* const kPluginVersion = "1";
char const* const kPluginNamespace = "";

struct IntField
{
    char const* name;
    int MemoryRowsParams::* member;
};

// Node attributes of the ONNX op, which are also the fields serialized into the engine.
IntField const kIntFields[] = {
    {"h", &MemoryRowsParams::h}, {"w", &MemoryRowsParams::w}, {"ck", &MemoryRowsParams::ck},
    {"cv", &MemoryRowsParams::cv}, {"value_packed", &MemoryRowsParams::valuePacked},
    {"s0", &MemoryRowsParams::s0}, {"s1", &MemoryRowsParams::s1}, {"s2", &MemoryRowsParams::s2},
    {"major0", &MemoryRowsParams::major0}, {"major1", &MemoryRowsParams::major1}, {"major2", &MemoryRowsParams::major2},
    {"flag0", &MemoryRowsParams::flag0}, {"flag1", &MemoryRowsParams::flag1}, {"flag2", &MemoryRowsParams::flag2},
};

// Inputs: the value features [1, cv, h, w], the key [1, ck, h, w], the root of the shrinkage
// [1, 1, h, w]. Outputs, per level: the key table, then the value table.
enum Input { kValue, kKey, kRoot, kNumInputs };

class MemoryRowsPlugin final : public IPluginV3,
                               public IPluginV3OneCore,
                               public IPluginV3OneBuild,
                               public IPluginV3OneRuntime
{
public:
    explicit MemoryRowsPlugin(MemoryRowsParams const& params)
        : mParams(params)
        , mLevels(memoryRowsLevels(params))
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

    IPluginV3* clone() noexcept override { return new (std::nothrow) MemoryRowsPlugin(mParams); }

    // ---- core ----
    AsciiChar const* getPluginName() const noexcept override { return kPluginName; }
    AsciiChar const* getPluginVersion() const noexcept override { return kPluginVersion; }
    AsciiChar const* getPluginNamespace() const noexcept override { return kPluginNamespace; }

    // ---- build ----
    int32_t getNbOutputs() const noexcept override { return 2 * mLevels; }

    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override
    {
        return 0;
    }

    int32_t getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs, DataType const*, int32_t nbInputs) const noexcept override
    {
        if (nbOutputs != 2 * mLevels || nbInputs != kNumInputs) return 1;
        for (int i = 0; i < nbOutputs; ++i) outputTypes[i] = DataType::kHALF;
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const*, int32_t nbInputs, DimsExprs const*, int32_t, DimsExprs* outputs,
        int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept override
    {
        if (nbOutputs != 2 * mLevels || nbInputs != kNumInputs) return 1;
        for (int i = 0; i < nbOutputs; ++i)
        {
            MemoryRowsLevel const level = memoryRowsLevel(mParams, i / 2);
            int const channels = channelsOf(i), cells = cellsOf(level.s);
            outputs[i].nbDims = 2;
            outputs[i].d[0] = exprBuilder.constant(level.major ? channels : cells);
            outputs[i].d[1] = exprBuilder.constant(level.major ? cells : channels);
        }
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != kNumInputs || nbOutputs != 2 * mLevels || pos < 0 || pos >= nbInputs + nbOutputs) return false;
        PluginTensorDesc const& desc = inOut[pos].desc;
        if (desc.type != DataType::kHALF) return false;
        bool const packed = pos == kValue && mParams.valuePacked;
        return desc.format == (packed ? TensorFormat::kHWC8 : TensorFormat::kLINEAR);
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override
    {
        return 0;
    }

    // ---- runtime ----
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != kNumInputs || nbOutputs != 2 * mLevels) return 1;
        int64_t const plane = static_cast<int64_t>(mParams.h) * mParams.w;
        bool ok = volume(in[kValue]) == mParams.cv * plane && volume(in[kKey]) == mParams.ck * plane
            && volume(in[kRoot]) == plane;
        for (int i = 0; i < nbOutputs; ++i)
            ok = ok && volume(out[i]) == static_cast<int64_t>(channelsOf(i)) * cellsOf(memoryRowsLevel(mParams, i / 2).s);
        return ok ? 0 : 1;
    }

    int32_t enqueue(PluginTensorDesc const*, PluginTensorDesc const*, void const* const* inputs, void* const* outputs,
        void*, cudaStream_t stream) noexcept override
    {
        MemoryRowsTensors t{};
        t.value = inputs[kValue];
        t.key = inputs[kKey];
        t.root = inputs[kRoot];
        for (int i = 0; i < mLevels; ++i)
        {
            t.keyTable[i] = outputs[2 * i];
            t.valueTable[i] = outputs[2 * i + 1];
        }
        return launched(kPluginName, memoryRowsEnqueue(mParams, t, stream));
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mCollection; }

private:
    //! Channels of output `i`: the key tables are the even ones.
    int channelsOf(int i) const
    {
        return i % 2 == 0 ? mParams.ck + 1 + (memoryRowsLevel(mParams, i / 2).flag ? 1 : 0) : mParams.cv;
    }

    int cellsOf(int s) const { return ((mParams.h + s - 1) / s) * ((mParams.w + s - 1) / s); }

    MemoryRowsParams mParams;
    int mLevels;
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};

class MemoryRowsCreator final : public IPluginCreatorV3One
{
public:
    MemoryRowsCreator()
    {
        for (IntField const& f : kIntFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override
    {
        if (fc == nullptr) return nullptr;
        MemoryRowsParams params{};
        size_t found = 0;
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            PluginField const& field = fc->fields[i];
            if (field.name == nullptr) continue;
            for (IntField const& f : kIntFields)
                if (std::strcmp(field.name, f.name) == 0 && readInt(field, params.*f.member)) ++found;
        }
        if (found != sizeof(kIntFields) / sizeof(kIntFields[0])) return nullptr;
        if (char const* const why = memoryRowsUnsupported(params))
        {
            logError(why);
            return nullptr;
        }
        return new (std::nothrow) MemoryRowsPlugin(params);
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

IPluginCreatorInterface* memoryRowsCreator()
{
    static MemoryRowsCreator creator;
    return &creator;
}
} // namespace mae
