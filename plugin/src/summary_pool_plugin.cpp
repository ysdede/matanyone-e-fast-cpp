// TensorRT plugin "MaeSummaryPool": the object summaries of a frame, summed in FP32 from FP16
// maps and added to their running sums. See summary_pool_kernels.h.
#include "summary_pool_kernels.h"
#include "plugin_common.h"

#include <cstring>
#include <new>
#include <vector>

namespace mae
{
using namespace nvinfer1;

namespace
{
char const* const kPluginName = "MaeSummaryPool";
char const* const kPluginVersion = "1";
char const* const kPluginNamespace = "";

struct IntField
{
    char const* name;
    int SummaryPoolParams::* member;
};

// Node attributes of the ONNX op, which are also the fields serialized into the engine.
IntField const kIntFields[] = {
    {"h", &SummaryPoolParams::h}, {"w", &SummaryPoolParams::w}, {"q", &SummaryPoolParams::q}, {"c", &SummaryPoolParams::c},
};
// Serialized into engines only: the scratch memory TensorRT reserved for the plugin when the engine
// was built. A library whose kernels need a different amount must not run that engine.
char const* const kWorkspaceField = "workspace";

// Inputs: the features [1, c, h, w] and the logits [1, q, h, w] (both FP16, channels-last), the
// mask [1, 1, h, w] (FP16) and the running sums [1, q, c + 1] (FP32). Outputs, FP32: the new sums
// [1, q, c + 1] and the averages [1, q, c].
enum Input { kFeature, kLogits, kMask, kSums, kNumInputs };
enum Output { kTotal, kValues, kNumOutputs };

class SummaryPoolPlugin final : public IPluginV3,
                                public IPluginV3OneCore,
                                public IPluginV3OneBuild,
                                public IPluginV3OneRuntime
{
public:
    //! `usable` is false for an engine built with another version of this library (see the creator).
    explicit SummaryPoolPlugin(SummaryPoolParams const& params, bool usable = true)
        : mParams(params)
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

    IPluginV3* clone() noexcept override { return new (std::nothrow) SummaryPoolPlugin(mParams, mUsable); }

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
        outputTypes[kTotal] = DataType::kFLOAT;
        outputTypes[kValues] = DataType::kFLOAT;
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const*, int32_t nbInputs, DimsExprs const*, int32_t, DimsExprs* outputs,
        int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept override
    {
        if (nbOutputs != kNumOutputs || nbInputs != kNumInputs) return 1;
        for (int i = 0; i < kNumOutputs; ++i)
        {
            int const dims[3] = {1, mParams.q, i == kTotal ? mParams.c + 1 : mParams.c};
            outputs[i].nbDims = 3;
            for (int k = 0; k < 3; ++k) outputs[i].d[k] = exprBuilder.constant(dims[k]);
        }
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override
    {
        if (nbInputs != kNumInputs || nbOutputs != kNumOutputs || pos < 0 || pos >= kNumInputs + kNumOutputs) return false;
        PluginTensorDesc const& desc = inOut[pos].desc;
        if (pos == kFeature || pos == kLogits) return desc.type == DataType::kHALF && desc.format == TensorFormat::kHWC8;
        if (desc.format != TensorFormat::kLINEAR) return false;
        return desc.type == (pos == kMask ? DataType::kHALF : DataType::kFLOAT);
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) const noexcept override
    {
        return summaryPoolWorkspace(mParams);
    }

    // ---- runtime ----
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept override
    {
        if (!mUsable || nbInputs != kNumInputs || nbOutputs != kNumOutputs) return 1;
        int64_t const plane = static_cast<int64_t>(mParams.h) * mParams.w, row = mParams.c + 1;
        bool const ok = volume(in[kFeature]) == mParams.c * plane && volume(in[kLogits]) == mParams.q * plane
            && volume(in[kMask]) == plane && volume(in[kSums]) == mParams.q * row && volume(out[kTotal]) == mParams.q * row
            && volume(out[kValues]) == static_cast<int64_t>(mParams.q) * mParams.c;
        return ok ? 0 : 1;
    }

    int32_t enqueue(PluginTensorDesc const*, PluginTensorDesc const*, void const* const* inputs, void* const* outputs,
        void* workspace, cudaStream_t stream) noexcept override
    {
        if (!mUsable) return 1;
        SummaryPoolTensors t{};
        t.feature = inputs[kFeature];
        t.logits = inputs[kLogits];
        t.mask = inputs[kMask];
        t.sums = static_cast<float const*>(inputs[kSums]);
        t.total = static_cast<float*>(outputs[kTotal]);
        t.values = static_cast<float*>(outputs[kValues]);
        return launched(kPluginName, summaryPoolEnqueue(mParams, t, workspace, stream));
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mCollection; }

private:
    SummaryPoolParams mParams;
    bool mUsable;
    int64_t mWorkspace = static_cast<int64_t>(summaryPoolWorkspace(mParams));
    std::vector<PluginField> mFields;
    PluginFieldCollection mCollection{};
};

class SummaryPoolCreator final : public IPluginCreatorV3One
{
public:
    SummaryPoolCreator()
    {
        for (IntField const& f : kIntFields) mFields.emplace_back(f.name, nullptr, PluginFieldType::kINT32, 1);
        mFields.emplace_back(kWorkspaceField, nullptr, PluginFieldType::kINT64, 1);
        mCollection.nbFields = static_cast<int32_t>(mFields.size());
        mCollection.fields = mFields.data();
    }

    IPluginV3* createPlugin(AsciiChar const*, PluginFieldCollection const* fc, TensorRTPhase phase) noexcept override
    {
        if (fc == nullptr) return nullptr;
        SummaryPoolParams params{};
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
        if (char const* const why = summaryPoolUnsupported(params))
        {
            logError(why);
            return nullptr;
        }
        // As for MaeSparseRefine: an engine whose scratch memory was reserved for other kernels
        // gets a plugin in which every call fails.
        bool const usable = phase != TensorRTPhase::kRUNTIME || workspace == static_cast<int64_t>(summaryPoolWorkspace(params));
        if (!usable)
            logError("MaeSummaryPool: this engine was built with a different version of the plugin library and "
                     "cannot run; build the engines again");
        return new (std::nothrow) SummaryPoolPlugin(params, usable);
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

IPluginCreatorInterface* summaryPoolCreator()
{
    static SummaryPoolCreator creator;
    return &creator;
}
} // namespace mae
