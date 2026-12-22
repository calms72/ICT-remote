#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"

namespace ops {

static ge::graphStatus InferShapeSyncBatchNormGatherStats(gert::InferShapeContext* context)
{
    const gert::Shape* channels = context->GetInputShape(3);
    if (channels == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 4; ++i) {
        auto* output = context->GetOutputShape(i);
        if (output == nullptr) {
            return ge::GRAPH_FAILED;
        }
        *output = *channels;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeSyncBatchNormGatherStats(gert::InferDataTypeContext* context)
{
    const auto batchType = context->GetInputDataType(0);
    for (size_t i = 0; i < 4; ++i) {
        if (context->SetOutputDataType(i, i < 2 ? batchType : ge::DT_FLOAT) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SyncBatchNormGatherStats)
    .InferShape(InferShapeSyncBatchNormGatherStats)
    .InferDataType(InferDataTypeSyncBatchNormGatherStats);

} // namespace ops
