// CUDA graphs of the fake driver: enough for the launch gate to read the kernel
// nodes of a graph and to follow executable graphs. Nothing runs.
#include <cuda.h>

#include <algorithm>
#include <cstdint>
#include <set>
#include <vector>

namespace {

struct Node {
    CUgraphNodeType type{CU_GRAPH_NODE_TYPE_KERNEL};
    CUDA_KERNEL_NODE_PARAMS params{};
    std::uintptr_t pointer{0};
    void* list[1]{};
};
struct Graph {
    std::vector<Node*> nodes;
};
std::set<CUstream> capturing;
int executable_graphs = 0;
int graph_launches = 0;

Graph* of(CUgraph graph) { return reinterpret_cast<Graph*>(graph); }
Node* of(CUgraphNode node) { return reinterpret_cast<Node*>(node); }

}  // namespace

extern "C" {

int fakeCudaExecutableGraphs() { return executable_graphs; }

CUresult CUDAAPI cuGraphCreate(CUgraph* graph, unsigned int)
{
    *graph = reinterpret_cast<CUgraph>(new Graph);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphDestroy(CUgraph graph)
{
    for (auto* node : of(graph)->nodes) delete node;
    delete of(graph);
    return CUDA_SUCCESS;
}
// The kernels of this driver have one pointer argument.
CUresult CUDAAPI cuGraphAddKernelNode(CUgraphNode* out, CUgraph graph, const CUgraphNode*, size_t,
                                      const CUDA_KERNEL_NODE_PARAMS* params)
{
    auto* node = new Node;
    node->params = *params;
    node->pointer = *static_cast<const std::uintptr_t*>(params->kernelParams[0]);
    node->list[0] = &node->pointer;
    node->params.kernelParams = node->list;
    of(graph)->nodes.push_back(node);
    *out = reinterpret_cast<CUgraphNode>(node);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphGetNodes(CUgraph graph, CUgraphNode* nodes, size_t* count)
{
    const auto& all = of(graph)->nodes;
    if (nodes != nullptr) std::copy_n(reinterpret_cast<const CUgraphNode*>(all.data()), std::min(*count, all.size()), nodes);
    *count = all.size();
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphNodeGetType(CUgraphNode node, CUgraphNodeType* type)
{
    *type = of(node)->type;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphKernelNodeGetParams(CUgraphNode node, CUDA_KERNEL_NODE_PARAMS* params)
{
    *params = of(node)->params;
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphChildGraphNodeGetGraph(CUgraphNode, CUgraph*) { return CUDA_ERROR_INVALID_VALUE; }

CUresult CUDAAPI cuGraphInstantiate(CUgraphExec* out, CUgraph, unsigned long long)
{
    ++executable_graphs;
    *out = reinterpret_cast<CUgraphExec>(new int{0});
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphExecDestroy(CUgraphExec graph)
{
    --executable_graphs;
    delete reinterpret_cast<int*>(graph);
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphExecKernelNodeSetParams(CUgraphExec, CUgraphNode, const CUDA_KERNEL_NODE_PARAMS*)
{
    return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGraphExecUpdate(CUgraphExec, CUgraph, CUgraphExecUpdateResultInfo*) { return CUDA_SUCCESS; }

CUresult CUDAAPI cuStreamBeginCapture(CUstream stream, CUstreamCaptureMode)
{
    return capturing.insert(stream).second ? CUDA_SUCCESS : CUDA_ERROR_ILLEGAL_STATE;
}
CUresult CUDAAPI cuStreamEndCapture(CUstream stream, CUgraph* graph)
{
    if (capturing.erase(stream) == 0) return CUDA_ERROR_ILLEGAL_STATE;
    return cuGraphCreate(graph, 0);
}
CUresult CUDAAPI cuStreamIsCapturing(CUstream stream, CUstreamCaptureStatus* status)
{
    *status = capturing.count(stream) != 0 ? CU_STREAM_CAPTURE_STATUS_ACTIVE : CU_STREAM_CAPTURE_STATUS_NONE;
    return CUDA_SUCCESS;
}

}  // extern "C"
