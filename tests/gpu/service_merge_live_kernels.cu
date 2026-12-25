// Each 4 KiB page is read by the eight warps of one thread block.
extern "C" __global__ void merge_read(const uint4* __restrict__ data, uint4* __restrict__ out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = data[i];
}

// Every thread reads 64 bytes of its own, one after the other, so each warp
// waits for 32 requests of 64 bytes at once. Requests of a warp must leave together.
extern "C" __global__ void wide_read(const uint4* __restrict__ data, uint4* __restrict__ out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    for (unsigned k = 0; k < 4; ++k) out[i * 4 + k] = data[i * 4 + k];
}
