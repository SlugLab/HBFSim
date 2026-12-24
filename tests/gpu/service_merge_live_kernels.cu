// Each 4 KiB page is read by the eight warps of one thread block.
extern "C" __global__ void merge_read(const uint4* __restrict__ data, uint4* __restrict__ out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = data[i];
}
