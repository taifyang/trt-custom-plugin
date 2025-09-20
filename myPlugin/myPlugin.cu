#include "NvInfer.h"
#include <cuda_runtime.h>


namespace nvinfer1
{
namespace plugin
{
static __global__ void myselu_kernel(const float* x, const int* a, float* output, int n)
{
            
	int position = threadIdx.x + blockDim.x*blockIdx.x;
	if (position >= n) return;
	output[position] = x[position] + a[0];
}

void myselu_inference(const float* x, const int* a, float* output, int n, cudaStream_t stream)
{     
	const int nthreads = 512;
	int block_size = n > nthreads ? nthreads : n;
	int grid_size = (n + block_size - 1) / block_size;
	myselu_kernel<<<grid_size, block_size, 0, stream>>>(x, a, output, n);
}
}
}