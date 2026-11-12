#include "include/definitions.h"

NAMESPACE_CUDA_BEGIN

template <typename value_t>
__global__
void threshold_set_kernel(value_t* img, int n, value_t threshold, uint8_t* binary_img)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= n)
  {
    return;
  }

  binary_img[i] = img[i] >= threshold;
}

template <typename value_t>
__global__
void threshold_set_negate_kernel(value_t* img, int n, value_t threshold, uint8_t* binary_img)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= n)
  {
    return;
  }

  binary_img[i] = img[i] < threshold;
}


void threshold_set_float32(float* img, int n, float threshold, uint8_t* binary_img, bool negate)
{ 
  if (negate)
  {
    threshold_set_negate_kernel<<<n_blocks(n), block_len>>>(img, n, threshold, binary_img);
    return;
  }

  threshold_set_kernel<<<n_blocks(n), block_len>>>(img, n, threshold, binary_img);  
}

NAMESPACE_CUDA_END