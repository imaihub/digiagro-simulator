#include "include/common.cuh"
#include <npp.h>

NAMESPACE_CUDA_BEGIN

__global__
void to_float(uint8_t* img, float* out, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= n)
  {
    return;
  }

  out[i] = img[i];
}

__global__
void create_outline(uint8_t* img, float* out, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= n)
  {
    return;
  }

  float val = min(max((img[i] - out[i]) / 0.5, -1.0f), 1.0f);

  if (fabs(val) < 0.1)
  {
    val = 0;    
  }
  
  val = 0.5f * val + 0.5f;

  out[i] = val;
}

void outline(uint8_t* img, int width, int height, float* outline, int width_small, int height_small, float* outline_small)
{
  size_t n = width * height;

  to_float<<<n_blocks(n), block_len>>>(img, outline, n);  

  rescale_float32(outline, width, height, outline_small, width_small, height_small, true);
  rescale_float32(outline_small, width_small, height_small, outline, width, height, false);

  create_outline<<<n_blocks(n), block_len>>>(img, outline, n);
}

NAMESPACE_CUDA_END