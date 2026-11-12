#include "include/common.cuh"

NAMESPACE_CUDA_BEGIN

__global__
void segment_rgb_kernel(rgb_u8_t* data, int n, float *heatmap, float threshold)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= n)
  {
    return;
  }

  if (heatmap[i] < threshold)
  {
    data[i][0] = 0;
    data[i][1] = 0;
    data[i][2] = 0;
  }
}


__global__
void segment_rgb_with_threshold_set_kernel(rgb_u8_t* data, int n, float *heatmap, uint8_t* threshold_set)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= n)
  {
    return;
  }

  if (threshold_set[i] == 0)
  {
    data[i][0] = 0;
    data[i][1] = 0;
    data[i][2] = 0;
  }
}

__global__
void segment_scalar_hue_range_kernel(rgb_u8_t* data, int n, float *scalar, float scalar_threshold, float hue_min, float hue_max)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= n)
  {
    return;
  }

  rgb_r32_t rgb;
  rgb_r32_t hsv;

  rgb_u8_to_rgbhsv(data[i], rgb, hsv);  

  if (scalar[i] < scalar_threshold || hsv[0] < hue_min || hsv[0] >= hue_max)
  {
    scalar[i] = 0;
  }
}

void segment_rgb(rgb_u8_t* data, int n, float *heatmap, float threshold)
{
  segment_rgb_kernel<<<n_blocks(n), block_len>>>(data, n, heatmap, threshold);
}

void segment_rgb_with_threshold_set(rgb_u8_t* data, int n, float *heatmap, uint8_t* threshold_set)
{
  segment_rgb_with_threshold_set_kernel<<<n_blocks(n), block_len>>>(data, n, heatmap, threshold_set);
}

void segment_scalar_hue_range(rgb_u8_t* data, int n, float *scalar, float scalar_threshold, float hue_min, float hue_max)
{
  segment_scalar_hue_range_kernel<<<n_blocks(n), block_len>>>(data, n, scalar, scalar_threshold, hue_min, hue_max);
}

NAMESPACE_CUDA_END
