#include "include/common.cuh"

NAMESPACE_CUDA_BEGIN

__device__ __host__ __forceinline__
void matmul3(float* mat, float* vec, float* result)
{
  for (int y = 0; y < 3; ++y)
  {
    result[y] = 0.0f;

    for (int x = 0; x < 3; ++x)
    {
      result[y] += mat[y * 3 + x] * vec[x];
    }
  }
}

__device__ __host__ __forceinline__
float dot3(float* vec0, float* vec1)
{
  float result = 0.0f;

  for (int x = 0; x < 3; ++x)
  {
    result += vec0[x] * vec1[x];
  }

  return result;
}

__global__
void heatmap_rgb_alvq_kernel(rgb_u8_t* data, int n, float* mat, float* protos, float* stats, float* heatmap)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= n)
  {
    return;
  }
  
  rgb_r32_t rgb;

  rgb_u8_to_r32(data[i], rgb);

  float* mu = stats;
  float* stdi = stats + 3;
   
  for (int x = 0; x < 3; ++x)
  {
    rgb[x] = (rgb[x] - mu[x]) * stdi[x];
  }

  float results[2];

  for (int k = 0; k < 2; ++k)
  {
    float* mat_local = mat + (k * 3 * 3);
    float* proto_local = protos + (k * 3);

    rgb_r32_t mat_x_proto;
    rgb_r32_t mat_x_rgb;

    matmul3(mat_local, proto_local, mat_x_proto);
    matmul3(mat_local, rgb, mat_x_rgb);

    float lens = sqrtf(dot3(mat_x_proto, proto_local)) * sqrtf(dot3(mat_x_rgb, rgb));
    float result = dot3(mat_x_proto, rgb) / max(lens, 1e-7);

    results[k] = expf(10.0f * result);
  }

  heatmap[i] = results[1] / (results[0] + results[1]);
}

void heatmap_rgb_alvq(rgb_u8_t* data, int n, float* mat, float* protos, float* stats, float* heatmap)
{
  heatmap_rgb_alvq_kernel<<<n_blocks(n), block_len>>>(data, n, mat, protos, stats, heatmap);
}

NAMESPACE_CUDA_END