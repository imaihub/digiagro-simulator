#include "include/common.cuh"

NAMESPACE_CUDA_BEGIN

__global__
void heatmap_rgbhsv_lr1_kernel(rgb_u8_t* data, int n, float* stats, float* coeffs, float* heatmap)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= n)
  {
    return;
  }

  rgb_r32_t rgb;
  rgb_r32_t hsv;

  rgb_u8_to_rgbhsv(data[i], rgb, hsv);

  float* mu = stats;
  float* stdi = stats + 6;

  float s =
    coeffs[0] * (rgb[0] - mu[0]) * stdi[0] +
    coeffs[1] * (rgb[1] - mu[1]) * stdi[1] +
    coeffs[2] * (rgb[2] - mu[2]) * stdi[2] +
    coeffs[3] * (hsv[0] - mu[3]) * stdi[3] + 
    coeffs[4] * (hsv[1] - mu[4]) * stdi[4] + 
    coeffs[5] * (hsv[2] - mu[5]) * stdi[5] +
    coeffs[6];

  heatmap[i] = sigmoid(s);
}

__global__
void heatmap_rgbhsv_lr2_kernel(rgb_u8_t* data, int n, float* stats, float* coeffs, float* heatmap)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= n)
  {
    return;
  }

  rgb_r32_t rgb;
  rgb_r32_t hsv;

  rgb_u8_to_rgbhsv(data[i], rgb, hsv);

  float* mu_0 = stats;
  float* stdi_0 = stats + 6;
  float* mu_1 = stats + 12;
  float* stdi_1 = stats + 18;

  float s0 =
    coeffs[0] * (rgb[0] - mu_0[0]) * stdi_0[0] +
    coeffs[1] * (rgb[1] - mu_0[1]) * stdi_0[1] +
    coeffs[2] * (rgb[2] - mu_0[2]) * stdi_0[2] +
    coeffs[3] * (hsv[0] - mu_0[3]) * stdi_0[3] + 
    coeffs[4] * (hsv[1] - mu_0[4]) * stdi_0[4] + 
    coeffs[5] * (hsv[2] - mu_0[5]) * stdi_0[5] +
    coeffs[6];

  float s1 =
    coeffs[7] * (rgb[0] - mu_1[0]) * stdi_1[0] +
    coeffs[8] * (rgb[1] - mu_1[1]) * stdi_1[1] +
    coeffs[9] * (rgb[2] - mu_1[2]) * stdi_1[2] +
    coeffs[10] * (hsv[0] - mu_1[3]) * stdi_1[3] + 
    coeffs[11] * (hsv[1] - mu_1[4]) * stdi_1[4] + 
    coeffs[12] * (hsv[2] - mu_1[5]) * stdi_1[5] +
    coeffs[13];

  s0 = sigmoid(s0);
  s1 = sigmoid(s1);

  float s0s1 = s0 * s1;
  heatmap[i] = s0s1 / (s0 + s1 - s0s1);
}

__global__
void heatmap_rgbhsv_binned_lr_kernel(rgb_u8_t* data, int n, float* coeffs, int n_bins_per_coef, float* heatmap)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= n)
  {
    return;
  }

  rgb_r32_t rgb;
  rgb_r32_t hsv;

  rgb_u8_to_rgbhsv(data[i], rgb, hsv);

  float s =
    coeffs[bin_nr(rgb[0], n_bins_per_coef)] +
    coeffs[n_bins_per_coef + bin_nr(rgb[1], n_bins_per_coef)] +
    coeffs[2 * n_bins_per_coef + bin_nr(rgb[2], n_bins_per_coef)] +
    coeffs[3 * n_bins_per_coef + bin_nr(hsv[0], n_bins_per_coef)] +
    coeffs[4 * n_bins_per_coef + bin_nr(hsv[1], n_bins_per_coef)] +
    coeffs[5 * n_bins_per_coef + bin_nr(hsv[2], n_bins_per_coef)] +
    coeffs[6 * n_bins_per_coef];

  heatmap[i] = sigmoid(s);
}

__global__
void heatmap_rgbhsv_gmlvq_kernel(rgb_u8_t* data, int n, float* mat, float* protos, float* stats, float* heatmap)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= n)
  {
    return;
  }

  rgb_r32_t rgb;
  rgb_r32_t hsv;

  rgb_u8_to_rgbhsv(data[i], rgb, hsv);

  float aux[6];
  float distances[2] = {0.0f, 0.0f};
  float* mu = stats;
  float* stdi = stats + 6;
  
  for (int proto_nr = 0; proto_nr < 2; ++proto_nr)
  {
    for (int x = 0; x < 3; ++x)
    {
      aux[x] = protos[proto_nr * 6 + x] - (rgb[x] - mu[x]) * stdi[x];
      aux[x + 3] = protos[proto_nr * 6 + x + 3] - (hsv[x] - mu[x + 3]) * stdi[x + 3];
    }

    for (int y = 0; y < 6; ++y)
    {
      float f = 0.0f;

      for (int x = 0; x < 6; ++x)
      {
        f += mat[y * 6 + x] * aux[x];
      }      

      distances[proto_nr] += aux[y] * f;
    }
  }

  heatmap[i] = distances[0] - distances[1];
}

__global__
void heatmap_rgbhsv_hue_kernel(rgb_u8_t* data, int n, float* heatmap)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if (i >= n)
  {
    return;
  }

  rgb_r32_t rgb;
  rgb_r32_t hsv;

  rgb_u8_to_rgbhsv(data[i], rgb, hsv);

  heatmap[i] = hsv[0];
}

void heatmap_rgbhsv_lr1(rgb_u8_t* data, int n, float* stats, float* coeffs, float *heatmap)
{
  heatmap_rgbhsv_lr1_kernel<<<n_blocks(n), block_len>>>(data, n, stats, coeffs, heatmap);
}

void heatmap_rgbhsv_lr2(rgb_u8_t* data, int n, float* stats, float* coeffs, float *heatmap)
{
  heatmap_rgbhsv_lr2_kernel<<<n_blocks(n), block_len>>>(data, n, stats, coeffs, heatmap);
}

void heatmap_rgbhsv_binned_lr(rgb_u8_t* data, int n, float* coeffs, int n_bins_per_coef, float *heatmap)
{
  heatmap_rgbhsv_binned_lr_kernel<<<n_blocks(n), block_len>>>(data, n, coeffs, n_bins_per_coef, heatmap);
}

void heatmap_rgbhsv_gmlvq(rgb_u8_t* data, int n, float* mat, float* protos, float* stats, float* heatmap)
{
  heatmap_rgbhsv_gmlvq_kernel<<<n_blocks(n), block_len>>>(data, n, mat, protos, stats, heatmap);
}

void heatmap_rgbhsv_hue(rgb_u8_t* data, int n, float* heatmap)
{
  heatmap_rgbhsv_hue_kernel<<<n_blocks(n), block_len>>>(data, n, heatmap);
}

NAMESPACE_CUDA_END