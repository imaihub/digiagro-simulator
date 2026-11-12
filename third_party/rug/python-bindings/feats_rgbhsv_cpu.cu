#include "../cuda/include/common.cuh"

void feats_rgbhsv_cpu_impl(cuda::rgb_u8_t* data, int n, float *out)
{
  cuda::rgb_r32_t rgb;
  cuda::rgb_r32_t hsv;

  int n_feats = 6;

  for (size_t i = 0; i < n; ++i)
  {
    cuda::rgb_u8_to_rgbhsv(data[i], rgb, hsv);

    out[n_feats * i] = rgb[0];
    out[n_feats * i + 1] = rgb[1];
    out[n_feats * i + 2] = rgb[2];
    out[n_feats * i + 3] = hsv[0];
    out[n_feats * i + 4] = hsv[1];
    out[n_feats * i + 5] = hsv[2];
  }
}