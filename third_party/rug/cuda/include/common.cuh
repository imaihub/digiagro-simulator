#pragma once

#include "definitions.h"

NAMESPACE_CUDA_BEGIN

template <typename value_t>
__device__
constexpr int bin_nr(value_t scalar, int n_bins)
{
  int nr = scalar * n_bins;

  return min(nr, n_bins - 1);
}

template <typename value_t>
__device__
constexpr value_t sigmoid(value_t scalar)
{
  return value_t(1) / (value_t(1) + exp(-scalar));
}

__device__ __host__ __forceinline__
void rgb_u8_to_rgbhsv(rgb_u8_t const& in, rgb_r32_t& rgb, rgb_r32_t& hsv)
{
  float r = in[0] / 255.0f;
  float g = in[1] / 255.0f;
  float b = in[2] / 255.0f;

  float M = max(max(r, g), b);
  float m = min(min(r, g), b);

  float C = M - m;

  float hue = 0;
  float sat = 0;

  if (C > 0.0f)
  {
    float C_inv = 1.0f / C;

    if (M == r)
    {
      hue = fmod((g - b) * C_inv, 6.0f) * (1.0f/6.0f);
    }
    else if (M == g)
    {
      hue = ((b - r) * C_inv + 2.0f) * (1.0f/6.0f);
    }
    else // M == b
    {
      hue = ((r - g) * C_inv + 4.0f) * (1.0f/6.0f);
    }

    sat = C / M;
  }

  rgb[0] = r;
  rgb[1] = g;
  rgb[2] = b;
  hsv[0] = hue;
  hsv[1] = sat;
  hsv[2] = M;
}

__device__ __host__ __forceinline__
void rgb_u8_to_r32(rgb_u8_t const& in, rgb_r32_t& rgb)
{
  rgb[0] = in[0] / 255.0f;
  rgb[1] = in[1] / 255.0f;
  rgb[2] = in[2] / 255.0f;
}


NAMESPACE_CUDA_END