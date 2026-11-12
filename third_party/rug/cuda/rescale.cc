#include "include/definitions.h"

#include <npp.h>

NAMESPACE_CUDA_BEGIN

// CUDA 13 removed the NPP functions without a stream context, as well as nppGetStreamContext()
static NppStreamContext npp_stream_context()
{
  NppStreamContext ctx = {};
  cudaDeviceProp prop;

  ctx.hStream = 0;
  cudaGetDevice(&ctx.nCudaDeviceId);
  cudaGetDeviceProperties(&prop, ctx.nCudaDeviceId);
  ctx.nMultiProcessorCount = prop.multiProcessorCount;
  ctx.nMaxThreadsPerMultiProcessor = prop.maxThreadsPerMultiProcessor;
  ctx.nMaxThreadsPerBlock = prop.maxThreadsPerBlock;
  ctx.nSharedMemPerBlock = prop.sharedMemPerBlock;
  ctx.nCudaDevAttrComputeCapabilityMajor = prop.major;
  ctx.nCudaDevAttrComputeCapabilityMinor = prop.minor;
  cudaStreamGetFlags(ctx.hStream, &ctx.nStreamFlags);

  return ctx;
}

void rescale_float32(float* img, int width, int height, float* out, int out_width, int out_height, bool use_super_sampling)
{
  NppiSize shape = {width, height};
  NppiRect rect = {0, 0, width, height};
  NppiSize shape_out = {out_width, out_height};
  NppiRect rect_out = {0, 0, out_width, out_height};
  NppStatus status;
  int nStep = width * sizeof(float);
  int nStepOut = out_width * sizeof(float);

  NppiInterpolationMode mode = NPPI_INTER_LINEAR;

  if (use_super_sampling)
  {
    mode = NPPI_INTER_SUPER;
  }

  status = nppiResize_32f_C1R_Ctx(img, nStep, shape, rect, out, nStepOut, shape_out, rect_out, mode, npp_stream_context());
  assert(status == 0);  
}

NAMESPACE_CUDA_END