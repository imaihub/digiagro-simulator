#pragma once

#include <cuda_runtime.h>
#include <cassert>

class DeviceVector
{
public:
  DeviceVector(size_t n_bytes)
  {
    cudaError_t err = cudaMalloc(&d_ptr_, n_bytes);
    assert(err == 0);
    n_bytes_ = n_bytes;
    free_ptr_ = true;
  }

  DeviceVector(void* ptr, size_t n_bytes)
  {
    d_ptr_ = ptr;
    n_bytes_ = n_bytes;
    free_ptr_ = false;
  }

  ~DeviceVector()
  {
    if (free_ptr_)
    {
      cudaFree(d_ptr_);
    }

    d_ptr_ = nullptr;
    n_bytes_ = 0;    
  }

  template <typename item_t>
  inline item_t* ptr() const
  {
    return reinterpret_cast<item_t*>(d_ptr_);
  }

  inline size_t n_bytes() const
  {
    return n_bytes_;
  }

  template <typename item_t>
  inline size_t max_items() const
  {
    return n_bytes_ / sizeof(item_t);
  }

  inline void copy_from_host(void* src, size_t n_bytes)
  {
    assert(n_bytes <= n_bytes_);

    cudaMemcpy(d_ptr_, src, n_bytes, cudaMemcpyHostToDevice);
  }

  inline void copy_to_host(void* dst, size_t n_bytes)
  {
    assert(n_bytes <= n_bytes_);

    cudaMemcpy(dst, d_ptr_, n_bytes, cudaMemcpyDeviceToHost);
  }  

  inline void copy_from_device(void* src, size_t n_bytes)
  {
    assert(n_bytes <= n_bytes_);

    cudaMemcpy(d_ptr_, src, n_bytes, cudaMemcpyDeviceToDevice);
  }  

private:  
  void* d_ptr_;
  size_t n_bytes_;  
  bool free_ptr_;
};