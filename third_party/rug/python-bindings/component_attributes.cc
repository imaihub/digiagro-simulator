#include "include/definitions.h"

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL AN_ARRAY_API
#include <numpy/arrayobject.h>

#include "../cuda/include/component_attributes.h"

using index_t = uint32_t;

void component_attributes_capsule_destructor(PyObject* capsule)
{
  void* ptr = PyCapsule_GetPointer(capsule, nullptr);

  cuda::AttributeArraysCUDADoubleBuffer* attributes =
    reinterpret_cast<cuda::AttributeArraysCUDADoubleBuffer*>(ptr);

  delete attributes;
}

PyObject* component_attributes_capsule(size_t width, size_t height)
{
  cuda::AttributeArraysCUDADoubleBuffer* attributes =
    new cuda::AttributeArraysCUDADoubleBuffer(width, height);

  PyObject* capsule = PyCapsule_New(attributes, nullptr, component_attributes_capsule_destructor);

  return capsule;
}

cuda::AttributeArraysCUDADoubleBuffer* component_attributes_from_capsule(PyObject* capsule)
{

  return reinterpret_cast<cuda::AttributeArraysCUDADoubleBuffer*>(PyCapsule_GetPointer(capsule, nullptr));
}

PyObject*
component_attributes_data(PyObject *, PyObject *args)
{
  PyObject *arg_logger;
  size_t arg_width;
  size_t arg_height;

  if (!PyArg_ParseTuple(args, "Onn", &arg_logger, &arg_width, &arg_height))
  {
      return NULL;
  }

  PyObject* capsule = component_attributes_capsule(arg_width, arg_height);

  return capsule;
}


PyObject*
component_attributes(PyObject *, PyObject *args)
{
  PyObject *arg_logger;
  PyObject *arg_bitmap;
  PyObject *arg_capsule;
  PyObject *arg_img;

  if (!PyArg_ParseTuple(args, "OOOO", &arg_logger, &arg_capsule, &arg_bitmap, &arg_img))
  {
      return NULL;
  }

  DeviceVector* bitmap = device_vector_from_capsule(arg_bitmap);
  DeviceVector* img = device_vector_from_capsule(arg_img);

  if (bitmap == nullptr || img == nullptr)
  {
    PyObject_CallMethod(arg_logger, "warning", "s", "Invalid device vector.");  
    return NULL;
  }

  uint8_t* bitmap_data = bitmap->ptr<uint8_t>();
  cuda::rgb_u8_t* img_data = img->ptr<cuda::rgb_u8_t>();

  cuda::AttributeArraysCUDADoubleBuffer* attributes = component_attributes_from_capsule(arg_capsule);

  if (attributes == nullptr)
  {
    PyObject_CallMethod(arg_logger, "warning", "s", "Invalid attribute data.");  
    return NULL;
  }

  cuda::AttributesInterleavedArray result = cuda::compute_attributes(*attributes, bitmap_data, img_data);

  size_t n_ccs = result.length_;
  int nd = 2;
  npy_intp dims[2] = {(npy_int)n_ccs, 3};
  PyObject* centers = PyArray_SimpleNew(nd, dims, NPY_FLOAT32);
  dims[1] = 1;
  PyObject* areas = PyArray_SimpleNew(nd, dims, NPY_UINT32);
  dims[1] = 3;
  PyObject* hue_moments = PyArray_SimpleNew(nd, dims, NPY_FLOAT32);

  uint32_t* areas_data = reinterpret_cast<uint32_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(areas)));
  float* centers_data = reinterpret_cast<float*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(centers)));
  float* hue_moments_data = reinterpret_cast<float*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(hue_moments)));

  for (size_t i = 0; i < n_ccs; ++i)
  {
    areas_data[i] = result.ila_[i].area;
    centers_data[3 * i] = result.ila_[i].x_mu;
    centers_data[3 * i + 1] = result.ila_[i].y_mu;
    centers_data[3 * i + 2] = result.ila_[i].x_max;
    hue_moments_data[3 * i] = result.ila_[i].hue_M1;
    hue_moments_data[3 * i + 1] = result.ila_[i].hue_M2;
    hue_moments_data[3 * i + 2] = result.ila_[i].hue_M3;
  }

  delete[] result.ila_;

  return Py_BuildValue("NNN", areas, centers, hue_moments);
}
