#include "include/definitions.h"

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL AN_ARRAY_API
#include <numpy/arrayobject.h>

#include "../cuda/include/definitions.h"

char const* segment_rgb_docstr =
"Per pixel, set RGB values to 0 if the pixel is not in the threshold set. A pixel is in the threshold set if the heatmap value is above the threshold.\n"
"\n"
"Arguments:\n"
"  logger    --\n"
"  img       -- device vector containing RGB values, stored as 3x uint8\n"
"  n         -- pixel count\n"
"  heatmap   -- device vector containing scalars, stored as float32\n"
"  threshold -- float32\n";

PyObject*
segment_rgb(PyObject *, PyObject *args)
{
  PyObject *arg_logger;
  PyObject *arg_capsule_img;
  PyObject *arg_capsule_heatmap;
  float arg_threshold;
  size_t arg_n;

  if (!PyArg_ParseTuple(args, "OOnOf", &arg_logger, &arg_capsule_img, &arg_n, &arg_capsule_heatmap, &arg_threshold))
  {
      return NULL;
  }

  DeviceVector* img = device_vector_from_capsule(arg_capsule_img);
  DeviceVector* heatmap = device_vector_from_capsule(arg_capsule_heatmap);

  if (img == nullptr || heatmap == nullptr)
  {
    PyObject_CallMethod(arg_logger, "warning", "s", "Invalid device vector.");  
    return NULL;
  }

  cuda::segment_rgb(img->ptr<cuda::rgb_u8_t>(), arg_n, heatmap->ptr<float>(), arg_threshold);

  Py_INCREF(Py_None);
  return Py_None;    
}

PyObject*
segment_rgb_with_threshold_set(PyObject *, PyObject *args)
{
  PyObject *arg_logger;
  PyObject *arg_capsule_img;
  PyObject *arg_capsule_heatmap;
  PyObject *arg_capsule_bin;
  size_t arg_n;

  if (!PyArg_ParseTuple(args, "OOnOO", &arg_logger, &arg_capsule_img, &arg_n, &arg_capsule_heatmap, &arg_capsule_bin))
  {
      return NULL;
  }

  DeviceVector* img = device_vector_from_capsule(arg_capsule_img);
  DeviceVector* heatmap = device_vector_from_capsule(arg_capsule_heatmap);
  DeviceVector* bin = device_vector_from_capsule(arg_capsule_bin);

  if (img == nullptr || heatmap == nullptr || bin == nullptr)
  {
    PyObject_CallMethod(arg_logger, "warning", "s", "Invalid device vector.");  
    return NULL;
  }

  cuda::segment_rgb_with_threshold_set(img->ptr<cuda::rgb_u8_t>(), arg_n, heatmap->ptr<float>(), bin->ptr<uint8_t>());

  Py_INCREF(Py_None);
  return Py_None;    
}

PyObject*
segment_scalar_hue_range(PyObject *, PyObject *args)
{
  PyObject *arg_logger;
  PyObject *arg_capsule_img;
  PyObject *arg_capsule_heatmap;
  float arg_scalar_threshold;
  float arg_hue_min;
  float arg_hue_max;
  size_t arg_n;

  if (!PyArg_ParseTuple(args, "OOnOfff", &arg_logger, &arg_capsule_img, &arg_n, &arg_capsule_heatmap, &arg_scalar_threshold, &arg_hue_min, &arg_hue_max))
  {
      return NULL;
  }

  DeviceVector* img = device_vector_from_capsule(arg_capsule_img);
  DeviceVector* heatmap = device_vector_from_capsule(arg_capsule_heatmap);

  if (img == nullptr || heatmap == nullptr)
  {
    PyObject_CallMethod(arg_logger, "warning", "s", "Invalid device vector.");  
    return NULL;
  }

  cuda::segment_scalar_hue_range(img->ptr<cuda::rgb_u8_t>(), arg_n, heatmap->ptr<float>(), arg_scalar_threshold, arg_hue_min, arg_hue_max);

  Py_INCREF(Py_None);
  return Py_None;    
}
