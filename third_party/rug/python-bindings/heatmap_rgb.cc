#include "include/definitions.h"

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL AN_ARRAY_API
#include <numpy/arrayobject.h>

#include <npp.h>

#include "../cuda/include/definitions.h"

PyObject*
heatmap_rgb_alvq(PyObject *, PyObject *args)
{
  PyObject *arg_logger;
  PyObject *arg_capsule_img_rgb;
  PyObject *arg_capsule_mat;
  PyObject *arg_capsule_protos;
  PyObject *arg_capsule_stats;
  PyObject *arg_capsule_heatmap;
  size_t arg_n;

  if (!PyArg_ParseTuple(args, "OOnOOOO", &arg_logger, &arg_capsule_img_rgb, &arg_n, &arg_capsule_mat, &arg_capsule_protos, &arg_capsule_stats, &arg_capsule_heatmap))
  {
      return NULL;
  }

  DeviceVector* img = device_vector_from_capsule(arg_capsule_img_rgb);
  DeviceVector* heatmap = device_vector_from_capsule(arg_capsule_heatmap);
  DeviceVector* mat = device_vector_from_capsule(arg_capsule_mat);
  DeviceVector* protos = device_vector_from_capsule(arg_capsule_protos);
  DeviceVector* stats = device_vector_from_capsule(arg_capsule_stats);

  if (img == nullptr || heatmap == nullptr || mat == nullptr || protos == nullptr || stats == nullptr)
  {
    PyObject_CallMethod(arg_logger, "warning", "s", "Invalid device vector.");  
    return NULL;
  }

  cuda::rgb_u8_t* img_data = img->ptr<cuda::rgb_u8_t>();
  float* heatmap_data = heatmap->ptr<float>();
  float* mat_data = mat->ptr<float>();
  float* protos_data = protos->ptr<float>();
  float* stats_data = stats->ptr<float>();

  cuda::heatmap_rgb_alvq(img_data, arg_n, mat_data, protos_data, stats_data, heatmap_data);

  Py_INCREF(Py_None);
  return Py_None;
}