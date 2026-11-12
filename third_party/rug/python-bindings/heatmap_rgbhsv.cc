#include "include/definitions.h"

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL AN_ARRAY_API
#include <numpy/arrayobject.h>

#include <npp.h>

#include "../cuda/include/definitions.h"

char const* heatmap_rgbhsv_lr1_docstr =
"Per pixel, compute a scalar in [0, 1] with the following formula.\n"
"  Let d be the dot product of (r, g, b, h, s, v, 1) and the 7 coefficients.\n"
"  Then, the scalar is 1 / (1 + exp(-d)).\n"
"\n"
"Arguments:\n"
"  logger\n"
"  img     -- device vector containing RGB values, stored as 3x uint8\n"
"  n       -- pixel count\n"
"  coeffs  --\n"
"  heatmap -- device vector containing scalars, stored as float32\n";

char const* heatmap_rgbhsv_lr2_docstr = 
"Per pixel, compute a scalar in [0, 1] with the following formula.\n"
"  Let v be (r, g, b, h, s, v, 1).\n"
"  Let d_0 be the dot product of v and coefficients 0-6.\n"
"  Let d_1 be the dot product of v and coefficients 7-13.\n"
"  Let s_n be 1 / (1 + exp(-d_n)), for n in {0, 1}\n"
"  Then, the scalar is s_0s_1/(s_0 + s_1 - s_0s_1).\n"
"\n"
"Arguments:\n"
"  logger  --\n"
"  img     -- device vector containing RGB values, stored as 3x uint8\n"
"  n       -- pixel count\n"
"  coeffs  --\n"
"  heatmap -- device vector containing scalars, stored as float32\n";

PyObject*
heatmap_rgbhsv_lr1(PyObject *, PyObject *args)
{
  PyObject *arg_logger;
  PyObject *arg_capsule_img_rgb;
  PyObject *arg_capsule_coeffs;
  PyObject *arg_capsule_stats;
  PyObject *arg_capsule_heatmap;
  size_t arg_n;

  if (!PyArg_ParseTuple(args, "OOnOOO", &arg_logger, &arg_capsule_img_rgb, &arg_n, &arg_capsule_stats, &arg_capsule_coeffs, &arg_capsule_heatmap))
  {
      return NULL;
  }

  DeviceVector* img = device_vector_from_capsule(arg_capsule_img_rgb);
  DeviceVector* stats = device_vector_from_capsule(arg_capsule_stats);
  DeviceVector* coeffs = device_vector_from_capsule(arg_capsule_coeffs);
  DeviceVector* heatmap = device_vector_from_capsule(arg_capsule_heatmap);

  if (img == nullptr || heatmap == nullptr || stats == nullptr || coeffs == nullptr)
  {
    PyObject_CallMethod(arg_logger, "warning", "s", "Invalid device vector.");  
    return NULL;
  }

  cuda::rgb_u8_t* img_data = img->ptr<cuda::rgb_u8_t>();
  float* heatmap_data = heatmap->ptr<float>();
  float* stats_data = stats->ptr<float>();
  float* coeffs_data = coeffs->ptr<float>();
  
  cuda::heatmap_rgbhsv_lr1(img_data, arg_n, stats_data, coeffs_data, heatmap_data);

  Py_INCREF(Py_None);
  return Py_None;
}

PyObject*
heatmap_rgbhsv_lr2(PyObject *, PyObject *args)
{
  PyObject *arg_logger;
  PyObject *arg_capsule_img_rgb;
  PyObject *arg_capsule_coeffs;
  PyObject *arg_capsule_stats;
  PyObject *arg_capsule_heatmap;
  size_t arg_n;

  if (!PyArg_ParseTuple(args, "OOnOOO", &arg_logger, &arg_capsule_img_rgb, &arg_n, &arg_capsule_stats, &arg_capsule_coeffs, &arg_capsule_heatmap))
  {
      return NULL;
  }

  DeviceVector* img = device_vector_from_capsule(arg_capsule_img_rgb);
  DeviceVector* coeffs = device_vector_from_capsule(arg_capsule_coeffs);
  DeviceVector* stats = device_vector_from_capsule(arg_capsule_stats);
  DeviceVector* heatmap = device_vector_from_capsule(arg_capsule_heatmap);

  if (img == nullptr || heatmap == nullptr || stats == nullptr || coeffs == nullptr)
  {
    PyObject_CallMethod(arg_logger, "warning", "s", "Invalid device vector.");  
    return NULL;
  }

  cuda::rgb_u8_t* img_data = img->ptr<cuda::rgb_u8_t>();
  float* heatmap_data = heatmap->ptr<float>();
  float* stats_data = stats->ptr<float>();
  float* coeffs_data = coeffs->ptr<float>();
  
  cuda::heatmap_rgbhsv_lr2(img_data, arg_n, stats_data, coeffs_data, heatmap_data);

  Py_INCREF(Py_None);
  return Py_None;
}


PyObject*
heatmap_rgbhsv_binned_lr(PyObject *, PyObject *args)
{
  PyObject *arg_logger;
  PyObject *arg_capsule_img_rgb;
  PyObject *arg_capsule_coeffs;
  size_t arg_n_bins_per_coef;
  PyObject *arg_capsule_heatmap;
  size_t arg_n;

  if (!PyArg_ParseTuple(args, "OOnOnO", &arg_logger, &arg_capsule_img_rgb, &arg_n, &arg_capsule_coeffs, &arg_n_bins_per_coef, &arg_capsule_heatmap))
  {
      return NULL;
  }

  DeviceVector* img = device_vector_from_capsule(arg_capsule_img_rgb);
  DeviceVector* coeffs = device_vector_from_capsule(arg_capsule_coeffs);
  DeviceVector* heatmap = device_vector_from_capsule(arg_capsule_heatmap);

  if (img == nullptr || heatmap == nullptr || coeffs == nullptr)
  {
    PyObject_CallMethod(arg_logger, "warning", "s", "Invalid device vector.");  
    return NULL;
  }

  cuda::rgb_u8_t* img_data = img->ptr<cuda::rgb_u8_t>();
  float* heatmap_data = heatmap->ptr<float>();
  float* coeffs_data = coeffs->ptr<float>();
  
  cuda::heatmap_rgbhsv_binned_lr(img_data, arg_n, coeffs_data, arg_n_bins_per_coef, heatmap_data);

  Py_INCREF(Py_None);
  return Py_None;
}

PyObject*
heatmap_rgbhsv_gmlvq(PyObject *, PyObject *args)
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
  
  cuda::heatmap_rgbhsv_gmlvq(img_data, arg_n, mat_data, protos_data, stats_data, heatmap_data);

  Py_INCREF(Py_None);
  return Py_None;
}

PyObject*
heatmap_rgbhsv_hue(PyObject *, PyObject *args)
{
  PyObject *arg_logger;
  PyObject *arg_capsule_img_rgb;
  PyObject *arg_capsule_heatmap;
  size_t arg_n;

  if (!PyArg_ParseTuple(args, "OOnO", &arg_logger, &arg_capsule_img_rgb, &arg_n, &arg_capsule_heatmap))
  {
      return NULL;
  }

  DeviceVector* img = device_vector_from_capsule(arg_capsule_img_rgb);
  DeviceVector* heatmap = device_vector_from_capsule(arg_capsule_heatmap);

  if (img == nullptr || heatmap == nullptr)
  {
    PyObject_CallMethod(arg_logger, "warning", "s", "Invalid device vector.");  
    return NULL;
  }

  cuda::rgb_u8_t* img_data = img->ptr<cuda::rgb_u8_t>();
  float* heatmap_data = heatmap->ptr<float>();
  
  cuda::heatmap_rgbhsv_hue(img_data, arg_n, heatmap_data);

  Py_INCREF(Py_None);
  return Py_None;
}