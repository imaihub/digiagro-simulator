#include "include/definitions.h"

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL AN_ARRAY_API
#include <numpy/arrayobject.h>

#include <npp.h>

#include "../cuda/include/definitions.h"

PyObject*
feats_rgbhsv_cpu(PyObject *, PyObject *args)
{
  PyObject *arg_logger;
  PyObject *arg_img_rgb;
  PyObject *arg_out;

  if (!PyArg_ParseTuple(args, "OOO", &arg_logger, &arg_img_rgb, &arg_out))
  {
      return NULL;
  }

  PyArrayObject* in_npy = reinterpret_cast<PyArrayObject*>(arg_img_rgb);
  PyArrayObject* out_npy = reinterpret_cast<PyArrayObject*>(arg_out);

  if (!PyArray_ISCONTIGUOUS(in_npy))
  {
    PyObject_CallMethod(arg_logger, "warning", "s", "Image not contiguous");
    return NULL;
  }

  if (!PyArray_ISCONTIGUOUS(out_npy))
  {
    PyObject_CallMethod(arg_logger, "warning", "s", "Output not contiguous");
    return NULL;
  }

  cuda::rgb_u8_t* in = reinterpret_cast<cuda::rgb_u8_t*>(PyArray_DATA(in_npy));
  float* out = reinterpret_cast<float*>(PyArray_DATA(out_npy));
  
  npy_intp* dims = PyArray_DIMS(in_npy);
  
  int height = dims[0];
  int width = dims[1];

  feats_rgbhsv_cpu_impl(in, height * width, out);

  Py_INCREF(Py_None);
  return Py_None;
}