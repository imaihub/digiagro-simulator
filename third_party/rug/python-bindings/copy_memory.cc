#include "include/definitions.h"

#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL AN_ARRAY_API
#include <numpy/arrayobject.h>

char const* copy_memory_docstr =
"Copy memory between numpy and device arrays.\n"
"\n"
"Arguments:\n"
"  logger --\n"
"  dst    -- destination array\n"
"  src    -- source array\n"
"  n      -- byte count\n";


PyObject*
copy_memory(PyObject *, PyObject *args)
{
  PyObject *arg_logger;
  PyObject *arg_dst;
  PyObject *arg_src;
  size_t n_bytes;

  if (!PyArg_ParseTuple(args, "OOOn", &arg_logger, &arg_dst, &arg_src, &n_bytes))
  {
      return NULL;
  }

  bool is_dst_valid = false;
  bool is_src_valid = false;
  bool is_dst_device = false;
  bool is_src_device = false;

  DeviceVector* src_device = nullptr;
  DeviceVector* dst_device = nullptr;

  void* src_data = nullptr;
  void* dst_data = nullptr;

  if (PyCapsule_CheckExact(arg_dst))
  {
    is_dst_valid = true;
    is_dst_device = true;

    dst_device = device_vector_from_capsule(arg_dst);

    if (dst_device->n_bytes() < n_bytes)
    {
      PyObject_CallMethod(arg_logger, "warning", "s", "Destination device array not large enough");
      return NULL;
    }

    dst_data = dst_device->ptr<void>();
  }

  if (PyCapsule_CheckExact(arg_src))
  {
    is_src_valid = true;
    is_src_device = true;

    src_device = device_vector_from_capsule(arg_src);

    if (src_device->n_bytes() < n_bytes)
    {
      PyObject_CallMethod(arg_logger, "warning", "s", "Source device array not large enough");
      return NULL;
    }

    src_data = src_device->ptr<void>();
  }

  PyArrayObject* src_npy = reinterpret_cast<PyArrayObject*>(arg_src);
  PyArrayObject* dst_npy = reinterpret_cast<PyArrayObject*>(arg_dst);

  if (!is_dst_valid && PyArray_Check(arg_dst))
  {
    if (!PyArray_ISCONTIGUOUS(dst_npy))
    {
      PyObject_CallMethod(arg_logger, "warning", "s", "Destination numpy array not contiguous");
      return NULL;
    }

    if ((size_t)PyArray_NBYTES(dst_npy) < n_bytes)
    {
      PyObject_CallMethod(arg_logger, "warning", "s", "Destination numpy array not large enough");      
    }

    dst_data = PyArray_DATA(dst_npy);
    is_dst_valid = true;
  }

  if (!is_src_valid && PyArray_Check(arg_src))
  {
    if (!PyArray_ISCONTIGUOUS(src_npy))
    {
      PyObject_CallMethod(arg_logger, "warning", "s", "Source numpy array not contiguous");
      return NULL;
    }

    if ((size_t)PyArray_NBYTES(src_npy) < n_bytes)
    {
      PyObject_CallMethod(arg_logger, "warning", "s", "Source numpy array not large enough");
    }

    src_data = PyArray_DATA(src_npy);
    is_src_valid = true;    
  } 

  if (!is_dst_valid || !is_src_valid)
  {
    PyObject_CallMethod(arg_logger, "warning", "s", "Destination or source not a valid object");  
    return NULL;
  }

  if (is_dst_device)
  {
    if (is_src_device)
    {
      PyObject_CallMethod(arg_logger, "info", "s", "Copying from device to device");  

      if (dst_data == src_data)
      {
        Py_INCREF(Py_None);
        return Py_None;  
      }    

      dst_device->copy_from_device(src_data, n_bytes);
    }
    else
    {
      PyObject_CallMethod(arg_logger, "info", "s", "Copying from host to device");  

      dst_device->copy_from_host(src_data, n_bytes);
    }
  }
  else
  {
    if (is_src_device)
    {
      PyObject_CallMethod(arg_logger, "info", "s", "Copying from device to host");  

      src_device->copy_to_host(dst_data, n_bytes);
    }
    else
    {
      PyObject_CallMethod(arg_logger, "info", "s", "Copying from host to host");  

      if (dst_data == src_data)
      {
        Py_INCREF(Py_None);
        return Py_None;  
      }    

      memcpy(dst_data, src_data, n_bytes);
    }
  }

  Py_INCREF(Py_None);
  return Py_None;
}