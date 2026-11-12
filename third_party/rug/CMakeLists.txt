cmake_minimum_required(VERSION 3.24 FATAL_ERROR)
project(cmake_and_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

find_package(Python3 REQUIRED COMPONENTS Interpreter Development NumPy)
find_package(CUDAToolkit REQUIRED)

if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
  # The simulator's analyzer imports the module from here
  set_property(CACHE CMAKE_INSTALL_PREFIX PROPERTY VALUE "${CMAKE_CURRENT_SOURCE_DIR}/../../analyzer/models/architectures/alvq")
endif()

if(MSVC)
  set(CMAKE_CXX_FLAGS "/O2 /W3 /EHsc")
  set(CMAKE_CXX_FLAGS_DEBUG "/O2 /W3 /EHsc /Zi")
  # CCCL (cub/thrust) requires the standard conforming MSVC preprocessor
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=/Zc:preprocessor")
else()
  set(CMAKE_CXX_FLAGS "-O3 -Wall -Wfatal-errors")
  set(CMAKE_CXX_FLAGS_DEBUG "-O3 -Wall -g -Wfatal-errors")
endif()

file(GLOB CUDA_SRC_FILES cuda/*.c*)
file(GLOB PYTHON_BINDINGS_SRC_FILES python-bindings/*.c*)

add_library(digiagro-python SHARED
  ${PYTHON_BINDINGS_SRC_FILES}
  ${CUDA_SRC_FILES})

set_target_properties(digiagro-python PROPERTIES CUDA_ARCHITECTURES "native")

# Python3::Module only links libpython where required (Windows), not on Linux
target_link_libraries(digiagro-python Python3::Module CUDA::nppig CUDA::nppif CUDA::nppim)

target_include_directories(digiagro-python PRIVATE ${Python3_INCLUDE_DIRS} ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES} ${Python3_NumPy_INCLUDE_DIRS})

set_target_properties(digiagro-python PROPERTIES PREFIX "")
set_target_properties(digiagro-python PROPERTIES OUTPUT_NAME "digiagro")

if(WIN32)
  # Python on Windows only imports extension modules with the .pyd suffix
  set_target_properties(digiagro-python PROPERTIES SUFFIX ".pyd")
else()
  set_target_properties(digiagro-python PROPERTIES SUFFIX ".so")
endif()

# Install only the module itself (not the Windows import library)
install(FILES $<TARGET_FILE:digiagro-python> DESTINATION .)

if(WIN32)
  # Python >= 3.8 ignores PATH when resolving DLL dependencies, so ship the
  # NPP DLLs next to the .pyd (CUDA 13 moved them to bin/x64)
  file(GLOB NPP_DLLS
    "${CUDAToolkit_BIN_DIR}/npp*64_*.dll"
    "${CUDAToolkit_BIN_DIR}/x64/npp*64_*.dll")
  list(FILTER NPP_DLLS INCLUDE REGEX "npp(c|ig|if|im)64_")
  install(FILES ${NPP_DLLS} DESTINATION .)
endif()
