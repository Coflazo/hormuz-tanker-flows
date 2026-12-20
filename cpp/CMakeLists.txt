cmake_minimum_required(VERSION 3.24)
project(hormuz_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

include(FetchContent)
FetchContent_Declare(eigen
  URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
  URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
cmake_policy(SET CMP0169 OLD)  # header-only: we want the sources, not Eigen's own build
FetchContent_Populate(eigen)

find_package(OpenMP REQUIRED)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

add_library(hormuz STATIC src/cfar.cpp src/kalman.cpp src/filters.cpp src/inference.cpp)
target_include_directories(hormuz PUBLIC include ${eigen_SOURCE_DIR})
target_link_libraries(hormuz PUBLIC OpenMP::OpenMP_CXX)
if(MSVC)
  target_compile_options(hormuz PUBLIC /W4 /permissive- /EHsc /bigobj)
  set_property(TARGET hormuz PROPERTY POSITION_INDEPENDENT_CODE ON)
else()
  target_compile_options(hormuz PUBLIC -Wall -Wextra -O3)
  set_property(TARGET hormuz PROPERTY POSITION_INDEPENDENT_CODE ON)
endif()

pybind11_add_module(hormuz_core src/bindings.cpp)
target_link_libraries(hormuz_core PRIVATE hormuz)

add_executable(test_core tests/test_core.cpp)
target_link_libraries(test_core PRIVATE hormuz)

set_target_properties(hormuz_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../python LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_SOURCE_DIR}/../python)
