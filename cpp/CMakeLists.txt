cmake_minimum_required(VERSION 3.18)
project(thermal_detect CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ONNX Runtime: use the official prebuilt release (headers + shared library), downloaded at configure time.
set(ORT_VERSION "1.32.0" CACHE STRING "ONNX Runtime release to download")
include(FetchContent)
FetchContent_Declare(onnxruntime
  URL https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(onnxruntime)
add_library(onnxruntime SHARED IMPORTED)
set_target_properties(onnxruntime PROPERTIES
  IMPORTED_LOCATION ${onnxruntime_SOURCE_DIR}/lib/libonnxruntime.so
  INTERFACE_INCLUDE_DIRECTORIES ${onnxruntime_SOURCE_DIR}/include)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio)

add_executable(thermal_detect src/main.cpp src/detector.cpp)
target_include_directories(thermal_detect PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(thermal_detect PRIVATE onnxruntime ${OpenCV_LIBS})
target_compile_options(thermal_detect PRIVATE -Wall -Wextra -O3)
# find libonnxruntime.so next to the build without LD_LIBRARY_PATH
set_target_properties(thermal_detect PROPERTIES BUILD_RPATH ${onnxruntime_SOURCE_DIR}/lib)
