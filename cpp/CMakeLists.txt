cmake_minimum_required(VERSION 3.18)
project(smilekit_core CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

find_package(Threads REQUIRED)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

add_library(smilekit_lib STATIC src/black76.cpp src/heston.cpp src/mc.cpp src/calibrate.cpp)
target_include_directories(smilekit_lib PUBLIC include)
set_target_properties(smilekit_lib PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(smilekit_lib PUBLIC Threads::Threads)
target_compile_options(smilekit_lib PRIVATE -Wall -Wextra)

pybind11_add_module(_core src/bindings.cpp)
target_link_libraries(_core PRIVATE smilekit_lib)
set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../smilekit)

enable_testing()
add_executable(test_core tests/test_core.cpp)
target_link_libraries(test_core PRIVATE smilekit_lib)
add_test(NAME test_core COMMAND test_core)
