cmake_minimum_required(VERSION 3.15)
project(mc_pricer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Ejecutable (Fases 1-3)
add_executable(pricer src/main.cpp)
target_include_directories(pricer PRIVATE src)

# Modulo de Python (Fase 4) via pybind11
find_package(pybind11 REQUIRED)
pybind11_add_module(mc_cpp bindings/bindings.cpp)
target_include_directories(mc_cpp PRIVATE src)
set_target_properties(mc_cpp PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/python)
