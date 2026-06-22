cmake_minimum_required(VERSION 3.15)
project(mc_pricer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Monte Carlo is compute-heavy, so build optimized by default.
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(pricer src/main.cpp)
target_include_directories(pricer PRIVATE src)
