cmake_minimum_required(VERSION 3.10)
project(TrafficSimulation)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(MPI REQUIRED)
find_package(OpenMP REQUIRED)

add_executable(traffic_simulation src/main.cpp)

target_link_libraries(traffic_simulation PRIVATE ${MPI_CXX_LIBRARIES} OpenMP::OpenMP_CXX)
include_directories(${MPI_CXX_INCLUDE_PATH})
