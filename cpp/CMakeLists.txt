cmake_minimum_required(VERSION 3.16)
project(smoothness CXX)

# The player that kicks, and MuJoCo, come from the robot's own repository.
add_subdirectory(../third_party/g1-penalty-kick/cpp player EXCLUDE_FROM_ALL)

add_executable(smoothness smoothness.cpp)
target_link_libraries(smoothness player)
target_compile_features(smoothness PRIVATE cxx_std_17)
target_compile_options(smoothness PRIVATE -Wall -Wextra)
