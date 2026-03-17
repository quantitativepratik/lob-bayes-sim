cmake_minimum_required(VERSION 3.16)
project(lob_bayes_sim VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---- Compiler flags ----
if(MSVC)
    add_compile_options(/W4 /O2)
else()
    add_compile_options(-Wall -Wextra -O3 -march=native)
endif()

# ---- Threading ----
find_package(Threads REQUIRED)

# ---- Include dirs ----
include_directories(${PROJECT_SOURCE_DIR}/include)

# ---- Library target ----
add_library(lob_core STATIC
    src/lob.cpp
    src/simulator.cpp
    src/bayesian.cpp
    src/risk.cpp
)
target_link_libraries(lob_core PUBLIC Threads::Threads)

# ---- Main executable ----
add_executable(lob_sim src/main.cpp)
target_link_libraries(lob_sim PRIVATE lob_core)

# ---- Benchmarks ----
option(BUILD_BENCHMARKS "Build benchmark suite" ON)
if(BUILD_BENCHMARKS)
    add_executable(bench_main benchmarks/bench_main.cpp)
    target_link_libraries(bench_main PRIVATE lob_core)
endif()

# ---- Examples ----
option(BUILD_EXAMPLES "Build examples" ON)
if(BUILD_EXAMPLES)
    add_executable(example_sweep    examples/example_param_sweep.cpp)
    add_executable(example_strategy examples/example_custom_strategy.cpp)
    foreach(ex example_sweep example_strategy)
        target_link_libraries(${ex} PRIVATE lob_core)
    endforeach()
endif()

# ---- Tests ----
option(BUILD_TESTS "Build unit tests" ON)
if(BUILD_TESTS)
    enable_testing()
    add_executable(test_lob      tests/test_lob.cpp)
    add_executable(test_simulator tests/test_simulator.cpp)
    add_executable(test_bayesian tests/test_bayesian.cpp)
    add_executable(test_risk     tests/test_risk.cpp)

    foreach(t test_lob test_simulator test_bayesian test_risk)
        target_link_libraries(${t} PRIVATE lob_core)
        add_test(NAME ${t} COMMAND ${t})
    endforeach()
endif()

# ---- Install ----
install(TARGETS lob_sim DESTINATION bin)
install(DIRECTORY include/ DESTINATION include/lob_bayes_sim)
