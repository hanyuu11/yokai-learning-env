cmake_minimum_required(VERSION 3.12)
project(yokai-learning-env VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(yokai-learning-env STATIC src/utils.cc src/yokai.cc)
add_library(yokai::env ALIAS yokai-learning-env)
target_compile_features(yokai-learning-env PUBLIC cxx_std_17)
target_include_directories(yokai-learning-env PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(yokai-learning-env PROPERTIES POSITION_INDEPENDENT_CODE ON)

option(YOKAI_BUILD_PYTHON "Build the native library for the Python wrapper" ON)
if(YOKAI_BUILD_PYTHON)
    add_library(yokai_native SHARED src/c_api.cc)
    target_link_libraries(yokai_native PRIVATE yokai::env)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(yokai_test tests/yokai_test.cc)
    target_link_libraries(yokai_test PRIVATE yokai::env)
    add_test(NAME yokai_rules COMMAND yokai_test)
    if(YOKAI_BUILD_PYTHON)
        find_package(Python3 3.8 QUIET COMPONENTS Interpreter)
        if(Python3_Interpreter_FOUND)
            add_test(NAME yokai_python
                COMMAND ${CMAKE_COMMAND} -E env
                    "YOKAI_NATIVE_LIBRARY=$<TARGET_FILE:yokai_native>"
                    "${Python3_EXECUTABLE}" -m unittest discover -s tests -p test_python.py)
            set_tests_properties(yokai_python PROPERTIES
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        endif()
    endif()
endif()

add_executable(yokai_rollout examples/rollout.cc)
target_link_libraries(yokai_rollout PRIVATE yokai::env)
