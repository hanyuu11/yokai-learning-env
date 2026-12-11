cmake_minimum_required(VERSION 3.18)
project(yokai-learning-env VERSION 0.1.0 LANGUAGES CXX)

set(YOKAI_STANDALONE OFF)
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(YOKAI_STANDALONE ON)
endif()

add_library(yokai-learning-env STATIC yokai_lib/utils.cc yokai_lib/yokai.cc
    yokai_lib/observation.cc yokai_lib/observation_encoder.cc
    yokai_lib/observation_encoder_internal.cc yokai_lib/graph_encoder.cc
    yokai_lib/global_graph_encoder.cc yokai_lib/featurised_graph_encoder.cc
    yokai_lib/linear_encoder.cc yokai_lib/image_encoder.cc yokai_lib/action_encoder.cc)
add_library(yokai::env ALIAS yokai-learning-env)
target_compile_features(yokai-learning-env PUBLIC cxx_std_17)
target_include_directories(yokai-learning-env PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/yokai_lib)
set_target_properties(yokai-learning-env PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Pure C++ embedding requires neither Python nor pybind11.
option(YOKAI_BUILD_PYTHON "Build the pybind11 Python extension" ${YOKAI_STANDALONE})
option(YOKAI_BUILD_TESTS "Build Yokai tests" ${YOKAI_STANDALONE})
option(YOKAI_BUILD_EXAMPLES "Build Yokai examples" ${YOKAI_STANDALONE})
option(YOKAI_USE_BUNDLED_PYBIND11 "Allow the bundled pybind11 fallback" ON)

if(YOKAI_BUILD_PYTHON)
    find_package(Python 3.8 REQUIRED COMPONENTS Interpreter Development.Module)
    if(NOT TARGET pybind11::module)
        find_package(pybind11 2.10 CONFIG QUIET)
    endif()
    if(NOT TARGET pybind11::module)
        if(NOT YOKAI_USE_BUNDLED_PYBIND11 OR
           NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/pybind11/CMakeLists.txt")
            message(FATAL_ERROR
                "pybind11 >= 2.13 is required. Provide pybind11::module from the parent, "
                "set pybind11_DIR, or run git submodule update --init third_party/pybind11.")
        endif()
        add_subdirectory(third_party/pybind11 EXCLUDE_FROM_ALL)
    endif()
    pybind11_add_module(_yokai MODULE python/pybind.cc)
    target_link_libraries(_yokai PRIVATE yokai::env)
    # A complete importable package in the TOP-LEVEL build tree, including when
    # Yokai is included via add_subdirectory(). Keep configurations separate.
    set(YOKAI_PYTHON_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python" CACHE PATH
        "Root directory for the built Yokai Python package")
    get_filename_component(_yokai_python_root "${YOKAI_PYTHON_OUTPUT_DIRECTORY}"
        ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")
    if(CMAKE_CONFIGURATION_TYPES)
        string(APPEND _yokai_python_root "/$<CONFIG>")
    endif()
    set(_yokai_package_dir "${_yokai_python_root}/yokai_learning_env")
    set_target_properties(_yokai PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${_yokai_package_dir}"
        RUNTIME_OUTPUT_DIRECTORY "${_yokai_package_dir}")

    set(_yokai_package_files
        "${CMAKE_CURRENT_SOURCE_DIR}/yokai_learning_env/__init__.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/yokai_learning_env/__init__.pyi"
        "${CMAKE_CURRENT_SOURCE_DIR}/yokai_learning_env/_yokai.pyi"
        "${CMAKE_CURRENT_SOURCE_DIR}/yokai_learning_env/py.typed")
    # Run on every build so Python/stub edits are copied even without relinking.
    add_custom_target(yokai_python_package
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_yokai_package_dir}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${_yokai_package_files} "${_yokai_package_dir}"
        COMMENT "Synchronizing Yokai Python package"
        VERBATIM)
    add_dependencies(_yokai yokai_python_package)
    install(FILES ${_yokai_package_files} DESTINATION yokai_learning_env)
    install(TARGETS _yokai LIBRARY DESTINATION yokai_learning_env
                           RUNTIME DESTINATION yokai_learning_env)
endif()

if(YOKAI_BUILD_TESTS)
    enable_testing()
    add_executable(yokai_test tests/yokai_test.cc)
    target_link_libraries(yokai_test PRIVATE yokai::env)
    add_test(NAME yokai_rules COMMAND yokai_test)
    if(YOKAI_BUILD_PYTHON)
        add_test(NAME yokai_python
            COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${_yokai_python_root}"
                "${Python_EXECUTABLE}" -m unittest discover -s "${CMAKE_CURRENT_SOURCE_DIR}/tests" -p test_python.py)
        set_tests_properties(yokai_python PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
        add_test(NAME yokai_rule_regression
            COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${_yokai_python_root}"
                "${Python_EXECUTABLE}" -m unittest discover -s "${CMAKE_CURRENT_SOURCE_DIR}/tests" -p test_rules.py)
        set_tests_properties(yokai_rule_regression PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
        add_test(NAME yokai_pybind
            COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${_yokai_python_root}"
                "${Python_EXECUTABLE}" -m unittest discover -s "${CMAKE_CURRENT_SOURCE_DIR}/tests" -p test_pybind.py)
        set_tests_properties(yokai_pybind PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    endif()
endif()

if(YOKAI_BUILD_EXAMPLES)
    add_executable(yokai_rollout examples/rollout.cc)
    target_link_libraries(yokai_rollout PRIVATE yokai::env)
endif()
