# Builds the Python extension module ddm, using scikit-build-core.
#
# This file is used by the build backend configured in ../pyproject.toml, and
# is not meant to be used directly. Use "pip install ." in the repository root
# to build and install the module.

cmake_minimum_required(VERSION 3.18...3.31)
project(${SKBUILD_PROJECT_NAME} VERSION ${SKBUILD_PROJECT_VERSION} LANGUAGES CXX)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module NumPy)

python_add_library(ddm MODULE WITH_SOABI
    ddmmodule.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/ddm_fpt_lib.cpp)
target_link_libraries(ddm PRIVATE Python::NumPy)
target_compile_features(ddm PRIVATE cxx_std_11)
target_compile_definitions(ddm PRIVATE
    DDM_VERSION="${SKBUILD_PROJECT_VERSION_FULL}"
    # built against NumPy 2, but also runs with NumPy >= 1.22
    NPY_TARGET_VERSION=NPY_1_22_API_VERSION)

install(TARGETS ddm LIBRARY DESTINATION .)
