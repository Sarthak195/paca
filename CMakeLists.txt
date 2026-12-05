cmake_minimum_required(VERSION 3.16)

project(paca
    VERSION 3.0.0
    DESCRIPTION "PACA — High-speed lossless general-purpose compression codec with ARM64 micro-JIT"
    LANGUAGES C
)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(PACA_BUILD_CLI "Build the standalone paca CLI executable" ON)
option(PACA_BUILD_SHARED "Build the libpaca shared library" ON)
option(PACA_BUILD_STATIC "Build the libpaca static library" OFF)
option(PACA_BUILD_TESTS "Build C++17 binding test executable" OFF)

# Portable CPU tuning flags (override via -DPACA_CPU_FLAGS="...")
if(NOT DEFINED PACA_CPU_FLAGS)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64|AARCH64)$")
        set(PACA_CPU_FLAGS "-mcpu=native")
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        set(PACA_CPU_FLAGS "-march=native")
    else()
        set(PACA_CPU_FLAGS "")
    endif()
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)

# Micro-JIT compiler library sources
set(PACA_JIT_SRCS
    "${CMAKE_CURRENT_SOURCE_DIR}/compiler/paca_ir.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/compiler/arm64_emit.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/compiler/jit_compiler.c"
)

# Codec core sources (automatically picks up all codec/*.c modules except CLI)
file(GLOB PACA_CODEC_SRCS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/codec/*.c"
)
list(FILTER PACA_CODEC_SRCS EXCLUDE REGEX ".*/paca_cli\\.c$")

set(PACA_COMMON_COMPILE_OPTS
    -O3
    -Wall
    -Wextra
)
if(PACA_CPU_FLAGS)
    separate_arguments(PACA_CPU_FLAGS_LIST NATIVE_COMMAND "${PACA_CPU_FLAGS}")
    list(APPEND PACA_COMMON_COMPILE_OPTS ${PACA_CPU_FLAGS_LIST})
endif()

# Compile JIT + codec sources once with PIC into object libraries
add_library(paca_jit_obj OBJECT ${PACA_JIT_SRCS})
set_target_properties(paca_jit_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(paca_jit_obj PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/compiler")
target_compile_options(paca_jit_obj PRIVATE ${PACA_COMMON_COMPILE_OPTS} -Wno-unused-function)

add_library(paca_core_obj OBJECT ${PACA_CODEC_SRCS})
set_target_properties(paca_core_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(paca_core_obj PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/codec"
    "${CMAKE_CURRENT_SOURCE_DIR}/compiler"
)
target_compile_options(paca_core_obj PRIVATE ${PACA_COMMON_COMPILE_OPTS} -Wshadow)

set(PACA_EXTRA_LIBS "")
if(NOT WIN32)
    list(APPEND PACA_EXTRA_LIBS m)
endif()

set(PACA_EXPORT_TARGETS "")

if(PACA_BUILD_SHARED)
    add_library(paca SHARED
        $<TARGET_OBJECTS:paca_core_obj>
        $<TARGET_OBJECTS:paca_jit_obj>
    )
    add_library(paca::paca ALIAS paca)
    set_target_properties(paca PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
        MACOSX_RPATH ON
        INSTALL_NAME_DIR "@rpath"
        PUBLIC_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/codec/paca.h"
    )
    target_include_directories(paca PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/codec>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/bindings/cpp>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    target_link_libraries(paca PRIVATE ${PACA_EXTRA_LIBS})
    list(APPEND PACA_EXPORT_TARGETS paca)
endif()

if(PACA_BUILD_STATIC)
    add_library(paca_static STATIC
        $<TARGET_OBJECTS:paca_core_obj>
        $<TARGET_OBJECTS:paca_jit_obj>
    )
    add_library(paca::paca_static ALIAS paca_static)
    set_target_properties(paca_static PROPERTIES
        OUTPUT_NAME paca
        PUBLIC_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/codec/paca.h"
    )
    target_include_directories(paca_static PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/codec>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/bindings/cpp>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    target_link_libraries(paca_static PRIVATE ${PACA_EXTRA_LIBS})
    list(APPEND PACA_EXPORT_TARGETS paca_static)
endif()

if(PACA_BUILD_CLI)
    add_executable(paca_cli
        "${CMAKE_CURRENT_SOURCE_DIR}/codec/paca_cli.c"
        $<TARGET_OBJECTS:paca_core_obj>
        $<TARGET_OBJECTS:paca_jit_obj>
    )
    set_target_properties(paca_cli PROPERTIES OUTPUT_NAME paca)
    target_include_directories(paca_cli PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/codec"
        "${CMAKE_CURRENT_SOURCE_DIR}/compiler"
    )
    target_compile_options(paca_cli PRIVATE ${PACA_COMMON_COMPILE_OPTS} -Wshadow)
    target_link_libraries(paca_cli PRIVATE ${PACA_EXTRA_LIBS})
endif()

if(PACA_BUILD_TESTS AND PACA_BUILD_SHARED)
    enable_language(CXX)
    enable_testing()
    add_executable(paca_test_cpp "${CMAKE_CURRENT_SOURCE_DIR}/bindings/cpp/test_cpp.cpp")
    set_target_properties(paca_test_cpp PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_link_libraries(paca_test_cpp PRIVATE paca)
    add_test(NAME paca_cpp_binding COMMAND paca_test_cpp)
endif()

# pkg-config metadata
set(PREFIX "${CMAKE_INSTALL_PREFIX}")
set(LIBDIR "${CMAKE_INSTALL_FULL_LIBDIR}")
set(INCLUDEDIR "${CMAKE_INSTALL_FULL_INCLUDEDIR}")
set(VERSION "${PROJECT_VERSION}")
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/paca.pc.in"
    "${CMAKE_CURRENT_BINARY_DIR}/paca.pc"
    @ONLY
)

# CMake package config
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/pacaConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/pacaConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/paca"
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/pacaConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

# Install rules
if(PACA_EXPORT_TARGETS)
    install(TARGETS ${PACA_EXPORT_TARGETS}
        EXPORT pacaTargets
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
        PUBLIC_HEADER DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )
    install(EXPORT pacaTargets
        FILE pacaTargets.cmake
        NAMESPACE paca::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/paca"
    )
endif()

if(PACA_BUILD_CLI)
    install(TARGETS paca_cli
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
endif()

install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/codec/paca.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/bindings/cpp/paca.hpp"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/paca.pc"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/pacaConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/pacaConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/paca"
)
