cmake_minimum_required(VERSION 3.16)

project(paca
    VERSION 4.0.0
    DESCRIPTION "PACA — High-speed lossless general-purpose compression codec with ARM64 micro-JIT"
    LANGUAGES C
)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(PACA_BUILD_CLI "Build the standalone paca CLI executable" ON)
option(PACA_BUILD_SHARED "Build the libpaca shared library" ON)
option(PACA_BUILD_STATIC "Build the libpaca static library" OFF)
option(PACA_BUILD_TESTS "Build C++17 binding test executable" OFF)
option(PACA_PORTABLE "Build portable binaries without host-specific -march=native / -mcpu=native" OFF)

# Portable CPU tuning flags (override via -DPACA_CPU_FLAGS="...")
if(NOT DEFINED PACA_CPU_FLAGS)
    if(MSVC)
        set(PACA_CPU_FLAGS "")
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64|AARCH64)$")
        if(PACA_PORTABLE)
            set(PACA_CPU_FLAGS "")
        else()
            set(PACA_CPU_FLAGS "-mcpu=native")
        endif()
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        if(PACA_PORTABLE)
            set(PACA_CPU_FLAGS "-msse4.2")
        else()
            set(PACA_CPU_FLAGS "-march=native")
        endif()
    else()
        set(PACA_CPU_FLAGS "")
    endif()
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(MSVC)
    set(CMAKE_C_EXTENSIONS OFF)
else()
    set(CMAKE_C_EXTENSIONS ON)
endif()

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

if(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64|AARCH64)$")
    enable_language(ASM)
    list(APPEND PACA_CODEC_SRCS "${CMAKE_CURRENT_SOURCE_DIR}/codec/paca_turbo_arm64.S")
endif()

if(MSVC)
    set(PACA_COMMON_COMPILE_OPTS
        $<$<NOT:$<CONFIG:Debug>>:/O2>
        /W3
        /std:c11
        /D_CRT_SECURE_NO_WARNINGS
    )
    set(PACA_JIT_EXTRA_OPTS "")
    set(PACA_CORE_EXTRA_OPTS "")
else()
    set(PACA_COMMON_COMPILE_OPTS
        $<$<NOT:$<CONFIG:Debug>>:-O3>
        -Wall
        -Wextra
    )
    set(PACA_JIT_EXTRA_OPTS -Wno-unused-function)
    set(PACA_CORE_EXTRA_OPTS -Wshadow)
endif()

if(PACA_CPU_FLAGS)
    separate_arguments(PACA_CPU_FLAGS_LIST NATIVE_COMMAND "${PACA_CPU_FLAGS}")
    list(APPEND PACA_COMMON_COMPILE_OPTS ${PACA_CPU_FLAGS_LIST})
endif()

# Platform link libraries (libm and pthreads are Unix-only)
set(PACA_EXTRA_LIBS "")
if(UNIX)
    find_package(Threads REQUIRED)
    list(APPEND PACA_EXTRA_LIBS m Threads::Threads)
endif()

# Compile JIT sources once into an object library
add_library(paca_jit_obj OBJECT ${PACA_JIT_SRCS})
set_target_properties(paca_jit_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(paca_jit_obj PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/compiler")
target_compile_options(paca_jit_obj PRIVATE ${PACA_COMMON_COMPILE_OPTS} ${PACA_JIT_EXTRA_OPTS})

# On Unix, compile codec core once and share objects across shared/static/CLI targets.
# On Windows, compile codec sources directly per target so PACA_BUILD_DLL / PACA_STATIC
# apply cleanly to every translation unit without dllexport/dllimport mismatches.
if(NOT WIN32)
    add_library(paca_core_obj OBJECT ${PACA_CODEC_SRCS})
    set_target_properties(paca_core_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(paca_core_obj PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/codec"
        "${CMAKE_CURRENT_SOURCE_DIR}/compiler"
    )
    target_compile_options(paca_core_obj PRIVATE ${PACA_COMMON_COMPILE_OPTS} ${PACA_CORE_EXTRA_OPTS})
endif()

set(PACA_EXPORT_TARGETS "")

if(PACA_BUILD_SHARED)
    if(WIN32)
        add_library(paca SHARED
            ${PACA_CODEC_SRCS}
            $<TARGET_OBJECTS:paca_jit_obj>
        )
        target_compile_definitions(paca PRIVATE PACA_BUILD_DLL)
        target_compile_options(paca PRIVATE ${PACA_COMMON_COMPILE_OPTS} ${PACA_CORE_EXTRA_OPTS})
        target_include_directories(paca PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/compiler")
        set_target_properties(paca PROPERTIES
            WINDOWS_EXPORT_ALL_SYMBOLS ON
            PDB_NAME paca_dll
        )
    else()
        add_library(paca SHARED
            $<TARGET_OBJECTS:paca_core_obj>
            $<TARGET_OBJECTS:paca_jit_obj>
        )
    endif()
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
    if(WIN32)
        add_library(paca_static STATIC
            ${PACA_CODEC_SRCS}
            $<TARGET_OBJECTS:paca_jit_obj>
        )
        target_compile_definitions(paca_static PUBLIC PACA_STATIC)
        target_compile_options(paca_static PRIVATE ${PACA_COMMON_COMPILE_OPTS} ${PACA_CORE_EXTRA_OPTS})
        target_include_directories(paca_static PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/compiler")
        if(PACA_BUILD_SHARED)
            set(PACA_STATIC_OUTPUT_NAME paca_static)
        else()
            set(PACA_STATIC_OUTPUT_NAME paca)
        endif()
    else()
        add_library(paca_static STATIC
            $<TARGET_OBJECTS:paca_core_obj>
            $<TARGET_OBJECTS:paca_jit_obj>
        )
        set(PACA_STATIC_OUTPUT_NAME paca)
    endif()
    add_library(paca::paca_static ALIAS paca_static)
    set_target_properties(paca_static PROPERTIES
        OUTPUT_NAME "${PACA_STATIC_OUTPUT_NAME}"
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
    if(WIN32 AND PACA_BUILD_SHARED)
        add_executable(paca_cli "${CMAKE_CURRENT_SOURCE_DIR}/codec/paca_cli.c")
        target_compile_options(paca_cli PRIVATE ${PACA_COMMON_COMPILE_OPTS} ${PACA_CORE_EXTRA_OPTS})
        target_link_libraries(paca_cli PRIVATE paca)
    elseif(WIN32)
        add_executable(paca_cli
            "${CMAKE_CURRENT_SOURCE_DIR}/codec/paca_cli.c"
            ${PACA_CODEC_SRCS}
            $<TARGET_OBJECTS:paca_jit_obj>
        )
        target_compile_definitions(paca_cli PRIVATE PACA_STATIC)
        target_include_directories(paca_cli PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/codec"
            "${CMAKE_CURRENT_SOURCE_DIR}/compiler"
        )
        target_compile_options(paca_cli PRIVATE ${PACA_COMMON_COMPILE_OPTS} ${PACA_CORE_EXTRA_OPTS})
    else()
        add_executable(paca_cli
            "${CMAKE_CURRENT_SOURCE_DIR}/codec/paca_cli.c"
            $<TARGET_OBJECTS:paca_core_obj>
            $<TARGET_OBJECTS:paca_jit_obj>
        )
        target_include_directories(paca_cli PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/codec"
            "${CMAKE_CURRENT_SOURCE_DIR}/compiler"
        )
        target_compile_options(paca_cli PRIVATE ${PACA_COMMON_COMPILE_OPTS} ${PACA_CORE_EXTRA_OPTS})
        target_link_libraries(paca_cli PRIVATE ${PACA_EXTRA_LIBS})
    endif()
    set_target_properties(paca_cli PROPERTIES
        OUTPUT_NAME paca
        PDB_NAME paca_cli
    )
endif()

if(PACA_BUILD_TESTS AND PACA_BUILD_SHARED)
    enable_language(CXX)
    enable_testing()
    add_executable(paca_test_cpp "${CMAKE_CURRENT_SOURCE_DIR}/bindings/cpp/test_cpp.cpp")
    set_target_properties(paca_test_cpp PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    if(MSVC)
        target_compile_options(paca_test_cpp PRIVATE /W3)
    else()
        target_compile_options(paca_test_cpp PRIVATE -Wall -Wextra)
    endif()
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
