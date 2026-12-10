cmake_minimum_required(VERSION 3.28)
project(StarsNThings VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Vulkan REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)

find_path(MINIAUDIO_INCLUDE_DIR miniaudio.h REQUIRED)

add_executable(StarsNThings src/main.cpp src/sky.cpp src/chime.cpp)

target_include_directories(StarsNThings SYSTEM PRIVATE "${MINIAUDIO_INCLUDE_DIR}")
# miniaudio loads the system audio library at run time, hence CMAKE_DL_LIBS.
target_link_libraries(StarsNThings PRIVATE Vulkan::Vulkan glfw glm::glm ${CMAKE_DL_LIBS})

target_compile_definitions(StarsNThings PRIVATE
    VULKAN_HPP_NO_STRUCT_CONSTRUCTORS               # allow designated initializers
    VULKAN_HPP_HANDLE_ERROR_OUT_OF_DATE_AS_SUCCESS  # return it instead of throwing
)

# Compile the Slang shader to SPIR-V as part of the build.
find_program(SLANGC slangc HINTS "$ENV{VULKAN_SDK}/bin" REQUIRED)
set(SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/shaders.slang")
set(SHADER_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders.spv")
add_custom_command(
    OUTPUT "${SHADER_OUTPUT}"
    COMMAND "${SLANGC}" "${SHADER_SOURCE}"
            -target spirv -profile spirv_1_4 -emit-spirv-directly
            -matrix-layout-column-major -fvk-use-entrypoint-name
            -entry vertMain -entry fragMain
            -entry groundVert -entry groundFrag
            -entry compassVert -entry compassFrag
            -entry highlightVert -entry highlightFrag -o "${SHADER_OUTPUT}"
    DEPENDS "${SHADER_SOURCE}"
    COMMENT "Compiling shaders.slang"
    VERBATIM
)
add_custom_target(shaders DEPENDS "${SHADER_OUTPUT}")
add_dependencies(StarsNThings shaders)

target_compile_definitions(StarsNThings PRIVATE
    SHADER_PATH="${SHADER_OUTPUT}"
    STAR_DATA_PATH="${CMAKE_CURRENT_SOURCE_DIR}/data/stars.csv"
)

if(NOT MSVC)
    target_compile_options(StarsNThings PRIVATE -Wall -Wextra)
endif()
