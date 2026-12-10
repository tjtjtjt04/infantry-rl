cmake_minimum_required(VERSION 3.22)

#
# This file is generated only once,
# and is not re-generated if converter is called multiple times.
#
# User is free to modify the file as much as necessary
#

# Setup compiler settings
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)


# Define the build type
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Debug")
endif()

# Set the project name
set(CMAKE_PROJECT_NAME DM_BMI088)

# Enable compile command to ease indexing with e.g. clangd
set(CMAKE_EXPORT_COMPILE_COMMANDS TRUE)

# Core project settings
project(${CMAKE_PROJECT_NAME})
message("Build type: " ${CMAKE_BUILD_TYPE})

# ---------------------------------------------------------------------------
# DMA 缓冲区段：官方 STM32H723xG_flash.ld 保持原样，不改一个字节。
#
# 官方脚本把 .data/.bss 放在 DTCM(0x20000000)，而 DMA1/DMA2/BDMA 都访问不到
# DTCM —— 交给 DMA 的缓冲区必须落在 DMA 可达的 RAM。dma_buffer.ld 是独立的小
# 脚本，只追加一个 .dma_buffer (NOLOAD) 段并固定放 RAM_D1(AXI SRAM)；链接时在
# 官方 ld 之后再挂它（-T 官方 -T dma_buffer.ld），代码里用
# __attribute__((section(".dma_buffer"))) 把缓冲区放进去。
#
#   * 为什么用 -T 追加而不是 --section-start：后者会把段变成 PROGBITS，在 ELF
#     里生成指向 RAM(0x24000000) 的 LOAD 段；NOLOAD 完全不进镜像，烧录 / 校验
#     工具不会去碰 RAM。
#   * dma_buffer.ld 放在工程根目录（不在 build 里）：删掉 build 发送工程时它还在。
#   * --require-defined 是护栏：万一 -T 丢了，.dma_buffer 会作为孤儿段落进 DTCM，
#     链接直接报未定义符号，而不是等上机发现 IMU 全是 0 才回头查。
# ---------------------------------------------------------------------------
set(CMAKE_EXE_LINKER_FLAGS
    "${CMAKE_EXE_LINKER_FLAGS} -T \"${CMAKE_SOURCE_DIR}/dma_buffer.ld\"")
set(CMAKE_EXE_LINKER_FLAGS
    "${CMAKE_EXE_LINKER_FLAGS} -Wl,--require-defined=__dma_buffer_start -Wl,--require-defined=__dma_buffer_end")

# Enable CMake support for ASM and C languages
enable_language(C ASM)

# Create an executable object type
add_executable(${CMAKE_PROJECT_NAME})

# 链接脚本内容变化时强制重链：-T 指定的脚本不在 Ninja 的默认依赖里，
# 不加这段的话 CubeMX 更新官方 ld 后可能不会重链，ELF 悄悄变旧。
set_property(TARGET ${CMAKE_PROJECT_NAME} APPEND PROPERTY LINK_DEPENDS
    "${CMAKE_SOURCE_DIR}/STM32H723xG_flash.ld"
    "${CMAKE_SOURCE_DIR}/dma_buffer.ld")

# Add STM32CubeMX generated sources
add_subdirectory(cmake/stm32cubemx)

# Link directories setup
target_link_directories(${CMAKE_PROJECT_NAME} PRIVATE
    # Add user defined library search paths
    User/lib
)

# Add sources to executable
target_sources(${CMAKE_PROJECT_NAME} PRIVATE
    # Add user sources here
    User/src/alg_filter.c
    User/src/alg_pid.c
    User/src/BMI088driver.c
    User/src/BMI088Middleware.c
    User/src/bsp_dwt.c
    User/src/ekf.c
    User/src/imu_odom.c
    User/src/remote_control.c
    User/src/app_can.c
    User/src/fivebar.c
    User/src/lqr.c
    User/src/vmc.c
    User/src/ZeroCheck.c
    Task/src/INS_TASK.c
    Task/src/CHASSIS_TASK.c
    Task/src/REMOTE_TASK.c
)

# Add include paths
target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE
    # Add user defined include paths
    User/inc
    Task/inc
)

# Add project symbols (macros)
target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE
    # Add user defined symbols
)

# Remove wrong libob.a library dependency when using cpp files
list(REMOVE_ITEM CMAKE_C_IMPLICIT_LINK_LIBRARIES ob)

# Add linked libraries
target_link_libraries(${CMAKE_PROJECT_NAME}
    stm32cubemx
    # CMSIS-DSP 预编译库（放在 User/lib，CubeMX 重新生成不会清理）
    arm_cortexM7lfdp_math

    # Add user defined libraries
)
