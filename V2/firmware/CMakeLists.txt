cmake_minimum_required(VERSION 3.13)

set(PICO_BOARD pico CACHE STRING "Board type")
include(pico_sdk_import.cmake)

project(pico_scope C CXX ASM)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

pico_sdk_init()

add_executable(pico_scope main.c)
target_link_libraries(pico_scope pico_stdlib hardware_adc hardware_dma hardware_irq hardware_sync)

pico_enable_stdio_usb(pico_scope 1)
pico_enable_stdio_uart(pico_scope 0)
# Wait up to 3 s for a busy PC before the SDK gives up on a write
target_compile_definitions(pico_scope PRIVATE PICO_STDIO_USB_STDOUT_TIMEOUT_US=3000000)

pico_add_extra_outputs(pico_scope)   # creates the .uf2 file
