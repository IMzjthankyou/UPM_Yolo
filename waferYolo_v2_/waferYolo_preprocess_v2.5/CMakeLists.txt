cmake_minimum_required(VERSION 3.16)
project(wafer_cscan_preprocess LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 查找 OpenCV (Windows Visual Studio 下可通过 -DOpenCV_DIR=D:/opencv/build 指定)
find_package(OpenCV REQUIRED)

# 1) 核心预处理静态库 (100% 兼容原有 C++ 调用方，开启 PIC 以便链接进共享库)
add_library(wafer_preprocess STATIC
    src/wafer_preprocess.cpp
)
set_target_properties(wafer_preprocess PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(wafer_preprocess PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(wafer_preprocess PUBLIC
    ${OpenCV_LIBS}
)

# 2) V2.4 新增：纯 C ABI 动态库 (.dll/.so)，零 OpenCV/STL 跨界暴露，供 C#/LabVIEW/Python/UPM 总装台直接调用!
add_library(wafer_preprocess_dll SHARED
    src/wafer_preprocess_c_api.cpp
)
target_include_directories(wafer_preprocess_dll PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(wafer_preprocess_dll PRIVATE wafer_preprocess)

function(configure_v24_warnings tgt)
    if (MSVC)
        target_compile_options(${tgt} PRIVATE /W4 /utf-8)
    else()
        target_compile_options(${tgt} PRIVATE -Wall -Wextra -O2)
    endif()
endfunction()
configure_v24_warnings(wafer_preprocess)
configure_v24_warnings(wafer_preprocess_dll)

# 3) 命令行一键处理工具
add_executable(wafer_preprocess_cli
    src/main.cpp
)
target_link_libraries(wafer_preprocess_cli PRIVATE wafer_preprocess)
configure_v24_warnings(wafer_preprocess_cli)

# 4) V2.4 五大暗坑修复专项回归测试程序
add_executable(wafer_preprocess_v24_tests
    tests/v24_bugfix_regression.cpp
)
target_link_libraries(wafer_preprocess_v24_tests PRIVATE wafer_preprocess wafer_preprocess_dll)
configure_v24_warnings(wafer_preprocess_v24_tests)

# 5) V2.6 通用化五维能力 + 超声专家算法专项回归测试程序
add_executable(wafer_preprocess_v26_tests
    tests/v26_universal_regression.cpp
)
target_link_libraries(wafer_preprocess_v26_tests PRIVATE wafer_preprocess wafer_preprocess_dll)
configure_v24_warnings(wafer_preprocess_v26_tests)
