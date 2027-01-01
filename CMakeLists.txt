cmake_minimum_required(VERSION 3.16)
project(RM2027Armor VERSION 1.0.0 LANGUAGES CXX)

set(armor_standalone OFF)
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    set(armor_standalone ON)
    include(CTest)
endif()
option(ARMOR_DEMO "Build the video demonstration" ${armor_standalone})

find_package(OpenVINO REQUIRED COMPONENTS Runtime)
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc calib3d)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

add_library(armor10 STATIC
    src/vision/detector.cpp src/vision/resize.cpp src/vision/decode.cpp
    src/vision/refine.cpp src/vision/pipeline.cpp src/vision/pose.cpp
    src/motion/tracker.cpp src/motion/filter.cpp src/motion/forecast.cpp
    src/motion/adapt.cpp src/motion/transition.cpp
    src/motion/base/tracker.cpp src/motion/base/filter.cpp)
add_library(armor10::armor10 ALIAS armor10)
target_compile_features(armor10 PUBLIC cxx_std_17)
set_target_properties(armor10 PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(armor10 PUBLIC openvino::runtime ${OpenCV_LIBS} PRIVATE Eigen3::Eigen)
target_include_directories(armor10 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${OpenCV_INCLUDE_DIRS})
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(armor10 PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(ARMOR_DEMO)
    find_package(OpenCV 4 REQUIRED COMPONENTS videoio highgui)
    find_package(nlohmann_json 3.7 REQUIRED)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET libavformat libavcodec libavutil libswscale)
    add_executable(armor_demo app/main.cpp app/video.cpp app/session.cpp app/overlay.cpp)
    target_link_libraries(armor_demo PRIVATE armor10 nlohmann_json::nlohmann_json
        PkgConfig::FFMPEG opencv_videoio opencv_highgui)
endif()

if(armor_standalone AND BUILD_TESTING)
    foreach(name IN ITEMS vision motion base)
        add_executable(test_${name} tests/${name}.cpp)
        target_link_libraries(test_${name} PRIVATE armor10 Eigen3::Eigen)
        if(MSVC)
            target_compile_options(test_${name} PRIVATE /UNDEBUG)
        else()
            target_compile_options(test_${name} PRIVATE -UNDEBUG)
        endif()
        add_test(NAME ${name} COMMAND test_${name})
    endforeach()
endif()

if(armor_standalone AND BUILD_TESTING AND ARMOR_DEMO AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/samples/spin.mp4")
    find_package(Python3 3.8 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME sample COMMAND "${Python3_EXECUTABLE}" -B tests/replay.py $<TARGET_FILE:armor_demo>)
    else()
        add_test(NAME sample COMMAND armor_demo --frames 30)
        set_tests_properties(sample PROPERTIES PASS_REGULAR_EXPRESSION "with_forecast=[1-9]")
    endif()
    set_tests_properties(sample PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endif()
