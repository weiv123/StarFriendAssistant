cmake_minimum_required(VERSION 3.5)
project(starcapture LANGUAGES CXX)
add_library(starcapture SHARED capture.cpp)
target_compile_features(starcapture PRIVATE cxx_std_17)
target_link_libraries(starcapture PRIVATE ace_napi.z hilog_ndk.z native_avscreen_capture native_media_core
    native_buffer pixelmap image_packer)
