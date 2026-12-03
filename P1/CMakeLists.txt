cmake_minimum_required(VERSION 3.24)

# Pod jaka karte kompilujemy. Domyslnie pod karte w tym komputerze (jak -arch=native w Makefile).
# Inna karta: cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=75
# Musi byc przed project(), bo inaczej CMake ustawi swoja domyslna architekture.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(KMeans LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Domyslnie wersja zoptymalizowana (Release), jak -O3 w Makefile.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(KMeans
    src/main.cu
    src/io.cpp
    src/kmeans_cpu.cpp
    src/kmeans_gpu1.cu
    src/kmeans_gpu2.cu
)

if(MSVC)
    # Windows (Visual Studio):
    # - fopen i fscanf bez ostrzezen "unsafe",
    # - Thrust w nowszej CUDA wymaga zgodnego ze standardem preprocesora (/Zc:preprocessor).
    target_compile_definitions(KMeans PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_options(KMeans PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
    )
else()
    # Linux: te same ostrzezenia co w Makefile.
    target_compile_options(KMeans PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
    )
endif()