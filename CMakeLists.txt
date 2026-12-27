cmake_minimum_required(VERSION 3.16)
project(logreg_gd LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(logreg_data src/data.cpp)
target_include_directories(logreg_data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(logreg_data PRIVATE -Wall -Wextra -Wpedantic)

add_library(logreg_model src/model.cpp)
target_link_libraries(logreg_model PUBLIC logreg_data)
target_include_directories(logreg_model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(logreg_model PRIVATE -Wall -Wextra -Wpedantic)

include(CTest)
if(BUILD_TESTING)
    add_executable(test_data tests/test_data.cpp)
    target_link_libraries(test_data PRIVATE logreg_data)
    target_compile_options(test_data PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME req1_1_data_contract COMMAND test_data)

    add_executable(test_model tests/test_model.cpp)
    target_link_libraries(test_model PRIVATE logreg_model)
    target_compile_options(test_model PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME req1_2_model_contract COMMAND test_model)
endif()
