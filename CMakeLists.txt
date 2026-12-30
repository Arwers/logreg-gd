cmake_minimum_required(VERSION 3.16)
project(logreg_gd LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W4>)
else()
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
endif()

add_library(logreg_data src/data.cpp src/csv.cpp)
target_include_directories(logreg_data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_library(logreg_model src/model.cpp)
target_link_libraries(logreg_model PUBLIC logreg_data)
target_include_directories(logreg_model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(jsoncpp CONFIG REQUIRED)
add_library(logreg_openmp src/OpenMP/openmp.cpp)
target_link_libraries(logreg_openmp PUBLIC logreg_model OpenMP::OpenMP_CXX)
target_include_directories(logreg_openmp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_library(logreg_training src/training.cpp src/config.cpp)
target_link_libraries(logreg_training PUBLIC logreg_model JsonCpp::JsonCpp)
target_include_directories(logreg_training PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
add_executable(logreg_train src/main.cpp)
target_link_libraries(logreg_train PRIVATE logreg_training logreg_openmp)
if(MINGW)
    target_link_options(logreg_train PRIVATE -municode)
endif()

option(LOGREG_ENABLE_MPI "Build the MPI training backend" OFF)
if(LOGREG_ENABLE_MPI)
    find_package(MPI REQUIRED COMPONENTS CXX)
    add_library(logreg_mpi src/MPI/mpi.cpp)
    target_link_libraries(logreg_mpi PUBLIC logreg_training MPI::MPI_CXX)
    target_link_libraries(logreg_train PRIVATE logreg_mpi)
    target_compile_definitions(logreg_train PRIVATE LOGREG_ENABLE_MPI)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(test_data tests/test_data.cpp)
    target_link_libraries(test_data PRIVATE logreg_data)
    add_test(NAME req1_1_data_contract COMMAND test_data)

    add_executable(test_model tests/test_model.cpp)
    target_link_libraries(test_model PRIVATE logreg_model)
    add_test(NAME req1_2_model_contract COMMAND test_model)

    add_executable(test_openmp tests/test_openmp.cpp)
    target_link_libraries(test_openmp PRIVATE logreg_openmp)
    add_test(NAME req1_3_openmp_contract COMMAND test_openmp)

    add_executable(test_training tests/test_training.cpp)
    target_link_libraries(test_training PRIVATE logreg_training logreg_openmp)
    add_test(NAME req1_4_training_contract COMMAND test_training)

    add_executable(test_csv tests/test_csv.cpp)
    target_link_libraries(test_csv PRIVATE logreg_training)
    add_test(NAME req2_1_csv_contract COMMAND test_csv "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/csv")

    if(LOGREG_ENABLE_MPI)
        add_executable(test_mpi tests/test_mpi.cpp)
        target_link_libraries(test_mpi PRIVATE logreg_mpi)
        foreach(ranks IN ITEMS 1 2 4)
            add_test(NAME req2_2_mpi_${ranks}_ranks
                     COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
                             ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_mpi> ${MPIEXEC_POSTFLAGS})
            set_tests_properties(req2_2_mpi_${ranks}_ranks PROPERTIES
                                 LABELS mpi PROCESSORS ${ranks} TIMEOUT 60)
        endforeach()
    endif()
endif()
