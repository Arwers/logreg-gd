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

add_library(logreg_training src/training.cpp src/config.cpp src/experiment.cpp)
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

option(LOGREG_ENABLE_CUDA "Build the CUDA training backend" OFF)
if(LOGREG_ENABLE_CUDA)
    if(CMAKE_VERSION VERSION_LESS 3.18)
        message(FATAL_ERROR "The CUDA backend requires CMake 3.18 or newer")
    endif()
    enable_language(CUDA)
    add_library(logreg_cuda src/CUDA/cuda.cu)
    set_target_properties(logreg_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_link_libraries(logreg_cuda PUBLIC logreg_training)
    target_link_libraries(logreg_train PRIVATE logreg_cuda)
    target_compile_definitions(logreg_train PRIVATE LOGREG_ENABLE_CUDA)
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

    add_executable(test_experiment tests/test_experiment.cpp)
    target_link_libraries(test_experiment PRIVATE logreg_training)
    add_test(NAME req2_4_experiment_contract COMMAND test_experiment)
    set(experiment_smoke "${CMAKE_CURRENT_SOURCE_DIR}/tests/smoke_experiment.cmake")
    foreach(backend IN ITEMS sequential openmp)
        add_test(NAME req2_4_experiment_${backend} COMMAND ${CMAKE_COMMAND}
                 -DBACKEND=${backend} -DTRAIN=$<TARGET_FILE:logreg_train> -P "${experiment_smoke}")
        set_tests_properties(req2_4_experiment_${backend} PROPERTIES TIMEOUT 60)
    endforeach()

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
        add_test(NAME req2_4_experiment_mpi COMMAND ${CMAKE_COMMAND}
                 -DBACKEND=mpi -DTRAIN=$<TARGET_FILE:logreg_train>
                 "-DMPIEXEC=${MPIEXEC_EXECUTABLE}" "-DRANK_FLAG=${MPIEXEC_NUMPROC_FLAG}"
                 "-DMPI_PRE=${MPIEXEC_PREFLAGS}" "-DMPI_POST=${MPIEXEC_POSTFLAGS}"
                 -P "${experiment_smoke}")
        set_tests_properties(req2_4_experiment_mpi PROPERTIES LABELS mpi PROCESSORS 2 TIMEOUT 60)
    endif()
    if(LOGREG_ENABLE_CUDA)
        add_executable(test_cuda tests/test_cuda.cpp)
        target_link_libraries(test_cuda PRIVATE logreg_cuda)
        add_test(NAME req2_3_cuda_contract COMMAND test_cuda)
        set_tests_properties(req2_3_cuda_contract PROPERTIES
                             LABELS "cuda;requires_gpu" SKIP_RETURN_CODE 77 TIMEOUT 120)
        add_test(NAME req2_4_experiment_cuda COMMAND ${CMAKE_COMMAND}
                 -DBACKEND=cuda -DTRAIN=$<TARGET_FILE:logreg_train>
                 -DGPU_PROBE=$<TARGET_FILE:test_cuda> -P "${experiment_smoke}")
        set_tests_properties(req2_4_experiment_cuda PROPERTIES LABELS "cuda;requires_gpu"
                             SKIP_REGULAR_EXPRESSION "CUDA GPU unavailable" TIMEOUT 120)
    endif()
endif()
