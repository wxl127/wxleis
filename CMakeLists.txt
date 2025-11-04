cmake_minimum_required(VERSION 3.14)
project(mixed_norm_smoother LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Eigen3 REQUIRED)

# 尝试多种 OSQP-Eigen 包名/目标名
find_package(OsqpEigen QUIET)
if(NOT OsqpEigen_FOUND)
  find_package(osqpEigen QUIET)
endif()

if(OsqpEigen_FOUND)
  set(OSQPEIGEN_NAMESPACE OsqpEigen)
  set(OSQPEIGEN_TARGET OsqpEigen::OsqpEigen)
elseif(osqpEigen_FOUND)
  set(OSQPEIGEN_NAMESPACE osqpEigen)
  set(OSQPEIGEN_TARGET osqpEigen::osqpEigen)
else()
  message(FATAL_ERROR "OSQP-Eigen not found. Please install OsqpEigen (or osqpEigen) package.")
endif()

add_library(mixed_norm_smoother_lib
  src/MixedNormSmoother.cpp
)
target_include_directories(mixed_norm_smoother_lib PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  Eigen3::Eigen
)
target_link_libraries(mixed_norm_smoother_lib PUBLIC
  ${OSQPEIGEN_TARGET}
  Eigen3::Eigen
)

add_executable(mixed_norm_smoother_cli
  src/main.cpp
)
target_link_libraries(mixed_norm_smoother_cli PRIVATE mixed_norm_smoother_lib)

add_library(homography_qp_lib
  src/HomographyQP.cpp
  src/VideoStabilizer.cpp
)
target_include_directories(homography_qp_lib PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  Eigen3::Eigen
)
find_package(OpenCV REQUIRED)
target_link_libraries(homography_qp_lib PUBLIC
  ${OSQPEIGEN_TARGET}
  Eigen3::Eigen
  ${OpenCV_LIBS}
)


