cmake_minimum_required(VERSION 3.10)
project(rune_detector)

## Use C++20 (Tiger Core requires concepts/remove_cvref)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

## Export compile commands for clangd
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# find dependencies
find_package(ament_cmake_auto REQUIRED)
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Ceres REQUIRED)
find_package(ament_index_cpp REQUIRED)
ament_auto_find_build_dependencies()

get_filename_component(THIRD_PARTY_INSTALL_DIR
  "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party_install"
  ABSOLUTE
)

if(NOT EXISTS "${THIRD_PARTY_INSTALL_DIR}/include" OR NOT EXISTS "${THIRD_PARTY_INSTALL_DIR}/lib")
  message(FATAL_ERROR "third_party_install is incomplete: ${THIRD_PARTY_INSTALL_DIR}")
endif()

set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party_install")
set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_ROOT}/include")
set(ONNXRUNTIME_LIBRARY_DIR "${ONNXRUNTIME_ROOT}/lib")
find_library(ONNXRUNTIME_LIB onnxruntime HINTS ${ONNXRUNTIME_LIBRARY_DIR})

###########
## Build ##
###########

ament_auto_add_library(${PROJECT_NAME} SHARED
  DIRECTORY src
)

target_link_libraries(${PROJECT_NAME} ${OpenCV_LIBS} ${EIGEN3_LIBS} ${ONNXRUNTIME_LIB})
target_include_directories(${PROJECT_NAME} PUBLIC ${OpenCV_INCLUDE_DIRS} ${EIGEN3_INCLUDE_DIRS} ${ONNXRUNTIME_INCLUDE_DIR} )

rclcpp_components_register_node(${PROJECT_NAME}
  PLUGIN rm_auto_aim::RuneDetectorNode
  EXECUTABLE rune_detector_node
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_auto_package(
  INSTALL_TO_SHARE
  docs
  model
)

