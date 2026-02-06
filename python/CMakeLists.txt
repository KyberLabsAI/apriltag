find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_apriltag_impl ${CMAKE_CURRENT_SOURCE_DIR}/apriltag_bindings.cpp)
target_link_libraries(_apriltag_impl PRIVATE apriltag)
target_include_directories(_apriltag_impl PRIVATE ${CMAKE_SOURCE_DIR})

install(TARGETS _apriltag_impl LIBRARY DESTINATION apriltag)
