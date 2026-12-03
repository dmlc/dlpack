cmake_minimum_required(VERSION 3.16)
project(dlpack_consumer LANGUAGES CXX)

find_package(dlpack CONFIG REQUIRED PATHS "${DLPACK_INSTALL_PREFIX}" NO_DEFAULT_PATH)

add_executable(dlpack_consumer consumer.cc)
target_compile_features(dlpack_consumer PRIVATE cxx_std_11)
target_link_libraries(dlpack_consumer PRIVATE dlpack::dlpack)
target_compile_definitions(dlpack_consumer PRIVATE
    PACKAGE_MAJOR_VERSION=${dlpack_VERSION_MAJOR}
    PACKAGE_MINOR_VERSION=${dlpack_VERSION_MINOR}
)
