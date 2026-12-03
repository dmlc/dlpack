#include <dlpack/dlpack.h>

static_assert(DLPACK_MAJOR_VERSION == PACKAGE_MAJOR_VERSION,
              "CMake package major version mismatch");
static_assert(DLPACK_MINOR_VERSION == PACKAGE_MINOR_VERSION,
              "CMake package minor version mismatch");

int main() { return 0; }
