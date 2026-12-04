#include "utils.h"

void FatalError(const std::string& message) {
  std::cerr << "Fatal error: " << message << std::endl;
  std::abort();
}