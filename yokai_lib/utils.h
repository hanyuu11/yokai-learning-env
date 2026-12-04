#ifndef YOKAI_LIB_UTILS_H_
#define YOKAI_LIB_UTILS_H_

#include <cstdlib>
#include <iostream>
#include <string>

#define CHECK(condition)                                         \
  do {                                                           \
    if (!(condition)) {                                          \
      std::cerr << __FILE__ << ":" << __LINE__                   \
                << " Check failed: " << #condition << std::endl; \
      std::abort();                                              \
    }                                                            \
  } while (false)

#define CHECK_OP(a, b, op)                                                 \
  do {                                                                     \
    const auto& check_lhs_ = (a);                                          \
    const auto& check_rhs_ = (b);                                          \
    if (!(check_lhs_ op check_rhs_)) {                                     \
      std::cerr << __FILE__ << ":" << __LINE__ << " Check failed: " << #a  \
                << " " << #op << " " << #b << " (" << check_lhs_ << " vs " \
                << check_rhs_ << ")" << std::endl;                         \
      std::abort();                                                        \
    }                                                                      \
  } while (false)

#define CHECK_EQ(a, b) CHECK_OP(a, b, ==)
#define CHECK_NE(a, b) CHECK_OP(a, b, !=)
#define CHECK_LT(a, b) CHECK_OP(a, b, <)
#define CHECK_LE(a, b) CHECK_OP(a, b, <=)
#define CHECK_GT(a, b) CHECK_OP(a, b, >)
#define CHECK_GE(a, b) CHECK_OP(a, b, >=)

#define CHECK_NOTNULL(ptr) CHECK((ptr) != nullptr)

void FatalError(const std::string& message);

#endif /* YOKAI_LIB_UTILS_H_ */
