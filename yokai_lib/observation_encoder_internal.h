#ifndef YOKAI_LIB_OBSERVATION_ENCODER_INTERNAL_H_
#define YOKAI_LIB_OBSERVATION_ENCODER_INTERNAL_H_
#include "observation_encoder.h"
namespace yokai {
namespace internal {
void BuildFeatures(const Observation& obs, std::int16_t* out);
void WriteGraphAdjacency(const Observation& obs, std::int16_t* out);
void WritePositions(const Observation& obs, std::int16_t* out);
}  // namespace internal
}  // namespace yokai
#endif  // YOKAI_LIB_OBSERVATION_ENCODER_INTERNAL_H_
