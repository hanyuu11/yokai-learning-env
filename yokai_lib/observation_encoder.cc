#include "observation_encoder.h"

#include <functional>
#include <numeric>

namespace yokai {
int TensorSpec::Size() const {
  return std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>());
}
int ObservationEncoder::Size(const Observation& obs) const {
  int size = 0;
  for (const auto& field : Fields(obs)) {
    size += field.Size();
  }
  return size;
}
void ObservationEncoder::Write(const Observation& obs,
                               std::int16_t* out) const {
  for (const auto& field : Fields(obs)) {
    WriteField(obs, field.name, out);
    out += field.Size();
  }
}
std::vector<std::int16_t> ObservationEncoder::Encode(
    const Observation& obs) const {
  std::vector<std::int16_t> result(Size(obs));
  Write(obs, result.data());
  return result;
}
}  // namespace yokai
