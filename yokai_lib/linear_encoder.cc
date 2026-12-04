#include <algorithm>
#include <stdexcept>

#include "observation_encoder.h"
#include "observation_encoder_internal.h"

namespace yokai {
namespace {
void WriteLinear(const Observation& obs, std::int16_t* out) {
  const int cards = obs.NumCards();
  const int nodes = cards + obs.NumHints();
  const int features = 2 * obs.NumColors() + 7;
  for (int i = 0; i < cards; ++i) {
    for (int j = 0; j < cards; ++j) {
      *out++ = (obs.Adjacency()[i] & (1u << j)) != 0;
    }
  }
  internal::BuildFeatures(obs, out);
  // The JAX linear encoder combines floating-point features before
  // converting to uint8, so negative hint IDs and columns become zero.
  for (int i = 0; i < nodes * features; ++i) {
    out[i] = std::max<int>(out[i], 0);
  }
  return;
}
}  // namespace

std::vector<TensorSpec> LinearEncoder::Fields(const Observation& obs) const {
  const int nodes = obs.NumCards() + obs.NumHints();
  const int features = 2 * obs.NumColors() + 7;
  return {{"linear", {obs.NumCards() * obs.NumCards() + nodes * features}}};
}
void LinearEncoder::WriteField(const Observation& obs, const std::string& name,
                               std::int16_t* out) const {
  if (name == "linear") {
    WriteLinear(obs, out);
    return;
  }
  throw std::invalid_argument("unknown linear_encoder field: " + name);
}
}  // namespace yokai
