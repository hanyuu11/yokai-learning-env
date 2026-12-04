#include <algorithm>
#include <stdexcept>

#include "observation_encoder.h"
#include "observation_encoder_internal.h"

namespace yokai {
namespace {
void WriteImage(const Observation& obs, std::int16_t* out) {
  const int cards = obs.NumCards();
  const int nodes = cards + obs.NumHints();
  const int features = 2 * obs.NumColors() + 7;

  std::array<std::int16_t, (kMaxCards + kMaxHints) * 15> data;
  internal::BuildFeatures(obs, data.data());
  std::fill_n(out, obs.GridSize() * (obs.GridSize() + 1) * features,
              std::int16_t{0});
  for (int i = nodes - 1; i >= 0; --i) {
    const auto* source = data.data() + i * features;
    const int row = source[2 * obs.NumColors()];
    const int col = source[2 * obs.NumColors() + 1] < 0
                        ? obs.GridSize()
                        : source[2 * obs.NumColors() + 1];
    auto* target = out + (row * (obs.GridSize() + 1) + col) * features;
    for (int j = 0; j < features; ++j) {
      if (source[j]) {
        target[j] = source[j];
      }
    }
  }
  return;
}
}  // namespace

std::vector<TensorSpec> ImageEncoder::Fields(const Observation& obs) const {
  const int nodes = obs.NumCards() + obs.NumHints();
  const int features = 2 * obs.NumColors() + 7;
  return {{"image", {obs.GridSize(), obs.GridSize() + 1, features}}};
}
void ImageEncoder::WriteField(const Observation& obs, const std::string& name,
                              std::int16_t* out) const {
  if (name == "image") {
    WriteImage(obs, out);
    return;
  }
  throw std::invalid_argument("unknown image_encoder field: " + name);
}
}  // namespace yokai
