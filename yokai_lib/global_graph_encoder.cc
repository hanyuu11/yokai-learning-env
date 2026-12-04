#include <algorithm>
#include <stdexcept>

#include "observation_encoder.h"
#include "observation_encoder_internal.h"

namespace yokai {
namespace {
void WriteGlobalAdjacency(const Observation& obs, std::int16_t* out) {
  const int cards = obs.NumCards();
  const int nodes = cards + obs.NumHints();
  const int features = 2 * obs.NumColors() + 7;

  const int width = obs.GridSize() + 1;
  const int cells = obs.GridSize() * width;
  std::fill_n(out, cells * cells, std::int16_t{0});
  for (int i = 0; i < cells; ++i) {
    auto* row = out + i * cells;
    if (i >= width) {
      row[i - width] = 1;
    }
    if (i + width < cells) {
      row[i + width] = 1;
    }
    if (i % width > 0) {
      row[i - 1] = 1;
    }
    if (i % width < width - 1) {
      row[i + 1] = 1;
    }
  }
  return;
}
}  // namespace

namespace {
void WriteGlobalFeatures(const Observation& obs, std::int16_t* out) {
  const int cards = obs.NumCards();
  const int nodes = cards + obs.NumHints();
  const int features = 2 * obs.NumColors() + 7;

  std::array<std::int16_t, (kMaxCards + kMaxHints) * 15> data;
  internal::BuildFeatures(obs, data.data());
  const int width = obs.GridSize() + 1;
  const int cells = obs.GridSize() * width;
  std::fill_n(out, cells * features, std::int16_t{0});
  for (int i = 0; i < nodes; ++i) {
    const auto* source = data.data() + i * features;
    int cell =
        source[2 * obs.NumColors()] * width + source[2 * obs.NumColors() + 1];
    // JAX flattens positions before indexing this encoding.
    if (cell < 0) {
      cell += cells;
    }
    std::copy_n(source, features, out + cell * features);
  }
  return;
}
}  // namespace

std::vector<TensorSpec> GlobalGraphEncoder::Fields(
    const Observation& obs) const {
  const int nodes = obs.NumCards() + obs.NumHints();
  const int features = 2 * obs.NumColors() + 7;
  const int cells = obs.GridSize() * (obs.GridSize() + 1);
  return {{"node_features", {cells, features}},
          {"adjacency_matrix", {cells, cells}}};
}
void GlobalGraphEncoder::WriteField(const Observation& obs,
                                    const std::string& name,
                                    std::int16_t* out) const {
  if (name == "node_features") {
    WriteGlobalFeatures(obs, out);
    return;
  }
  if (name == "adjacency_matrix") {
    WriteGlobalAdjacency(obs, out);
    return;
  }
  throw std::invalid_argument("unknown global_graph_encoder field: " + name);
}
}  // namespace yokai
