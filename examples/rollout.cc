#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <optional>
#include <random>
#include <string_view>
#include <vector>

#include "yokai/yokai.h"

namespace {

int Replay() {
  int cards, players, episodes, steps;
  if (!(std::cin >> cards >> players >> episodes >> steps) ||
      (cards != 9 && cards != 16) || players < 2 ||
      players > yokai::kMaxPlayers || episodes < 1 || steps < 1 || steps > 56) {
    return 1;
  }
  yokai::State initial(static_cast<yokai::Variant>(cards), players);
  yokai::Deal deal;
  for (int i = 0; i < cards; ++i) {
    int color;
    if (!(std::cin >> color) || color < 0 || color >= initial.NumColors()) {
      return 1;
    }
    deal.colors[i] = color;
  }
  for (int i = 0; i < initial.NumHints(); ++i) {
    int hint;
    if (!(std::cin >> hint) || hint < 1 || hint >= (1 << initial.NumColors())) {
      return 1;
    }
    deal.hints[i] = hint;
  }
  if (!initial.Reset(deal)) {
    return 1;
  }
  std::vector<int> actions(steps);
  for (int& action : actions) {
    if (!(std::cin >> action)) {
      return 1;
    }
  }
  using yokai::Encoding;
  constexpr std::array<Encoding, 3> kGraphFields{Encoding::kGraphFeatures,
                                                 Encoding::kGraphAdjacency,
                                                 Encoding::kPositions};
  // The adjacency matrix is the largest of the graph fields for both variants.
  std::vector<std::int16_t> observation(
      initial.ObservationSize(Encoding::kGraphAdjacency));
  std::array<std::uint8_t, yokai::kMaxActions> mask;
  const auto start = std::chrono::steady_clock::now();
  for (int episode = 0; episode < episodes; ++episode) {
    yokai::State state = initial;
    for (int action : actions) {
      if (!state.ApplyAction(action)) {
        return 1;
      }
      for (int player = 0; player < players; ++player) {
        for (Encoding field : kGraphFields) {
          state.WriteObservation(player, field, observation.data());
        }
        state.LegalMask(player, mask.data());
      }
    }
    if (!state.IsTerminal()) {
      return 1;
    }
  }
  const std::chrono::duration<double> elapsed =
      std::chrono::steady_clock::now() - start;
  std::cout << elapsed.count() << '\n';
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--replay") {
    return Replay();
  }
  constexpr int kEpisodes = 5000;
  std::array<int, yokai::kMaxActions> legal;
  std::mt19937 rng(42);
  std::cout << "State payload: " << sizeof(yokai::State) << " bytes\n";
  for (auto variant : {yokai::Variant::kGrid9, yokai::Variant::kGrid16}) {
    yokai::State state(variant);
    std::uint64_t steps = 0;
    int wins = 0;
    const auto start = std::chrono::steady_clock::now();
    for (int episode = 0; episode < kEpisodes; ++episode) {
      state.Reset(episode);
      while (!state.IsTerminal()) {
        int count = state.LegalActions(state.CurrentPlayer(), legal.data());
        if (legal[count - 1] == state.NumActions() - 1) {
          --count;
        }
        const std::optional<yokai::StepResult> result =
            state.ApplyAction(legal[rng() % count]);
        if (!result) {
          return 1;
        }
        ++steps;
        wins += result->done && result->success;
      }
    }
    const std::chrono::duration<double> elapsed =
        std::chrono::steady_clock::now() - start;
    std::cout << state.NumCards() << " cards: " << steps << " steps, "
              << static_cast<std::uint64_t>(steps / elapsed.count())
              << " steps/s, " << wins << " random wins\n";
  }
}
