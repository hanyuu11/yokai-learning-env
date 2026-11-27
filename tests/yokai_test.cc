#include "yokai/yokai.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using yokai::ActionType;
using yokai::Encoding;
using yokai::State;
using yokai::StepResult;

void Require(bool condition, const char* message) {
  if (!condition) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

StepResult Apply(State& state, int action) {
  const std::optional<StepResult> result = state.ApplyAction(action);
  Require(result.has_value(), "expected a legal action");
  return *result;
}

void TestFixedDeal() {
  State state;
  const yokai::Deal deal{{0, 0, 0, 1, 1, 1, 2, 2, 2}, {1, 3, 5, 6}};
  Require(state.Reset(deal), "fixed deal must be valid");
  const std::string initial_text = state.ToString();
  Require(initial_text.find("player 0 | first peek") != std::string::npos &&
              initial_text.find("  0 [R] hidden") != std::string::npos &&
              initial_text.find("00R ") != std::string::npos,
          "initial rendering shows the player, phase, card and hidden hint");
  const int end = state.EncodeAction({ActionType::kEnd});
  State branch = state;
  const StepResult result = Apply(branch, end);
  Require(result.done && result.success && result.reward == 20 &&
              result.dense_reward == 0 && result.clusters_at_end == 3,
          "successful early end should score unrevealed hints");
  Require(branch.ToString().find("| terminal |") != std::string::npos,
          "terminal rendering should show the episode has ended");
  Require(!state.IsTerminal() && state.Substep() == 0,
          "copy must branch independently");
  std::array<int, yokai::kMaxActions> legal;
  Require(branch.LegalActions(0, legal.data()) == 0,
          "terminal mask must be empty");
  Require(state.LegalActions(1, legal.data()) == 1 && legal[0] == 0,
          "inactive player can only skip");
  Require(branch.LegalActions(0).empty(), "terminal action list must be empty");
  Require(state.LegalActions(1) == std::vector<int>{0},
          "inactive player's action list must contain only skip");

  const StepResult observe = Apply(state, 1);
  Require(state.ToString().find("00R+") != std::string::npos,
          "opened card should be marked in the rendering");
  Require(
      observe.reward == 0 && std::abs(observe.dense_reward - 1.0f / 9) < 1e-6f,
      "first look grants a fractional dense reward");
  std::array<std::int16_t, 13 * 13> features;
  state.WriteObservation(0, Encoding::kGraphFeatures, features.data());
  Require(features[0] == 1 && features[13] == 0,
          "only the opened card is visible");
  state.WriteObservation(1, Encoding::kGraphFeatures, features.data());
  Require(features[0] == 0 && features[9] == 1,
          "inactive player sees the peek action but cannot see its color");
  Require(!state.IsLegal(1) && !state.IsLegal(end),
          "second peek excludes first card and end");
  Require(!state.ApplyAction(1) && state.Steps() == 1,
          "illegal action must preserve state");
  Apply(state, 2);
  Require(!state.IsLegal(state.EncodeAction({ActionType::kMove, 4, 2, 2})),
          "a diagonally isolated destination must be illegal");
  const int move = state.EncodeAction({ActionType::kMove, 0, 2, 4});
  Require(state.IsLegal(move), "a free adjacent cell should be legal");
  Apply(state, move);
  Apply(state, state.EncodeAction({ActionType::kRevealHint, 0}));
  Require(state.ToString().find("  0 [R] revealed") != std::string::npos,
          "revealed hint should show its new status");
  Require(state.CurrentPlayer() == 1 && state.Substep() == 0,
          "hint action ends the turn");
  state.WriteObservation(1, Encoding::kGraphFeatures, features.data());
  Require(features[0] == 0 && features[9 * 13 + 3] == 1,
          "the hint is public and the peek expires at end of turn");
  Apply(state, 1);
  Apply(state, 2);
  Apply(state, state.EncodeAction({ActionType::kMove, 0, 3, 3}));
  const StepResult place =
      Apply(state, state.EncodeAction({ActionType::kPlaceHint, 0, 3, 3}));
  Require(place.dense_reward == 1 && !state.IsLegal(1),
          "correct hint locks its card");
  const std::string placed_text = state.ToString();
  Require(placed_text.find("00R*") != std::string::npos &&
              placed_text.find("  0 [R] placed on card 0 at (3, 3)") !=
                  std::string::npos,
          "placed hint should show the locked card and its location");
  const StepResult score = Apply(state, end);
  Require(score.done && score.success && score.reward == 16,
          "successful score should include placed hints");

  const yokai::Deal scattered{{0, 1, 2, 1, 2, 0, 2, 0, 1}, {1, 3, 5, 6}};
  Require(state.Reset(scattered), "scattered deal must be valid");
  const StepResult failed = Apply(state, end);
  Require(failed.done && !failed.success && failed.reward == 0 &&
              failed.dense_reward == -4,
          "failed early end should incur a dense penalty");
}

void TestRollouts() {
  std::array<int, yokai::kMaxActions> ids;
  std::array<std::uint8_t, yokai::kMaxActions> mask;
  std::mt19937 rng(42);
  for (auto variant : {yokai::Variant::kGrid9, yokai::Variant::kGrid16}) {
    for (int players = 2; players <= 4; ++players) {
      State state(variant, players);
      for (int id = 0; id < state.NumActions(); ++id) {
        Require(state.EncodeAction(state.DecodeAction(id)) == id,
                "action codec round trip");
      }
      for (int deal = 0; deal < 8; ++deal) {
        state.Reset(deal);
        while (!state.IsTerminal()) {
          const int player = state.CurrentPlayer();
          const int count = state.LegalActions(player, ids.data());
          const std::vector<int> legal = state.LegalActions(player);
          Require(std::equal(legal.begin(), legal.end(), ids.begin(),
                             ids.begin() + count),
                  "both overloads must return the same action IDs");
          state.LegalMask(player, mask.data());
          Require(count > 0, "each active phase must offer a legal action");
          Require(std::is_sorted(ids.begin(), ids.begin() + count),
                  "action IDs are sorted");
          for (int id = 0; id < state.NumActions(); ++id) {
            Require(state.IsLegal(id) == (mask[id] != 0),
                    "sparse and direct legality differ");
          }
          // Omit early end so every episode exercises exhaustion of hints.
          const int pick = count - (ids[count - 1] == state.NumActions() - 1);
          const StepResult result = Apply(state, ids[rng() % pick]);
          Require(result.actor == player, "reward should identify its actor");
          Require(state.Steps() <= state.NumHints() * 8,
                  "episode must terminate within its bound");
        }
        Require(state.Steps() == state.NumHints() * 8,
                "each hint is revealed and placed once");
      }
    }
  }
}

}  // namespace

int main() {
  static_assert(std::is_trivially_copyable_v<State>);
  TestFixedDeal();
  TestRollouts();
}
