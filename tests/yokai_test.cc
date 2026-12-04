#include "yokai.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "observation_encoder.h"

namespace {

using yokai::ActionType;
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
  yokai::GraphEncoder().WriteField(yokai::Observation(state, 0),
                                   "node_features", features.data());
  Require(features[0] == 1 && features[13] == 0,
          "only the opened card is visible");
  yokai::GraphEncoder().WriteField(yokai::Observation(state, 1),
                                   "node_features", features.data());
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
  yokai::GraphEncoder().WriteField(yokai::Observation(state, 1),
                                   "node_features", features.data());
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

void TestObservationSnapshot() {
  const yokai::Deal deal{{0, 0, 0, 1, 1, 1, 2, 2, 2}, {1, 3, 5, 6}};
  State state;
  Require(state.Reset(deal), "snapshot deal must be valid");
  const yokai::Observation before(state, 0);
  Require(before.Cards()[0].color == -1 && before.Hints()[0].colors == 0,
          "snapshot must redact unknown cards and hints");
  Apply(state, 1);
  const yokai::Observation active(state, 0);
  const yokai::Observation inactive(state, 1);
  Require(active.Cards()[0].color == 0 && inactive.Cards()[0].color == -1,
          "only the observing player sees a peeked color");
  Require(before.Cards()[0].color == -1 && before.Substep() == 0,
          "snapshot must not change when the source state advances");
  const yokai::GraphEncoder graph;
  const yokai::GlobalGraphEncoder global;
  const yokai::FeaturisedGraphEncoder featurised;
  const yokai::LinearEncoder linear;
  const yokai::ImageEncoder image;
  const yokai::ActionEncoder action;
  const std::array<const yokai::ObservationEncoder*, 6> encoders{
      &graph, &global, &featurised, &linear, &image, &action};
  std::array<std::vector<std::int16_t>, 6> saved;
  for (int i = 0; i < static_cast<int>(encoders.size()); ++i) {
    const auto& encoder = *encoders[i];
    int size = 0;
    for (const auto& field : encoder.Fields(active)) {
      size += field.Size();
    }
    saved[i] = encoder.Encode(active);
    Require(size == encoder.Size(active) && size == saved[i].size(),
            "encoder field shapes and storage must agree");
  }
  state.Reset(77);
  for (int i = 0; i < static_cast<int>(encoders.size()); ++i) {
    Require(encoders[i]->Encode(active) == saved[i],
            "encoder must use the owning snapshot after source reset");
  }
  // Changing only hidden deal information must not affect any encoding.
  auto hidden = deal;
  std::swap(hidden.colors[1], hidden.colors[3]);
  hidden.hints[0] = 2;
  State other;
  Require(state.Reset(deal) && other.Reset(hidden), "both hidden deals valid");
  for (const auto* encoder : encoders) {
    Require(encoder->Encode(yokai::Observation(state, 0)) ==
                encoder->Encode(yokai::Observation(other, 0)),
            "hidden deal must not leak through an encoder");
  }
  std::array<std::uint8_t, yokai::kMaxActions> mask;
  inactive.WriteLegalMask(mask.data());
  Require(mask[0] == 1 && inactive.NumLegalActions() == 1,
          "inactive snapshot carries skip mask");
  Apply(state, state.EncodeAction({ActionType::kEnd}));
  const yokai::Observation terminal(state, 0);
  terminal.WriteLegalMask(mask.data());
  Require(terminal.IsTerminal() && terminal.NumLegalActions() == 0 &&
              std::all_of(mask.begin(), mask.begin() + terminal.NumActions(),
                          [](std::uint8_t value) { return value == 0; }),
          "terminal snapshot has no legal actions");
}

void TestEncoderFields() {
  const yokai::GraphEncoder graph;
  const yokai::GlobalGraphEncoder global;
  const yokai::FeaturisedGraphEncoder featurised;
  const yokai::LinearEncoder linear;
  const yokai::ImageEncoder image;
  const yokai::ActionEncoder action;
  const std::array<const yokai::ObservationEncoder*, 6> encoders{
      &graph, &global, &featurised, &linear, &image, &action};
  std::mt19937 rng(91);
  for (auto variant : {yokai::Variant::kGrid9, yokai::Variant::kGrid16}) {
    for (int players = 2; players <= 4; ++players) {
      State state(variant, players, 3);
      do {
        for (int player = 0; player < players; ++player) {
          const yokai::Observation obs(state, player);
          for (const auto* encoder : encoders) {
            const auto packed = encoder->Encode(obs);
            int offset = 0;
            for (const auto& field : encoder->Fields(obs)) {
              std::vector<std::int16_t> buffer(field.Size() + 2, -1234);
              encoder->WriteField(obs, field.name, buffer.data() + 1);
              Require(buffer.front() == -1234 && buffer.back() == -1234,
                      "field writer must respect buffer bounds");
              Require(std::equal(buffer.begin() + 1, buffer.end() - 1,
                                 packed.begin() + offset),
                      "packed fields must match individual writes");
              offset += field.Size();
            }
            Require(offset == packed.size(), "all packed entries described");
          }
          // Check featurised output semantics against the graph features.
          const int nodes = obs.NumCards() + obs.NumHints();
          const int colors = obs.NumColors();
          const int features = 2 * colors + 7;
          std::vector<std::int16_t> raw(nodes * features);
          graph.WriteField(obs, "node_features", raw.data());
          for (const auto& field : featurised.Fields(obs)) {
            std::vector<std::int16_t> values(field.Size());
            featurised.WriteField(obs, field.name, values.data());
            if (field.name == "adjacency_matrix") {
              continue;
            }
            const int width = field.name == "color"       ? colors
                              : field.name == "positions" ? 2
                                                          : 1;
            const int detail = field.name == "card_locked"                 ? 2
                               : field.name == "previously_seen_by_others" ? 3
                               : field.name == "is_current_player"         ? 4
                               : field.name == "substep"                   ? 5
                               : field.name == "card_id"                   ? 6
                                                                           : 0;
            for (int i = 0; i < nodes; ++i) {
              const int start = field.name == "color"
                                    ? (i < obs.NumCards() ? 0 : colors)
                                    : 2 * colors + detail;
              for (int j = 0; j < width; ++j) {
                Require(values[i * width + j] == raw[i * features + start + j],
                        "featurised graph must preserve feature semantics");
              }
            }
          }
        }
        if (state.IsTerminal()) {
          break;
        }
        auto legal = state.LegalActions(state.CurrentPlayer());
        if (legal.back() == state.NumActions() - 1) {
          legal.pop_back();
        }
        Apply(state, legal[rng() % legal.size()]);
      } while (true);
      for (const auto* encoder : encoders) {
        bool rejected = false;
        std::int16_t untouched = -7;
        try {
          encoder->WriteField(yokai::Observation(state, 0), "unknown",
                              &untouched);
        } catch (const std::invalid_argument&) {
          rejected = true;
        }
        Require(rejected && untouched == -7, "unknown field must be rejected");
      }
    }
  }
}

void TestObservationOptions() {
  State state;
  const yokai::Deal deal{{0, 0, 0, 1, 1, 1, 2, 2, 2}, {1, 3, 5, 6}};
  Require(state.Reset(deal), "history test deal valid");
  for (int turn = 0; turn < 2; ++turn) {
    Apply(state, 1);
    Apply(state, 2);
    Apply(state, state.LegalActions(state.CurrentPlayer()).front());
    Apply(state, state.EncodeAction({ActionType::kRevealHint, turn}));
  }
  const yokai::Observation ordinary(state, 0);
  const yokai::Observation remembered(state, 0, true);
  const yokai::Observation inactive(state, 1, true);
  Require(ordinary.Cards()[0].color == -1 && remembered.Cards()[0].color == 0,
          "same state supports views with and without remembered colors");
  Require(inactive.Cards()[0].color == -1,
          "inactive player still cannot see remembered colors");
  Require(ordinary.Cards()[0].previously_seen_by_others == 0 &&
              remembered.Cards()[0].previously_seen_by_others == 1,
          "view option controls public history features");
  Require(ordinary.NumLegalActions() == remembered.NumLegalActions() &&
              std::equal(ordinary.LegalActions(),
                         ordinary.LegalActions() + ordinary.NumLegalActions(),
                         remembered.LegalActions()),
          "view option must not affect game legality");
  const auto repeated = Apply(state, 1);
  Require(repeated.dense_reward == 0,
          "state retains peek history for rewards without observation options");
  state.Reset(0);
  Require(yokai::Observation(state, 0, true).Cards()[0].color == -1 &&
              remembered.Cards()[0].color == 0,
          "reset clears history without changing existing snapshots");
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
  TestObservationSnapshot();
  TestEncoderFields();
  TestObservationOptions();
  TestRollouts();
}
