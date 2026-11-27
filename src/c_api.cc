#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <string>

#include "yokai/yokai.h"

#ifdef _WIN32
#define YOKAI_EXPORT __declspec(dllexport)
#else
#define YOKAI_EXPORT __attribute__((visibility("default")))
#endif

namespace yokai {
namespace {
thread_local const char* last_error = nullptr;

int Fail(const char* message) {
  last_error = message;
  return -1;
}

bool IsPlayer(const State& state, int player) {
  return player >= 0 && player < state.NumPlayers();
}
}  // namespace

extern "C" {

YOKAI_EXPORT const char* yokai_error() { return last_error; }

YOKAI_EXPORT State* yokai_create(int variant, int players, std::uint64_t seed,
                                 int past_colors) {
  if ((variant != static_cast<int>(Variant::kGrid9) &&
       variant != static_cast<int>(Variant::kGrid16)) ||
      players < 2 || players > kMaxPlayers) {
    Fail("invalid Yokai configuration");
    return nullptr;
  }
  auto* state = new (std::nothrow)
      State(static_cast<Variant>(variant), players, seed, past_colors != 0);
  if (state == nullptr) {
    Fail("could not allocate Yokai state");
  }
  return state;
}

YOKAI_EXPORT State* yokai_clone(const State* state) {
  auto* clone = new (std::nothrow) State(*state);
  if (clone == nullptr) {
    Fail("could not allocate Yokai state");
  }
  return clone;
}

YOKAI_EXPORT void yokai_destroy(State* state) { delete state; }

YOKAI_EXPORT void yokai_reset(State* state, std::uint64_t seed) {
  state->Reset(seed);
}

YOKAI_EXPORT int yokai_reset_deal(State* state, const std::uint8_t* colors,
                                  const std::uint8_t* hints) {
  Deal deal;
  std::copy_n(colors, state->NumCards(), deal.colors.begin());
  std::copy_n(hints, state->NumHints(), deal.hints.begin());
  if (!state->Reset(deal)) {
    return Fail("invalid Yokai deal");
  }
  return 0;
}

YOKAI_EXPORT void yokai_status(const State* state, int* out) {
  out[0] = state->CurrentPlayer();
  out[1] = state->Substep();
  out[2] = state->Steps();
  out[3] = state->IsTerminal();
  out[4] = state->LastAction();
}

YOKAI_EXPORT int yokai_encode(const State* state, int type, int index, int row,
                              int col) {
  const int action =
      state->EncodeAction({static_cast<ActionType>(type), index, row, col});
  if (action < 0) {
    return Fail("invalid action parameters");
  }
  return action;
}

YOKAI_EXPORT int yokai_decode(const State* state, int action, int* out) {
  const Action move = state->DecodeAction(action);
  if (move.type == ActionType::kInvalid) {
    return Fail("invalid action ID");
  }
  out[0] = static_cast<int>(move.type);
  out[1] = move.index;
  out[2] = move.row;
  out[3] = move.col;
  return 0;
}

YOKAI_EXPORT int yokai_actions(const State* state, int player, int* out) {
  if (!IsPlayer(*state, player)) {
    return Fail("invalid player");
  }
  return state->LegalActions(player, out);
}

YOKAI_EXPORT int yokai_mask(const State* state, int player, std::uint8_t* out) {
  if (!IsPlayer(*state, player)) {
    return Fail("invalid player");
  }
  state->LegalMask(player, out);
  return 0;
}

YOKAI_EXPORT int yokai_step(State* state, int action, int* out,
                            float* dense_reward) {
  const std::optional<StepResult> result = state->ApplyAction(action);
  if (!result) {
    return Fail("illegal Yokai action");
  }
  out[0] = result->actor;
  out[1] = result->reward;
  out[2] = result->done;
  out[3] = result->success;
  out[4] = result->clusters_at_end;
  *dense_reward = result->dense_reward;
  return 0;
}

YOKAI_EXPORT int yokai_observe(const State* state, int player, int encoding,
                               std::int16_t* out) {
  if (!IsPlayer(*state, player)) {
    return Fail("invalid player");
  }
  const auto kind = static_cast<Encoding>(encoding);
  if (state->ObservationSize(kind) == 0) {
    return Fail("invalid observation kind");
  }
  state->WriteObservation(player, kind, out);
  return 0;
}

YOKAI_EXPORT void yokai_action_observation(const State* state,
                                           std::int16_t* out) {
  state->WriteActionObservation(out);
}

YOKAI_EXPORT std::size_t yokai_to_string(const State* state, char* out,
                                         std::size_t capacity) {
  const std::string text = state->ToString();
  const std::size_t required = text.size() + 1;
  if (capacity >= required) {
    std::copy_n(text.c_str(), required, out);
  }
  return required;
}

}  // extern "C"
}  // namespace yokai
