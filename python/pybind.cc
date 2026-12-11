#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "observation_encoder.h"
#include "yokai.h"

#if PYBIND11_VERSION_HEX < 0x020D0000
#error "Yokai bindings require pybind11 >= 2.13"
#endif

namespace py = pybind11;
using namespace yokai;

namespace {
void CheckPlayer(const State& state, int player) {
  if (player < 0 || player >= state.NumPlayers()) {
    throw py::value_error("invalid player");
  }
}
py::array_t<std::uint8_t> Mask(const Observation& obs) {
  py::array_t<std::uint8_t> result(obs.NumActions());
  obs.WriteLegalMask(result.mutable_data());
  return result;
}
py::dict Encode(const ObservationEncoder& encoder, const Observation& obs) {
  py::dict result;
  for (const auto& field : encoder.Fields(obs)) {
    std::vector<py::ssize_t> shape(field.shape.begin(), field.shape.end());
    py::array_t<std::int16_t> tensor(shape);
    encoder.WriteField(obs, field.name, tensor.mutable_data());
    result[py::str(field.name)] = std::move(tensor);
  }
  return result;
}
template <typename T>
void BindEncoder(py::module_& m, const char* name) {
  py::class_<T, ObservationEncoder>(m, name).def(py::init<>());
}
}  // namespace

PYBIND11_MODULE(_yokai, m) {
  m.doc() = "Yokai simulator and player-view observation encoders";
  py::enum_<ActionType>(m, "ActionType")
      .value("SKIP", ActionType::kSkip)
      .value("OBSERVE", ActionType::kObserve)
      .value("MOVE", ActionType::kMove)
      .value("REVEAL_HINT", ActionType::kRevealHint)
      .value("PLACE_HINT", ActionType::kPlaceHint)
      .value("END", ActionType::kEnd)
      .value("INVALID", ActionType::kInvalid);
  py::class_<Action>(m, "Action")
      .def(py::init([](ActionType type, int index, int row, int col) {
             return Action{type, index, row, col};
           }),
           py::arg("type"), py::arg("index") = -1, py::arg("row") = -1,
           py::arg("col") = -1)
      .def_readwrite("type", &Action::type)
      .def_readwrite("index", &Action::index)
      .def_readwrite("row", &Action::row)
      .def_readwrite("col", &Action::col);
  py::class_<StepResult>(m, "StepResult")
      .def_readonly("actor", &StepResult::actor)
      .def_readonly("reward", &StepResult::reward)
      .def_readonly("dense_reward", &StepResult::dense_reward)
      .def_readonly("done", &StepResult::done)
      .def_readonly("success", &StepResult::success)
      .def_readonly("clusters_at_end", &StepResult::clusters_at_end);
  // Register the return type before State.observe signatures are generated.
  auto observation = py::class_<Observation>(m, "Observation");
  py::class_<State>(m, "State")
      .def(
          py::init([](int variant, int players, std::uint64_t seed) {
            if ((variant != 9 && variant != 16) || players < 2 || players > 4) {
              throw py::value_error(
                  "variant must be 9 or 16 and players must be 2 to 4");
            }
            return State(static_cast<Variant>(variant), players, seed);
          }),
          py::arg("variant") = 9, py::arg("players") = 2, py::arg("seed") = 0)
      .def("reset", py::overload_cast<std::uint64_t>(&State::Reset),
           py::arg("seed") = 0)
      .def(
          "reset_deal",
          [](State& s, const std::vector<int>& colors,
             const std::vector<int>& hints) {
            if (colors.size() != s.NumCards() || hints.size() != s.NumHints()) {
              throw py::value_error("wrong number of cards or hints");
            }
            Deal deal;
            for (int i = 0; i < s.NumCards(); ++i) {
              if (colors[i] < 0 || colors[i] >= s.NumColors()) {
                throw py::value_error("invalid color");
              }
              deal.colors[i] = colors[i];
            }
            for (int i = 0; i < s.NumHints(); ++i) {
              if (hints[i] <= 0 || hints[i] >= (1 << s.NumColors())) {
                throw py::value_error("invalid hint");
              }
              deal.hints[i] = hints[i];
            }
            if (!s.Reset(deal)) {
              throw py::value_error("invalid deal");
            }
          })
      .def("clone", [](const State& s) { return s; })
      .def("__copy__", [](const State& s) { return s; })
      .def("__deepcopy__", [](const State& s, py::dict) { return s; })
      .def("encode_action",
           [](const State& s, Action a) {
             const int id = s.EncodeAction(a);
             if (id < 0) {
               throw py::value_error("invalid action parameters");
             }
             return id;
           })
      .def("decode_action",
           [](const State& s, int id) {
             const auto action = s.DecodeAction(id);
             if (action.type == ActionType::kInvalid) {
               throw py::value_error("invalid action ID");
             }
             return action;
           })
      .def("is_legal", &State::IsLegal)
      .def(
          "legal_actions",
          [](const State& s, py::object player) {
            const int p =
                player.is_none() ? s.CurrentPlayer() : player.cast<int>();
            CheckPlayer(s, p);
            return s.LegalActions(p);
          },
          py::arg("player") = py::none())
      .def("apply_action",
           [](State& s, int id) {
             auto result = s.ApplyAction(id);
             if (!result) {
               throw py::value_error("illegal Yokai action");
             }
             return *result;
           })
      .def(
          "observe",
          [](const State& s, py::object player, bool past) {
            const int p =
                player.is_none() ? s.CurrentPlayer() : player.cast<int>();
            CheckPlayer(s, p);
            return Observation(s, p, past);
          },
          py::arg("player") = py::none(), py::kw_only(),
          py::arg("past_colors_revealed") = false)
      .def_property_readonly("num_cards", &State::NumCards)
      .def_property_readonly("num_colors", &State::NumColors)
      .def_property_readonly("num_hints", &State::NumHints)
      .def_property_readonly("num_actions", &State::NumActions)
      .def_property_readonly("players", &State::NumPlayers)
      .def_property_readonly("grid_size", &State::GridSize)
      .def_property_readonly("current_player", &State::CurrentPlayer)
      .def_property_readonly("substep", &State::Substep)
      .def_property_readonly("steps", &State::Steps)
      .def_property_readonly("last_action", &State::LastAction)
      .def_property_readonly("done", &State::IsTerminal)
      .def("__str__", &State::ToString);
  py::class_<ObservedCard>(m, "ObservedCard")
      .def_readonly("color", &ObservedCard::color)
      .def_readonly("cell", &ObservedCard::cell)
      .def_readonly("locked", &ObservedCard::locked)
      .def_readonly("previously_seen_by_others",
                    &ObservedCard::previously_seen_by_others);
  py::class_<ObservedHint>(m, "ObservedHint")
      .def_readonly("colors", &ObservedHint::colors)
      .def_readonly("target", &ObservedHint::target);
  observation
      .def(py::init([](const State& s, int p, bool past) {
             CheckPlayer(s, p);
             return Observation(s, p, past);
           }),
           py::arg("state"), py::arg("player"),
           py::arg("past_colors_revealed") = false)
      .def_property_readonly("player", &Observation::Player)
      .def_property_readonly("current_player", &Observation::CurrentPlayer)
      .def_property_readonly("substep", &Observation::Substep)
      .def_property_readonly("done", &Observation::IsTerminal)
      .def_property_readonly("cards",
                             [](const Observation& o) {
                               return std::vector<ObservedCard>(
                                   o.Cards().begin(),
                                   o.Cards().begin() + o.NumCards());
                             })
      .def_property_readonly("hints",
                             [](const Observation& o) {
                               return std::vector<ObservedHint>(
                                   o.Hints().begin(),
                                   o.Hints().begin() + o.NumHints());
                             })
      .def_property_readonly("legal_actions",
                             [](const Observation& o) {
                               return std::vector<int>(
                                   o.LegalActions(),
                                   o.LegalActions() + o.NumLegalActions());
                             })
      .def_property_readonly("action_mask", &Mask);
  py::class_<TensorSpec>(m, "TensorSpec")
      .def_readonly("name", &TensorSpec::name)
      .def_readonly("shape", &TensorSpec::shape)
      .def_property_readonly("size", &TensorSpec::Size);
  py::class_<ObservationEncoder>(m, "ObservationEncoder")
      .def("fields", &ObservationEncoder::Fields)
      .def("size", &ObservationEncoder::Size)
      .def("encode", &Encode);
  BindEncoder<GraphEncoder>(m, "GraphEncoder");
  BindEncoder<GlobalGraphEncoder>(m, "GlobalGraphEncoder");
  BindEncoder<FeaturisedGraphEncoder>(m, "FeaturisedGraphEncoder");
  BindEncoder<LinearEncoder>(m, "LinearEncoder");
  BindEncoder<ImageEncoder>(m, "ImageEncoder");
  BindEncoder<ActionEncoder>(m, "ActionEncoder");
}
