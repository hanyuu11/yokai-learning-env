#ifndef YOKAI_LIB_OBSERVATION_ENCODER_H_
#define YOKAI_LIB_OBSERVATION_ENCODER_H_

#include <string>

#include "observation.h"

namespace yokai {

struct TensorSpec {
  std::string name;
  std::vector<int> shape;
  int Size() const;
};

// One encoder describes a complete observation format. Fields are packed in
// Fields() order, each in row-major int16 storage. Only visible snapshots
// enter.
class ObservationEncoder {
 public:
  virtual ~ObservationEncoder() = default;
  virtual std::vector<TensorSpec> Fields(const Observation& obs) const = 0;
  // Writes the named field; unknown names throw std::invalid_argument.
  // Caller supplies the field's Size() entries.
  virtual void WriteField(const Observation& obs, const std::string& name,
                          std::int16_t* out) const = 0;
  int Size(const Observation& obs) const;
  // Caller supplies Size(obs) entries. These methods encode all fields.
  void Write(const Observation& obs, std::int16_t* out) const;
  std::vector<std::int16_t> Encode(const Observation& obs) const;
};

class GraphEncoder final : public ObservationEncoder {
 public:
  std::vector<TensorSpec> Fields(const Observation& obs) const override;
  void WriteField(const Observation& obs, const std::string& name,
                  std::int16_t* out) const override;
};

class GlobalGraphEncoder final : public ObservationEncoder {
 public:
  std::vector<TensorSpec> Fields(const Observation& obs) const override;
  void WriteField(const Observation& obs, const std::string& name,
                  std::int16_t* out) const override;
};

class FeaturisedGraphEncoder final : public ObservationEncoder {
 public:
  std::vector<TensorSpec> Fields(const Observation& obs) const override;
  void WriteField(const Observation& obs, const std::string& name,
                  std::int16_t* out) const override;
};

class LinearEncoder final : public ObservationEncoder {
 public:
  std::vector<TensorSpec> Fields(const Observation& obs) const override;
  void WriteField(const Observation& obs, const std::string& name,
                  std::int16_t* out) const override;
};

class ImageEncoder final : public ObservationEncoder {
 public:
  std::vector<TensorSpec> Fields(const Observation& obs) const override;
  void WriteField(const Observation& obs, const std::string& name,
                  std::int16_t* out) const override;
};

class ActionEncoder final : public ObservationEncoder {
 public:
  std::vector<TensorSpec> Fields(const Observation& obs) const override;
  void WriteField(const Observation& obs, const std::string& name,
                  std::int16_t* out) const override;
};

}  // namespace yokai
#endif  // YOKAI_LIB_OBSERVATION_ENCODER_H_
