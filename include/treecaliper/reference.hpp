#pragma once
#include "treecaliper/feature.hpp"
#include "treecaliper/inference.hpp"
#include "treecaliper/model.hpp"
#include <string>
#include <vector>

namespace treecaliper {

class ReferenceEvaluator {
 public:
  explicit ReferenceEvaluator(const Ensemble& model);
  Prediction evaluate(const SparseRow& row, const PredictOptions& options = {}) const;
 private:
  const Ensemble& model_;
};

struct Difference {
  bool equal{false};
  // Signed per-dimension delta (compiled - reference), in declared target order.
  std::vector<double> score_delta;
  std::vector<std::string> problems;
};

Difference compare_predictions(const Prediction& compiled, const Prediction& reference,
                               double tolerance = 1e-12);

}  // namespace treecaliper
