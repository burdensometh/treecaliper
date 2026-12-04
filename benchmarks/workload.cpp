#include "treecaliper/compiled.hpp"
#include "treecaliper/feature.hpp"
#include "treecaliper/inference.hpp"
#include "treecaliper/model.hpp"
#include "treecaliper/reference.hpp"
#include <chrono>
#include <filesystem>
#include <iostream>
#include <random>

using namespace treecaliper;
int main(int argc, char** argv) {
  if (argc != 2) { std::cerr << "workload MODEL\n"; return 2; }
  auto model = load_model(argv[1]); Predictor predictor(Compiler{}.compile(model)); ReferenceEvaluator reference(model);
  std::mt19937 rng(731); std::uniform_real_distribution<double> number(-10, 10); std::uniform_int_distribution<int> category(0, 5);
  std::vector<SparseRow> rows; rows.reserve(100000);
  for (int i = 0; i < 100000; ++i) { SparseRow row(std::to_string(i)); if (i % 4) row.set_numeric(10, number(rng)); if (i % 3) row.set_category(20, category(rng)); if (i % 5) row.set_numeric(30, number(rng)); rows.push_back(std::move(row)); }
  const auto start = std::chrono::steady_clock::now(); auto result = predictor.predict_batch(rows, PredictOptions{false, std::nullopt}); const auto stop = std::chrono::steady_clock::now();
  double checksum = 0; for (const auto& item : result) for (const auto value : item.scores) checksum += value;
  for (std::size_t i = 0; i < rows.size(); i += 997) if (!compare_predictions(predictor.predict(rows[i]), reference.evaluate(rows[i])).equal) { std::cerr << "reference mismatch\n"; return 1; }
  std::cout << "rows=" << rows.size() << " elapsed_ms=" << std::chrono::duration_cast<std::chrono::milliseconds>(stop-start).count() << " checksum=" << checksum << " reference_samples=101\n";
}

