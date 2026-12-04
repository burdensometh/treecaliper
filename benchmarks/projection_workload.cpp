#include "treecaliper/compiled.hpp"
#include "treecaliper/feature.hpp"
#include "treecaliper/inference.hpp"
#include "treecaliper/model.hpp"
#include "treecaliper/projection.hpp"
#include "treecaliper/reference.hpp"
#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

// Reproducible projection workload.
//
// Every size below is a fixed constant (no CLI parameters, fixed RNG seed) so
// a before/after run on the same machine is directly comparable. The model's
// dictionary holds one million features but the trees only split on 64 of
// them, so the compiled projection has exactly 64 slots. Two fixed row shapes
// are scored against the same plan:
//   * narrow rows: the 64 split features at fixed sparsity + 8 unused entries;
//   * wide rows:   the same split features + 10,000 unused dictionary entries,
//                  the shape that makes repeated sparse hashing expensive.
// The projection converts each row exactly once and drops every unused entry.
namespace {
using namespace treecaliper;

constexpr std::uint32_t kDictionaryFeatures = 1'000'000;
constexpr std::uint32_t kUsedFeatures = 64;
constexpr std::uint32_t kTrees = 64;
constexpr std::uint32_t kTreeDepth = 8;            // internal-node levels
constexpr std::uint32_t kNodesPerTree = 255;       // full binary: 2^(depth+1)-1
constexpr std::uint32_t kInternalPerTree = 127;    // 2^depth - 1
constexpr std::uint32_t kRows = 100'000;
constexpr std::uint32_t kNarrowUnusedPerRow = 8;
// The wide shape stays within a 4 GiB cgroup while still giving every row
// ~128 unused dictionary entries, i.e. ~17.8 million hash nodes that the
// projection path never has to revisit during tree traversal.
constexpr std::uint32_t kWideUnusedPerRow = 128;
constexpr std::uint32_t kRngSeed = 731;
// Deterministic sparsity: numeric present when i % 4 != 0 (75%), categorical
// present when i % 5 != 0 (80%). Across 32 features of each kind this gives a
// fixed expected present count of 32*0.75 + 32*0.80 = 49.6 per row.
constexpr double kNumericDensity = 0.75;
constexpr double kCategoricalDensity = 0.80;

double elapsed_ms(std::chrono::steady_clock::time_point start,
                  std::chrono::steady_clock::time_point stop) {
  return std::chrono::duration<double, std::milli>(stop - start).count();
}

double checksum_of(const std::vector<Prediction>& predictions) {
  double checksum = 0.0;
  for (const auto& item : predictions) checksum += item.score;
  return checksum;
}

Ensemble build_ensemble() {
  Ensemble model;
  model.format_version = 2;
  model.revision = "projection-workload-v1";
  model.base_score = 0.25;
  model.dictionary = FeatureDictionary(42);
  // Split features: ids 0..63, alternating numeric/categorical by slot.
  for (std::uint32_t slot = 0; slot < kUsedFeatures; ++slot) {
    FeatureSpec spec;
    spec.id = slot;
    spec.name = std::string("used_") + std::to_string(slot);
    spec.kind = (slot % 2 == 0) ? FeatureKind::Numeric : FeatureKind::Categorical;
    model.dictionary.add(std::move(spec));
  }
  // The rest of the million-feature dictionary is never referenced by a split.
  for (std::uint32_t id = kUsedFeatures; id < kDictionaryFeatures; ++id) {
    FeatureSpec spec;
    spec.id = id;
    spec.name = std::string("filler_") + std::to_string(id);
    spec.kind = FeatureKind::Numeric;
    model.dictionary.add(std::move(spec));
  }
  for (std::uint32_t t = 0; t < kTrees; ++t) {
    Tree tree;
    tree.name = std::string("tree_") + std::to_string(t);
    tree.group = "workload";
    tree.weight = 1.0;
    tree.nodes.reserve(kNodesPerTree);
    for (std::uint32_t i = 0; i < kNodesPerTree; ++i) {
      Node node;
      node.source_id = i;
      if (i >= kInternalPerTree) {
        node.leaf = true;
        node.leaf_value = 0.01 * static_cast<double>(i - kInternalPerTree + 1);
      } else {
        node.leaf = false;
        const auto slot = (i + t) % kUsedFeatures;
        node.feature_id = slot;
        node.missing = (i % 2 == 0) ? MissingDirection::Left : MissingDirection::Right;
        node.left = 2 * i + 1;
        node.right = 2 * i + 2;
        if (slot % 2 == 0) {
          node.split = SplitKind::NumericLessEqual;
          node.threshold = 0.0;
        } else {
          node.split = SplitKind::CategoryIn;
          node.threshold = 0.0;
          node.categories = {0, 2};
        }
      }
      tree.nodes.push_back(std::move(node));
    }
    model.trees.push_back(std::move(tree));
  }
  model.validate();
  return model;
}

std::vector<SparseRow> build_rows(std::uint32_t unused_per_row) {
  // Independent RNG streams so the split-feature values are byte-for-byte
  // identical regardless of how many filler entries a row shape carries.
  std::mt19937 used_rng(kRngSeed);
  std::mt19937 filler_rng(kRngSeed + 1);
  std::uniform_real_distribution<double> number(-10.0, 10.0);
  std::uniform_int_distribution<int> category(0, 3);
  std::vector<SparseRow> rows;
  rows.reserve(kRows);
  const std::uint64_t filler_space = kDictionaryFeatures - kUsedFeatures;
  for (std::uint32_t i = 0; i < kRows; ++i) {
    SparseRow row(std::to_string(i));
    for (std::uint32_t slot = 0; slot < kUsedFeatures; ++slot) {
      const bool numeric_slot = (slot % 2 == 0);
      const bool present = numeric_slot ? (i % 4 != 0) : (i % 5 != 0);
      if (!present) continue;
      if (numeric_slot) row.set_numeric(slot, number(used_rng));
      else row.set_category(slot, category(used_rng));
    }
    // Unused dictionary features: ids stay strictly in [kUsedFeatures,
    // kDictionaryFeatures), so they can never overwrite a split feature and
    // the projection must leave every one of them out.
    for (std::uint32_t j = 0; j < unused_per_row; ++j) {
      const auto filler_index =
          static_cast<std::uint32_t>((static_cast<std::uint64_t>(i) * unused_per_row + j) %
                                     filler_space);
      const auto id = kUsedFeatures + filler_index;
      row.set_numeric(id, number(filler_rng));
    }
    rows.push_back(std::move(row));
  }
  return rows;
}

struct WorkReport {
  std::uint64_t split_evaluations{};
  std::uint64_t input_entries{};
  std::uint64_t used_present{};
  std::uint64_t dropped_unused{};
  double sparse_ms{};
  double projection_ms{};
  double projected_predict_ms{};
  double checksum{};
};
WorkReport run_workload(const char* label, const std::vector<SparseRow>& rows,
                        const Ensemble& ensemble, const Predictor& predictor,
                        const ReferenceEvaluator& reference) {
  const auto& projection = predictor.model().projection;
  WorkReport report;
  report.split_evaluations = static_cast<std::uint64_t>(kRows) * kTrees * kInternalPerTree;
  for (const auto& row : rows) {
    report.input_entries += row.size();
    for (std::uint32_t slot = 0; slot < kUsedFeatures; ++slot)
      if (row.present(slot)) ++report.used_present;
  }
  report.dropped_unused = report.input_entries - report.used_present;

  // Baseline: every split performs a hash lookup into the row's unordered_map.
  const auto sparse_start = std::chrono::steady_clock::now();
  const auto sparse_predictions =
      predictor.predict_batch(rows, PredictOptions{false, std::nullopt});
  const auto sparse_stop = std::chrono::steady_clock::now();

  // Projection: each row is converted exactly once against one dense layout.
  const auto project_start = std::chrono::steady_clock::now();
  std::vector<ProjectedRow> projected;
  projected.reserve(rows.size());
  for (const auto& row : rows)
    projected.push_back(project_row(row, ensemble.dictionary, projection));
  const auto project_stop = std::chrono::steady_clock::now();

  // Projected path: every split resolves by direct slot index, no hashing.
  const auto fast_start = std::chrono::steady_clock::now();
  const auto fast_predictions =
      predictor.predict_batch_projected(projected, PredictOptions{false, std::nullopt});
  const auto fast_stop = std::chrono::steady_clock::now();

  report.sparse_ms = elapsed_ms(sparse_start, sparse_stop);
  report.projection_ms = elapsed_ms(project_start, project_stop);
  report.projected_predict_ms = elapsed_ms(fast_start, fast_stop);
  report.checksum = checksum_of(sparse_predictions);

  if (report.checksum != checksum_of(fast_predictions)) {
    std::cerr << label << ": checksum mismatch between sparse and projected paths\n";
    std::exit(1);
  }
  // The reference stays structurally independent and keeps sparse lookups.
  for (std::size_t i = 0; i < rows.size(); i += 997) {
    const auto ref = reference.evaluate(rows[i], PredictOptions{false, std::nullopt});
    const auto fast = predictor.predict_projected(projected[i], PredictOptions{false, std::nullopt});
    if (!compare_predictions(fast, ref).equal ||
        !compare_predictions(fast, sparse_predictions[i]).equal) {
      std::cerr << label << ": equivalence failure at row " << i << '\n';
      std::exit(1);
    }
  }
  return report;
}

void print_report(const char* label, std::uint32_t unused_per_row, const WorkReport& report) {
  const double total = report.projection_ms + report.projected_predict_ms;
  std::cout << "[" << label << "] unused_per_row=" << unused_per_row << '\n';
  std::cout << "  work sparse_hash_lookups=" << report.split_evaluations
            << " projection_input_entries=" << report.input_entries
            << " used_present_entries=" << report.used_present
            << " dropped_unused_entries=" << report.dropped_unused
            << " projected_slot_reads=" << report.split_evaluations << '\n';
  std::cout << "  timing sparse_predict_ms=" << report.sparse_ms
            << " projection_once_ms=" << report.projection_ms
            << " projected_predict_ms=" << report.projected_predict_ms
            << " projected_end_to_end_ms=" << total << '\n';
  // Traversal speedup isolates the repeated per-split access cost (hashing vs
  // a direct slot index); end-to-end additionally charges the one-time
  // projection conversion of each row.
  std::cout << "  speedup_traversal_only=" << report.sparse_ms / report.projected_predict_ms
            << " speedup_end_to_end=" << report.sparse_ms / total
            << " checksum=" << report.checksum << " equivalence=MATCH\n";
}

}  // namespace

int main() {
  const auto ensemble = build_ensemble();
  const auto compiled = Compiler{}.compile(ensemble);
  Predictor predictor(compiled);
  ReferenceEvaluator reference(ensemble);

  const auto& projection = predictor.model().projection;
  if (projection.slot_count() != kUsedFeatures) {
    std::cerr << "projection should cover exactly the " << kUsedFeatures << " split features\n";
    return 1;
  }

  std::cout << "config dictionary_features=" << kDictionaryFeatures
            << " used_features=" << kUsedFeatures
            << " projection_slots=" << projection.slot_count()
            << " trees=" << kTrees << " depth=" << kTreeDepth
            << " nodes_per_tree=" << kNodesPerTree
            << " rows=" << kRows << " numeric_density=" << kNumericDensity
            << " categorical_density=" << kCategoricalDensity
            << " rng_seed=" << kRngSeed << '\n';
  std::cout << "layout_token=" << projection.layout_token()
            << " dictionary_generation=" << projection.dictionary_generation() << '\n';

  WorkReport narrow;
  {
    // Scoped so the narrow row memory is released before the wide rows exist.
    const auto narrow_rows = build_rows(kNarrowUnusedPerRow);
    narrow = run_workload("narrow", narrow_rows, ensemble, predictor, reference);
  }
  print_report("narrow", kNarrowUnusedPerRow, narrow);

  WorkReport wide;
  {
    const auto wide_rows = build_rows(kWideUnusedPerRow);
    wide = run_workload("wide", wide_rows, ensemble, predictor, reference);
  }
  print_report("wide", kWideUnusedPerRow, wide);

  if (narrow.checksum != wide.checksum) {
    std::cerr << "unused features must not influence scores, but checksums differ\n";
    return 1;
  }
  std::cout << "reference_samples=202 all_checksums_identical=MATCH\n";
  return 0;
}
