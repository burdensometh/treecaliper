// TreeCaliper representative workload and parallelism verification harness.
//
// Modes:
//   treecaliper_workload MODEL
//       Legacy sparse-row throughput workload (100k rows x the given model).
//
//   treecaliper_workload parallel MODEL [rows=24] [repeats=3]
//                                      [threads=1,2,4,8] [capture=1] [seed=20261204]
//       Loads a model and scores a fixed seeded row set at several worker
//       counts. For every thread count it checks that scores are bit-identical,
//       per-tree order and canonical evidence bytes (and digests) are identical
//       to the serial run, that every prediction matches the independent
//       sequential ReferenceEvaluator within 1e-12, and that evidence
//       verifies. Prints a stable MATRIX/DETERMINISM/REFERENCE report and
//       exits non-zero if any check fails.
//
//   treecaliper_workload synth [rows=24] [repeats=3] [threads=1,2,4,8]
//                              [seed=20261204] [cancel_pairs=128]
//                              [deep_trees=256] [deep_depth=64]
//                              [bush_trees=128] [bush_levels=4] [emit=PATH]
//       Builds a fully deterministic large ensemble in memory: a cancellation
//       cohort (large opposite leaf scores with small residuals), a deep-chain
//       cohort (long paths, the serial hotspot) and a seeded complete-tree
//       cohort with diverse routing. Runs the same matrix checks. With
//       emit=PATH the generated model is also written to a .tcm fixture (so the
//       CLI and file-based probes can replay exactly it).
//
// All randomness comes from a seeded mt19937; there is no wall-clock or
// process-id input, so every run is reproducible.

#include "treecaliper/compiled.hpp"
#include "treecaliper/evidence.hpp"
#include "treecaliper/feature.hpp"
#include "treecaliper/inference.hpp"
#include "treecaliper/model.hpp"
#include "treecaliper/reference.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace treecaliper;

namespace {

using clock_type = std::chrono::steady_clock;

std::size_t parse_size(const std::string& text) {
  std::size_t used = 0;
  const unsigned long value = std::stoul(text, &used, 10);
  if (used != text.size() || value == 0) throw std::invalid_argument("expected positive integer: " + text);
  return static_cast<std::size_t>(value);
}

std::vector<std::size_t> parse_thread_list(const std::string& text) {
  std::vector<std::size_t> result;
  std::stringstream input(text);
  for (std::string part; std::getline(input, part, ',');) {
    if (part.empty()) throw std::invalid_argument("empty thread count in list: " + text);
    result.push_back(parse_size(part));
  }
  if (result.empty()) throw std::invalid_argument("thread list is empty");
  return result;
}

struct MatrixConfig {
  std::size_t rows = 24;
  std::size_t repeats = 3;
  std::vector<std::size_t> threads = {1, 2, 4, 8};
  bool capture = true;
  std::uint32_t seed = 20261204u;
};

struct SynthConfig : MatrixConfig {
  std::size_t cancel_pairs = 128;    // -> 2*cancel_pairs trivial cancellation trees
  std::size_t deep_trees = 256;      // long-path chain trees (the serial hotspot shape)
  unsigned deep_depth = 64;          // split nodes along every chain path
  std::size_t bush_trees = 128;      // seeded complete trees with diverse routing
  unsigned bush_levels = 4;
  std::string emit_path;
};

void apply_matrix_kv(const std::string& key, const std::string& value, MatrixConfig& config) {
  if (key == "rows") config.rows = parse_size(value);
  else if (key == "repeats") config.repeats = parse_size(value);
  else if (key == "threads") config.threads = parse_thread_list(value);
  else if (key == "capture") config.capture = (value == "1" || value == "true" || value == "yes");
  else if (key == "seed") config.seed = static_cast<std::uint32_t>(std::stoul(value));
  else throw std::invalid_argument("unknown matrix option: " + key);
}

void parse_matrix_kv(int argc, char** argv, MatrixConfig& config) {
  for (int i = 0; i < argc; ++i) {
    const std::string argument = argv[i];
    const auto equals = argument.find('=');
    if (equals == std::string::npos || equals == 0 || equals + 1 == argument.size())
      throw std::invalid_argument("expected key=value option, got: " + argument);
    apply_matrix_kv(argument.substr(0, equals), argument.substr(equals + 1), config);
  }
  if (config.rows == 0 || config.repeats == 0 || config.threads.empty())
    throw std::invalid_argument("rows, repeats and threads must be non-empty");
}

void parse_synth_kv(int argc, char** argv, SynthConfig& config) {
  for (int i = 0; i < argc; ++i) {
    const std::string argument = argv[i];
    const auto equals = argument.find('=');
    if (equals == std::string::npos || equals == 0 || equals + 1 == argument.size())
      throw std::invalid_argument("expected key=value option, got: " + argument);
    const std::string key = argument.substr(0, equals);
    const std::string value = argument.substr(equals + 1);
    if (key == "cancel_pairs") config.cancel_pairs = parse_size(value);
    else if (key == "deep_trees") config.deep_trees = parse_size(value);
    else if (key == "deep_depth") {
      const unsigned long depth = std::stoul(value);
      if (depth < 1 || depth > 1024) throw std::invalid_argument("deep_depth must be in [1,1024]");
      config.deep_depth = static_cast<unsigned>(depth);
    } else if (key == "bush_trees") config.bush_trees = parse_size(value);
    else if (key == "bush_levels") {
      const unsigned long levels = std::stoul(value);
      if (levels < 1 || levels > 12) throw std::invalid_argument("bush_levels must be in [1,12]");
      config.bush_levels = static_cast<unsigned>(levels);
    } else if (key == "emit") config.emit_path = value;
    else apply_matrix_kv(key, value, config);
  }
  if (config.rows == 0 || config.repeats == 0 || config.threads.empty())
    throw std::invalid_argument("rows, repeats and threads must be non-empty");
}

// Deterministic representative ensemble with three cohorts:
//  * cancel: large opposite leaf scores (1e12 and -(1e12)) with small residuals
//    on the dedicated cancel row (temperature=1) — cancellation stress;
//  * deep: long chain trees whose splits route every generated row down a
//    depth-deep path — the tree-by-tree serial hotspot shape;
//  * bush: seeded complete binary trees mixing numeric/categorical splits and
//    random missing directions — routing/path diversity.
Ensemble build_representative_ensemble(std::uint32_t seed, std::size_t cancel_pairs,
                                       std::size_t deep_trees, unsigned deep_depth,
                                       std::size_t bush_trees, unsigned bush_levels) {
  Ensemble model;
  model.format_version = 2;
  model.revision = "representative-seed-" + std::to_string(seed);
  model.base_score = 0.25;
  model.dictionary = FeatureDictionary(1);
  model.dictionary.add({10, "temperature", FeatureKind::Numeric, {"temp"}});
  model.dictionary.add({20, "rep_category", FeatureKind::Categorical, {"cat"}});
  model.dictionary.add({30, "pressure", FeatureKind::Numeric, {"press"}});
  model.dictionary.add({40, "humidity", FeatureKind::Numeric, {}});
  model.dictionary.add({50, "wind", FeatureKind::Numeric, {}});
  model.dictionary.add({60, "region", FeatureKind::Categorical, {}});

  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> numeric_threshold(-3.0, 3.0);
  std::uniform_real_distribution<double> wide_threshold(-10.0, 10.0);
  std::uniform_real_distribution<double> leaf_value(-5.0, 5.0);
  std::uniform_int_distribution<int> category_value(0, 5);
  std::uniform_int_distribution<int> direction(0, 1);

  constexpr double kCancelMagnitude = 1.0e12;

  auto add_cancel_tree = [&](const std::string& name, double right_leaf) {
    Tree tree;
    tree.name = name;
    tree.group = "cancel";
    tree.weight = 1.0;
    Node root{};
    root.source_id = 0;
    root.leaf = false;
    root.split = SplitKind::NumericLessEqual;
    root.feature_id = 10;
    // Every generated row has temperature in [-10,10] or is absent; a
    // threshold of -100 with missing direction RIGHT routes all of them to the
    // engineered right leaf. The left leaf is only reachable by an adversarial
    // out-of-range row and stays a valid model leaf.
    root.threshold = -100.0;
    root.missing = MissingDirection::Right;
    root.left = 1;
    root.right = 2;
    Node left_leaf{};
    left_leaf.source_id = 1;
    left_leaf.leaf = true;
    left_leaf.leaf_value = -1.0e15;
    Node right_leaf_node{};
    right_leaf_node.source_id = 2;
    right_leaf_node.leaf = true;
    right_leaf_node.leaf_value = right_leaf;
    tree.nodes = {root, left_leaf, right_leaf_node};
    model.trees.push_back(std::move(tree));
  };

  for (std::size_t k = 0; k < cancel_pairs; ++k) {
    const double residual = static_cast<double>(k + 1) * 1.0e-3;
    add_cancel_tree("cancel-plus-" + std::to_string(k), kCancelMagnitude + residual);
    add_cancel_tree("cancel-minus-" + std::to_string(k), -kCancelMagnitude);
  }

  const std::array<std::uint32_t, 5> feature_rotation{10, 20, 30, 40, 60};

  // Deep chain trees: split nodes live at even indices 0,2,...,2*(D-1), each
  // with a side leaf at the odd index and the chain child at the next even
  // index; the final leaf is at index 2*D. Dense source ids keep validation
  // and compilation happy. Splits are chosen so every generated row (numeric
  // values in [-10,10], categorical values in [0,5], or absent with missing
  // direction LEFT) follows the chain for all D levels.
  for (std::size_t t = 0; t < deep_trees; ++t) {
    Tree tree;
    tree.name = "deep-" + std::to_string(t);
    tree.group = "deep";
    tree.weight = (t % 9 == 0) ? 0.5 : 1.0;
    tree.nodes.resize(2 * deep_depth + 1);
    for (unsigned d = 0; d < deep_depth; ++d) {
      Node& split = tree.nodes[2 * d];
      split.source_id = static_cast<std::uint32_t>(2 * d);
      split.leaf = false;
      split.missing = MissingDirection::Left;
      split.left = static_cast<std::uint32_t>(2 * d + 2);    // chain continues
      split.right = static_cast<std::uint32_t>(2 * d + 1);  // side leaf
      const std::uint32_t feature_id = feature_rotation[(t + d) % feature_rotation.size()];
      split.feature_id = feature_id;
      if (feature_id == 20 || feature_id == 60) {
        split.split = SplitKind::CategoryIn;
        split.categories = {0, 1, 2, 3, 4, 5};
      } else {
        split.split = SplitKind::NumericLessEqual;
        split.threshold = 100.0;  // all generated numeric values are <= 100
      }
      Node& side_leaf = tree.nodes[2 * d + 1];
      side_leaf.source_id = static_cast<std::uint32_t>(2 * d + 1);
      side_leaf.leaf = true;
      side_leaf.leaf_value = leaf_value(rng);
    }
    Node& terminal = tree.nodes[2 * deep_depth];
    terminal.source_id = static_cast<std::uint32_t>(2 * deep_depth);
    terminal.leaf = true;
    terminal.leaf_value = leaf_value(rng);
    model.trees.push_back(std::move(tree));
  }

  // Bush cohort: seeded complete binary trees with ordinary thresholds,
  // random category sets and random missing directions for routing diversity.
  const std::size_t split_nodes = (std::size_t{1} << bush_levels) - 1;
  const std::size_t total_nodes = (std::size_t{1} << (bush_levels + 1)) - 1;
  for (std::size_t t = 0; t < bush_trees; ++t) {
    Tree tree;
    tree.name = "bush-" + std::to_string(t);
    tree.group = "bulk";
    if (t % 11 == 0) tree.weight = 0.25;
    else if (t % 7 == 0) tree.weight = 2.0;
    else tree.weight = 1.0;
    tree.nodes.resize(total_nodes);
    for (std::size_t i = 0; i < total_nodes; ++i) {
      Node& node = tree.nodes[i];
      node.source_id = static_cast<std::uint32_t>(i);
      if (i >= split_nodes) {
        node.leaf = true;
        node.leaf_value = leaf_value(rng);
        continue;
      }
      node.leaf = false;
      node.missing = direction(rng) == 0 ? MissingDirection::Left : MissingDirection::Right;
      node.left = static_cast<std::uint32_t>(2 * i + 1);
      node.right = static_cast<std::uint32_t>(2 * i + 2);
      const std::uint32_t feature_id = feature_rotation[(t + i) % feature_rotation.size()];
      node.feature_id = feature_id;
      if (feature_id == 20 || feature_id == 60) {
        node.split = SplitKind::CategoryIn;
        const int category_count = 1 + static_cast<int>(rng() % 3);
        for (int c = 0; c < category_count; ++c) node.categories.push_back(category_value(rng));
      } else {
        node.split = SplitKind::NumericLessEqual;
        node.threshold = feature_id == 40 ? wide_threshold(rng) : numeric_threshold(rng);
      }
    }
    model.trees.push_back(std::move(tree));
  }

  model.validate();
  return model;
}

// Fixed seeded row set covering every dictionary feature. The first row is the
// dedicated cancellation row used by the cancel cohort.
std::vector<SparseRow> make_representative_rows(const Ensemble& model, std::size_t count,
                                                std::uint32_t seed, bool include_cancel_row) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> numeric(-10.0, 10.0);
  std::uniform_int_distribution<int> category(0, 5);
  std::vector<SparseRow> rows;
  rows.reserve(count);
  if (include_cancel_row && count > 0) {
    SparseRow cancel_row("cancel-row");
    cancel_row.set_numeric(10, 1.0);   // 1 <= 0 is false -> right (engineered) leaf
    cancel_row.set_category(20, 3);
    cancel_row.set_numeric(30, 8.0);
    cancel_row.set_numeric(40, 2.0);
    cancel_row.set_numeric(50, -1.0);
    cancel_row.set_category(60, 2);
    rows.push_back(std::move(cancel_row));
  }
  while (rows.size() < count) {
    SparseRow row("workload-" + std::to_string(rows.size()));
    for (const FeatureSpec& spec : model.dictionary.entries()) {
      if (spec.kind == FeatureKind::Numeric) {
        if (rng() % 4 != 0) row.set_numeric(spec.id, numeric(rng));
      } else {
        if (rng() % 3 != 0) row.set_category(spec.id, category(rng));
      }
    }
    rows.push_back(std::move(row));
  }
  return rows;
}

struct RowArtifact {
  std::string canonical_bytes;
  std::string digest;
  double score{};
};

int run_matrix(const Ensemble& source, const CompiledModel& compiled,
               const std::vector<SparseRow>& rows, const MatrixConfig& config,
               const std::string& label) {
  Predictor predictor(compiled);
  ReferenceEvaluator reference(source);

  std::vector<std::vector<RowArtifact>> artifacts(config.threads.size());
  std::vector<double> best_ms(config.threads.size(), std::numeric_limits<double>::infinity());
  bool determinism_ok = true;
  bool reference_ok = true;
  bool evidence_ok = true;

  for (std::size_t ti = 0; ti < config.threads.size(); ++ti) {
    const std::size_t workers = config.threads[ti];
    const PredictOptions options{config.capture, std::nullopt, workers};

    for (const SparseRow& row : rows) {
      auto warmup = predictor.predict(row, options);
      (void)warmup;
    }
    for (std::size_t repeat = 0; repeat < config.repeats; ++repeat) {
      const auto start = clock_type::now();
      double checksum = 0.0;
      for (const SparseRow& row : rows) {
        auto prediction = predictor.predict(row, options);
        checksum += prediction.score;
      }
      const auto stop = clock_type::now();
      const double milliseconds =
          std::chrono::duration<double, std::milli>(stop - start).count();
      best_ms[ti] = std::min(best_ms[ti], milliseconds);
    }

    artifacts[ti].reserve(rows.size());
    double checksum = 0.0;
    std::size_t reference_mismatches = 0;
    std::size_t evidence_invalid = 0;
    double max_score_delta = 0.0;

    for (const SparseRow& row : rows) {
      Prediction prediction = predictor.predict(row, options);
      checksum += prediction.score;
      PathEvidence evidence = make_evidence(prediction);
      const std::string bytes = canonical_evidence(evidence, false);
      artifacts[ti].push_back({bytes, evidence.digest, prediction.score});

      Prediction expected = reference.evaluate(row, PredictOptions{config.capture, std::nullopt});
      const Difference difference = compare_predictions(prediction, expected, 1e-12);
      max_score_delta = std::max(max_score_delta, std::abs(difference.score_delta));
      if (!difference.equal) {
        reference_ok = false;
        ++reference_mismatches;
        std::cerr << "  reference mismatch: threads=" << workers << " row=" << row.key() << '\n';
        for (const std::string& problem : difference.problems) std::cerr << "    " << problem << '\n';
      }

      if (config.capture) {
        const Verification verification = verify_evidence(predictor, row, evidence);
        if (!verification.valid) {
          evidence_ok = false;
          ++evidence_invalid;
          std::cerr << "  evidence invalid: threads=" << workers << " row=" << row.key()
                    << " code=" << verification.code << " detail=" << verification.detail << '\n';
        }
      }
    }

    if (ti > 0) {
      for (std::size_t r = 0; r < rows.size(); ++r) {
        const RowArtifact& golden = artifacts[0][r];
        const RowArtifact& current = artifacts[ti][r];
        if (current.score != golden.score) {
          determinism_ok = false;
          std::cerr << "  score bit mismatch: threads=" << workers << " vs " << config.threads[0]
                    << " row=" << rows[r].key() << '\n';
        }
        if (current.digest != golden.digest) {
          determinism_ok = false;
          std::cerr << "  evidence digest mismatch: threads=" << workers << " vs " << config.threads[0]
                    << " row=" << rows[r].key() << '\n';
        }
        if (current.canonical_bytes != golden.canonical_bytes) {
          determinism_ok = false;
          std::cerr << "  canonical evidence bytes mismatch: threads=" << workers << " vs "
                    << config.threads[0] << " row=" << rows[r].key() << '\n';
        }
      }
    }

    const double speedup = best_ms[0] / best_ms[ti];
    std::cout << "MATRIX " << label << " threads=" << workers
              << " best_ms=" << std::fixed << std::setprecision(3) << best_ms[ti]
              << " checksum=" << std::setprecision(17) << checksum
              << std::setprecision(3) << " speedup_vs_t1=" << speedup
              << " ref_mismatches=" << reference_mismatches
              << " max_score_delta=" << max_score_delta
              << " evidence_invalid=" << evidence_invalid << '\n';
  }

  if (!rows.empty() && rows[0].key() == "cancel-row") {
    const RowArtifact& cancel = artifacts[0][0];
    std::cout << "DETAIL cancel-row score=" << std::setprecision(17) << cancel.score
              << " digest=" << cancel.digest << '\n';
  }

  std::cout << "DETERMINISM " << (determinism_ok ? "ok" : "FAIL")
            << " worker_counts=" << config.threads.size() << " rows=" << rows.size()
            << " (bit-identical totals, model-ordered contributions, byte-identical evidence)\n";
  std::cout << "REFERENCE " << (reference_ok ? "ok" : "FAIL")
            << " (independent sequential ReferenceEvaluator, tolerance 1e-12)\n";
  std::cout << "EVIDENCE " << (evidence_ok ? "ok" : "FAIL")
            << " (digest and replay verification)\n";
  const bool success = determinism_ok && reference_ok && evidence_ok;
  std::cout << "WORKLOAD " << label << " RESULT " << (success ? "ok" : "FAILED") << '\n';
  return success ? 0 : 1;
}

int run_legacy(const std::string& model_path) {
  auto model = load_model(model_path);
  Predictor predictor(Compiler{}.compile(model));
  ReferenceEvaluator reference(model);
  std::mt19937 rng(731);
  std::uniform_real_distribution<double> number(-10, 10);
  std::uniform_int_distribution<int> category(0, 5);
  std::vector<SparseRow> rows;
  rows.reserve(100000);
  for (int i = 0; i < 100000; ++i) {
    SparseRow row(std::to_string(i));
    if (i % 4) row.set_numeric(10, number(rng));
    if (i % 3) row.set_category(20, category(rng));
    if (i % 5) row.set_numeric(30, number(rng));
    rows.push_back(std::move(row));
  }
  const auto start = clock_type::now();
  auto result = predictor.predict_batch(rows, PredictOptions{false, std::nullopt});
  const auto stop = clock_type::now();
  double checksum = 0;
  for (const auto& item : result) checksum += item.score;
  for (std::size_t i = 0; i < rows.size(); i += 997)
    if (!compare_predictions(predictor.predict(rows[i]), reference.evaluate(rows[i])).equal) {
      std::cerr << "reference mismatch\n";
      return 1;
    }
  std::cout << "rows=" << rows.size()
            << " elapsed_ms=" << std::chrono::duration_cast<std::chrono::milliseconds>(stop - start).count()
            << " checksum=" << checksum << " reference_samples=101\n";
  return 0;
}

int run_parallel(const std::string& model_path, int kv_argc, char** kv_argv) {
  MatrixConfig config;
  parse_matrix_kv(kv_argc, kv_argv, config);
  Ensemble model = load_model(model_path);
  CompiledModel compiled = Compiler{}.compile(model);
  std::vector<SparseRow> rows = make_representative_rows(model, config.rows, config.seed, false);
  std::cout << "WORKLOAD mode=parallel model=" << model_path << " revision=" << model.revision
            << " trees=" << model.trees.size() << " features=" << model.dictionary.entries().size()
            << " rows=" << rows.size() << " seed=" << config.seed << '\n';
  return run_matrix(model, compiled, rows, config, "parallel");
}

int run_synth(int kv_argc, char** kv_argv) {
  SynthConfig config;
  parse_synth_kv(kv_argc, kv_argv, config);
  Ensemble model = build_representative_ensemble(
      config.seed, config.cancel_pairs, config.deep_trees, config.deep_depth,
      config.bush_trees, config.bush_levels);
  CompiledModel compiled = Compiler{}.compile(model);
  if (!config.emit_path.empty()) {
    save_model(model, config.emit_path);
    std::cout << "EMIT path=" << config.emit_path << " trees=" << model.trees.size()
              << " nodes=" << [&] { std::size_t n = 0; for (const auto& t : model.trees) n += t.nodes.size(); return n; }()
              << " seed=" << config.seed << '\n';
  }
  std::vector<SparseRow> rows = make_representative_rows(model, config.rows, config.seed, true);
  std::cout << "WORKLOAD mode=synth revision=" << model.revision << " trees=" << model.trees.size()
            << " (cancel=" << config.cancel_pairs * 2 << ", deep=" << config.deep_trees
            << "x" << config.deep_depth << ", bush=" << config.bush_trees << "x" << config.bush_levels
            << ") rows=" << rows.size() << " seed=" << config.seed << " threads=";
  for (std::size_t i = 0; i < config.threads.size(); ++i) { if (i) std::cout << ','; std::cout << config.threads[i]; }
  std::cout << '\n';
  return run_matrix(model, compiled, rows, config, "synth");
}

void usage() {
  std::cerr
      << "usage:\n"
      << "  treecaliper_workload MODEL\n"
      << "  treecaliper_workload parallel MODEL [rows=N] [repeats=N] [threads=1,2,4,8] [capture=0|1] [seed=N]\n"
      << "  treecaliper_workload synth [rows=N] [repeats=N] [threads=1,2,4,8] [capture=0|1] [seed=N]\n"
      << "                             [cancel_pairs=N] [deep_trees=N] [deep_depth=N]\n"
      << "                             [bush_trees=N] [bush_levels=N] [emit=PATH]\n";
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc >= 2 && std::string(argv[1]) == "synth") return run_synth(argc - 2, argv + 2);
  if (argc >= 3 && std::string(argv[1]) == "parallel") return run_parallel(argv[2], argc - 3, argv + 3);
  if (argc == 2) return run_legacy(argv[1]);
  usage();
  return 2;
} catch (const std::exception& error) {
  std::cerr << "treecaliper_workload: " << error.what() << '\n';
  return 1;
}
