#include "treecaliper/bounds.hpp"
#include "treecaliper/compiled.hpp"
#include "treecaliper/evidence.hpp"
#include "treecaliper/feature.hpp"
#include "treecaliper/inference.hpp"
#include "treecaliper/model.hpp"
#include "treecaliper/reference.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace treecaliper;

namespace {
void usage() {
  std::cerr << "usage:\n  treecaliper_cli inspect MODEL\n  treecaliper_cli score MODEL ROW...\n"
            << "  treecaliper_cli explain MODEL ROW...\n  treecaliper_cli compare MODEL ROW...\n"
            << "  treecaliper_cli classify MODEL THRESHOLD [--group GROUP] [--verify] ROW...\n";
}
std::string row_text(int argc, char** argv, int start) {
  std::ostringstream out; for (int i = start; i < argc; ++i) { if (i != start) out << ' '; out << argv[i]; } return out.str();
}
double parse_threshold(const std::string& text) {
  std::size_t used = 0;
  double value{};
  try { value = std::stod(text, &used); }
  catch (...) { throw std::invalid_argument("invalid threshold " + text); }
  if (used != text.size() || !std::isfinite(value)) throw std::invalid_argument("threshold must be a finite number");
  return value;
}
const char* label_text(BinaryLabel label) { return label == BinaryLabel::Positive ? "positive" : "negative"; }
}  // namespace

int main(int argc, char** argv) try {
  if (argc < 3) { usage(); return 2; }
  const std::string command = argv[1];
  const auto source = load_model(argv[2]);
  const auto compiled = Compiler{}.compile(source);
  if (command == "inspect") {
    std::cout << "revision=" << compiled.revision << " fingerprint=" << compiled.fingerprint
              << " dictionary_generation=" << compiled.dictionary_generation
              << " features=" << compiled.dictionary.entries().size() << " trees=" << compiled.trees.size() << '\n';
    return 0;
  }
  Predictor predictor(compiled);
  if (command == "classify") {
    // classify MODEL THRESHOLD [--group GROUP] [--verify] ROW...
    if (argc < 4) { usage(); return 2; }
    const double threshold = parse_threshold(argv[3]);
    EarlyStopOptions options; options.threshold = threshold;
    bool verify = false;
    int cursor = 4;
    for (; cursor < argc; ++cursor) {
      const std::string flag = argv[cursor];
      if (flag == "--group") {
        if (cursor + 1 >= argc) throw std::invalid_argument("--group requires a value");
        options.group = argv[++cursor];
      } else if (flag == "--verify") {
        verify = true;
      } else {
        break;
      }
    }
    const auto row = parse_row(row_text(argc, argv, cursor), source.dictionary, "cli-row");
    const auto decision = predictor.classify(row, options);
    std::cout << "label=" << label_text(decision.label) << " score=" << std::setprecision(17) << decision.score
              << " threshold=" << std::setprecision(17) << threshold << '\n';
    const auto& proof = decision.proof;
    std::cout << "proof decision=" << proof.decision
              << " stopped_early=" << (proof.stopped_early ? 1 : 0)
              << " evaluated=" << proof.evaluated_count << " skipped=" << proof.skipped_count
              << " partial_score=" << std::setprecision(17) << proof.partial_score << '\n';
    std::cout << "remaining_bounds=[" << std::setprecision(17) << proof.remaining_lower << ", "
              << std::setprecision(17) << proof.remaining_upper << "]\n";
    std::cout << "worst_score_bounds=[" << std::setprecision(17) << proof.worst_lower << ", "
              << std::setprecision(17) << proof.worst_upper << "]\n";
    std::cout << "rationale=" << proof.rationale << '\n';
    for (const auto& tree : decision.trees)
      std::cout << "eval_tree " << tree.tree << '\t' << tree.leaf_id << '\t' << tree.contribution << '\n';
    if (verify) {
      // Independent full execution: both the compiled full path and the
      // structurally separate reference evaluator must yield the same label.
      const PredictOptions full_options{false, options.group};
      const auto full = predictor.predict(row, full_options);
      const auto reference = ReferenceEvaluator(source).evaluate(row, full_options);
      const auto full_label = full.score > threshold ? BinaryLabel::Positive : BinaryLabel::Negative;
      const auto reference_label = reference.score > threshold ? BinaryLabel::Positive : BinaryLabel::Negative;
      const bool ok = full_label == decision.label && reference_label == decision.label &&
                      compare_predictions(full, reference).equal;
      std::cout << "independent_full_execution=" << (ok ? "CONFIRMED" : "REJECTED")
                << " full_score=" << std::setprecision(17) << full.score
                << " reference_score=" << std::setprecision(17) << reference.score
                << " full_label=" << label_text(full_label) << " reference_label=" << label_text(reference_label) << '\n';
      if (!ok) return 1;
    }
    return 0;
  }
  if (argc < 4) { usage(); return 2; }
  const auto row = parse_row(row_text(argc, argv, 3), source.dictionary, "cli-row");
  const auto prediction = predictor.predict(row);
  if (command == "score") {
    std::cout << std::setprecision(17) << prediction.score << '\n';
    for (const auto& tree : prediction.trees) std::cout << tree.tree << '\t' << tree.leaf_id << '\t' << tree.contribution << '\n';
  } else if (command == "explain") write_evidence(make_evidence(prediction), std::cout);
  else if (command == "compare") {
    const auto reference = ReferenceEvaluator(source).evaluate(row);
    const auto difference = compare_predictions(prediction, reference);
    std::cout << (difference.equal ? "MATCH" : "MISMATCH") << " delta=" << std::setprecision(17) << difference.score_delta << '\n';
    for (const auto& problem : difference.problems) std::cout << problem << '\n';
    return difference.equal ? 0 : 1;
  } else { usage(); return 2; }
  return 0;
} catch (const std::exception& error) {
  std::cerr << "treecaliper: " << error.what() << '\n'; return 1;
}

