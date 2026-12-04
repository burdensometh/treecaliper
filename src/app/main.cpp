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
  std::cerr << "usage:\n  treecaliper_cli inspect MODEL\n  treecaliper_cli score MODEL [--threads N] ROW...\n  treecaliper_cli explain MODEL [--threads N] ROW...\n  treecaliper_cli compare MODEL [--threads N] ROW...\n";
}
std::string row_text(const std::vector<std::string>& tokens) {
  std::ostringstream out; for (std::size_t i = 0; i < tokens.size(); ++i) { if (i) out << ' '; out << tokens[i]; } return out.str();
}
// Extracts optional --threads N / --threads=N flags from the row arguments.
// Returns the worker count (0 = auto via environment/hardware).
std::size_t extract_threads(std::vector<std::string>& args) {
  std::size_t threads = 0;
  std::vector<std::string> kept;
  kept.reserve(args.size());
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string& arg = args[i];
    if (arg.rfind("--threads=", 0) == 0) {
      threads = static_cast<std::size_t>(std::stoul(arg.substr(std::string("--threads=").size())));
    } else if (arg == "--threads") {
      if (i + 1 >= args.size()) throw std::invalid_argument("--threads requires a value");
      threads = static_cast<std::size_t>(std::stoul(args[++i]));
    } else {
      kept.push_back(arg);
    }
  }
  args.swap(kept);
  return threads;
}
}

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
  if (argc < 4) { usage(); return 2; }
  std::vector<std::string> row_args;
  for (int i = 3; i < argc; ++i) row_args.emplace_back(argv[i]);
  const std::size_t threads = extract_threads(row_args);
  const auto row = parse_row(row_text(row_args), source.dictionary, "cli-row");
  Predictor predictor(compiled);
  const PredictOptions options{true, std::nullopt, threads};
  const auto prediction = predictor.predict(row, options);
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

