#include "treecaliper/compiled.hpp"
#include "treecaliper/evidence.hpp"
#include "treecaliper/feature.hpp"
#include "treecaliper/inference.hpp"
#include "treecaliper/model.hpp"
#include "treecaliper/projection.hpp"
#include "treecaliper/reference.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace treecaliper;

namespace {
void usage() {
  std::cerr << "usage:\n  treecaliper_cli inspect MODEL\n  treecaliper_cli score MODEL ROW...\n  treecaliper_cli explain MODEL ROW...\n  treecaliper_cli compare MODEL ROW...\n";
}
std::string row_text(int argc, char** argv, int start) {
  std::ostringstream out; for (int i = start; i < argc; ++i) { if (i != start) out << ' '; out << argv[i]; } return out.str();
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
              << " features=" << compiled.dictionary.entries().size()
              << " projection_slots=" << compiled.projection.slot_count()
              << " layout_token=" << compiled.projection.layout_token()
              << " trees=" << compiled.trees.size() << '\n';
    return 0;
  }
  if (argc < 4) { usage(); return 2; }
  const auto row = parse_row(row_text(argc, argv, 3), source.dictionary, "cli-row");
  Predictor predictor(compiled);
  // The row is converted exactly once into the compiled plan's dense layout;
  // score/explain/compare all reuse that single projection.
  const auto projected = project_row(row, source.dictionary, predictor.model().projection);
  const auto prediction = predictor.predict_projected(projected);
  if (command == "score") {
    std::cout << std::setprecision(17) << prediction.score << '\n';
    for (const auto& tree : prediction.trees) std::cout << tree.tree << '\t' << tree.leaf_id << '\t' << tree.contribution << '\n';
  } else if (command == "explain") write_evidence(make_evidence(prediction), std::cout);
  else if (command == "compare") {
    // The reference stays structurally independent and keeps sparse lookups.
    const auto reference = ReferenceEvaluator(source).evaluate(row);
    const auto difference = compare_predictions(prediction, reference);
    std::cout << (difference.equal ? "MATCH" : "MISMATCH") << " delta=" << std::setprecision(17) << difference.score_delta
              << " projected_present=" << projected.present_count() << '\n';
    for (const auto& problem : difference.problems) std::cout << problem << '\n';
    return difference.equal ? 0 : 1;
  } else { usage(); return 2; }
  return 0;
} catch (const std::exception& error) {
  std::cerr << "treecaliper: " << error.what() << '\n'; return 1;
}

