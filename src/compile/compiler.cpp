#include "treecaliper/compiled.hpp"
#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>

namespace treecaliper {
namespace {

void visit(const Tree& tree, std::uint32_t index, std::vector<unsigned char>& state) {
  if (index >= tree.nodes.size()) throw std::invalid_argument("tree child is out of bounds");
  if (state[index] == 1) throw std::invalid_argument("tree contains a cycle at node " + std::to_string(index));
  if (state[index] == 2) return;
  state[index] = 1;
  const auto& node = tree.nodes[index];
  if (!node.leaf) { visit(tree, node.left, state); visit(tree, node.right, state); }
  state[index] = 2;
}

std::string fnv1a(std::string_view text) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (const unsigned char byte : text) { hash ^= byte; hash *= 1099511628211ULL; }
  std::ostringstream out; out << std::hex << std::setfill('0') << std::setw(16) << hash;
  return out.str();
}

}  // namespace

CompiledModel Compiler::compile(const Ensemble& model) const {
  model.validate();
  CompiledModel result;
  result.fingerprint = semantic_fingerprint(model);
  result.revision = model.revision;
  result.dictionary_generation = model.dictionary.generation();
  result.base_score = model.base_score;
  result.dictionary = model.dictionary;
  // The projection covers exactly the features referenced by tree splits,
  // regardless of how large the source feature dictionary is.
  result.projection = FeatureProjection::build(model);
  result.trees.reserve(model.trees.size());
  for (const auto& tree : model.trees) {
    std::vector<unsigned char> state(tree.nodes.size());
    visit(tree, 0, state);
    if (std::any_of(state.begin(), state.end(), [](unsigned char value) { return value == 0; }))
      throw std::invalid_argument("tree " + tree.name + " has unreachable nodes");
    CompiledTree compiled{tree.name, tree.group, tree.weight, {}};
    compiled.nodes.reserve(tree.nodes.size());
    for (const auto& node : tree.nodes) {
      CompiledNode target{node.source_id, node.leaf, node.leaf_value, node.split,
                          node.feature_id, kInvalidSlot, node.threshold, node.categories,
                          node.missing, node.left, node.right};
      if (!node.leaf) {
        target.feature_slot = result.projection.slot_for(node.feature_id);
        if (target.feature_slot == kInvalidSlot)
          throw std::logic_error("split feature missing from compiled projection");
      }
      if (target.split == SplitKind::CategoryIn) {
        std::sort(target.categories.begin(), target.categories.end());
        target.categories.erase(std::unique(target.categories.begin(), target.categories.end()), target.categories.end());
      }
      compiled.nodes.push_back(std::move(target));
    }
    result.trees.push_back(std::move(compiled));
  }
  return result;
}

std::string Compiler::semantic_fingerprint(const Ensemble& model) {
  return "fnv1a64:" + fnv1a(canonical_model_text(model));
}

}  // namespace treecaliper
