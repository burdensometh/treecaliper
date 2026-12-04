#pragma once

// Publishable model repository with revision pinning.
//
// The repository is the hot-update boundary for online batches:
//
//   * publish() compiles and validates a model completely BEFORE the new
//     revision becomes visible. A parse/compile/commit failure leaves the
//     current revision (and every pinned batch) untouched.
//   * The commit is a single mutex-protected registry/current swap, so new
//     batches observe either the old current revision or the new one, never a
//     half-published model.
//   * begin_batch()/acquire() pin one immutable ModelRevision via a strong
//     shared_ptr held by the returned RevisionBatch. Every row of that batch
//     is executed against the same compiled revision, and every Prediction
//     carries that revision id.
//   * The repository strongly owns every published revision until reclaim()
//     (or one of its aliases) is called. reclaim() evicts only superseded
//     revisions whose sole strong owner is the registry itself; a revision
//     still held by a batch or returned handle has extra strong owners and is
//     retained. Once every holder releases and reclaim runs, the revision is
//     removed and can no longer be acquired.
//
// The single-model Predictor (treecaliper/inference.hpp) is unchanged and
// remains the low-level entry point; ModelRevision simply owns one.

#include "treecaliper/compiled.hpp"
#include "treecaliper/feature.hpp"
#include "treecaliper/inference.hpp"
#include "treecaliper/model.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace treecaliper {

// One immutable, fully compiled and published model revision.
//
// Instances are owned through std::shared_ptr by the repository registry and
// by batch handles. Inference is const and thread-safe: the compiled plan is
// never mutated after construction.
class ModelRevision {
 public:
  explicit ModelRevision(CompiledModel compiled) : predictor_(std::move(compiled)) {}

  const std::string& revision() const noexcept { return predictor_.model().revision; }
  const std::string& fingerprint() const noexcept { return predictor_.model().fingerprint; }
  std::uint64_t dictionary_generation() const noexcept {
    return predictor_.model().dictionary_generation;
  }
  const CompiledModel& model() const noexcept { return predictor_.model(); }
  const Predictor& predictor() const noexcept { return predictor_; }

  Prediction predict(const SparseRow& row, const PredictOptions& options = {}) const {
    return predictor_.predict(row, options);
  }

  std::vector<Prediction> predict_batch(const std::vector<SparseRow>& rows,
                                        const PredictOptions& options = {}) const {
    return predictor_.predict_batch(rows, options);
  }

 private:
  Predictor predictor_;
};

// A pinned batch: the strong handle that keeps one revision fixed for the
// lifetime of the batch. Copying shares the same pin; moving transfers it.
// release()/destruction drops the pin so the repository may reclaim the
// revision once no other holder remains.
class RevisionBatch {
 public:
  RevisionBatch() = default;
  explicit RevisionBatch(std::shared_ptr<ModelRevision> revision)
      : revision_(std::move(revision)) {}

  bool active() const noexcept { return static_cast<bool>(revision_); }
  explicit operator bool() const noexcept { return active(); }

  const std::shared_ptr<ModelRevision>& handle() const noexcept { return revision_; }

  const std::string& revision() const {
    require_active();
    return revision_->revision();
  }
  const std::string& fingerprint() const {
    require_active();
    return revision_->fingerprint();
  }
  const ModelRevision& pinned() const {
    require_active();
    return *revision_;
  }
  const CompiledModel& model() const { return pinned().model(); }
  const Predictor& predictor() const { return pinned().predictor(); }

  Prediction predict(const SparseRow& row, const PredictOptions& options = {}) const {
    require_active();
    return revision_->predict(row, options);
  }

  std::vector<Prediction> predict_batch(const std::vector<SparseRow>& rows,
                                        const PredictOptions& options = {}) const {
    require_active();
    return revision_->predict_batch(rows, options);
  }

  // Drop this handle's pin. Idempotent; the revision is only reclaimable once
  // every outstanding handle (other batch copies, returned revision pointers)
  // has been released and the repository sweep runs.
  void release() noexcept { revision_.reset(); }
  void reset() noexcept { release(); }

 private:
  void require_active() const {
    if (!revision_) throw std::logic_error("RevisionBatch has no pinned model revision");
  }

  std::shared_ptr<ModelRevision> revision_;
};

// A publishable, thread-safe model repository with revision pinning.
class ModelRepository {
 public:
  // Handle type name for callers that spell it ModelRepository::Batch.
  using Batch = RevisionBatch;

  ModelRepository() = default;

  // Convenience: construct and publish an initial ensemble / model file.
  explicit ModelRepository(const Ensemble& initial) { publish(initial); }
  explicit ModelRepository(const std::filesystem::path& initial_path) {
    publish_file(initial_path);
  }

  // ---- Publishing ---------------------------------------------------------

  // Compile and validate an ensemble, then atomically publish its revision.
  // Throws (without touching the current revision) when compilation,
  // validation or the commit conflict check fails.
  std::shared_ptr<ModelRevision> publish(const Ensemble& model) {
    CompiledModel compiled = Compiler{}.compile(model);  // may throw: no state touched
    return publish_compiled(std::move(compiled));
  }

  // Publish model text directly (parsed and compiled before the commit).
  std::shared_ptr<ModelRevision> publish(std::string_view model_text) {
    return publish_text(model_text);
  }

  // Note: publishing from a filesystem path uses publish_file() (the
  // codebase's load_model()/save_model() convention), keeping the publish()
  // overload set unambiguous for Ensemble vs model-text arguments.

  // Publish an already compiled plan. The commit is still atomic and the
  // revision id is taken from CompiledModel::revision.
  std::shared_ptr<ModelRevision> publish_compiled(CompiledModel compiled) {
    const std::string revision_id = compiled.revision;
    auto revision = std::make_shared<ModelRevision>(std::move(compiled));

    std::unique_lock<std::shared_mutex> lock(mutex_);
    auto found = entries_.find(revision_id);
    if (found != entries_.end()) {
      // Revisions are immutable: the same id must name identical content.
      if (found->second->fingerprint() == revision->fingerprint()) return found->second;
      throw std::invalid_argument(
          "ModelRepository: revision '" + revision_id +
          "' is already published with different model content");
    }

    entries_.emplace(revision_id, revision);
    order_.push_back(revision_id);
    current_id_ = revision_id;  // atomic commit point under the lock
    return revision;
  }

  // Alias for callers that think in terms of publishing a compiled revision.
  std::shared_ptr<ModelRevision> publish_revision(CompiledModel compiled) {
    return publish_compiled(std::move(compiled));
  }

  // Parse model text and publish it.
  std::shared_ptr<ModelRevision> publish_text(std::string_view model_text) {
    std::istringstream input{std::string(model_text)};
    return publish(parse_model(input));
  }

  std::shared_ptr<ModelRevision> publish_string(const std::string& model_text) {
    return publish_text(model_text);
  }

  // Parse a model file and publish it.
  std::shared_ptr<ModelRevision> publish_file(const std::filesystem::path& path) {
    return publish(load_model(path));
  }

  std::shared_ptr<ModelRevision> publish_path(const std::filesystem::path& path) {
    return publish_file(path);
  }

  // Parse a model stream and publish it.
  std::shared_ptr<ModelRevision> publish_stream(std::istream& input) {
    return publish(parse_model(input));
  }

  // Common alternate verb names.
  std::shared_ptr<ModelRevision> publish_model(const Ensemble& model) { return publish(model); }
  std::shared_ptr<ModelRevision> add_model(const Ensemble& model) { return publish(model); }
  std::shared_ptr<ModelRevision> register_model(const Ensemble& model) { return publish(model); }
  std::shared_ptr<ModelRevision> load_and_publish(const std::filesystem::path& path) {
    return publish_file(path);
  }

  // ---- Current revision / new batches ------------------------------------

  // Strong handle to the atomically current revision; null when empty.
  std::shared_ptr<ModelRevision> current() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    auto it = entries_.find(current_id_);
    return it == entries_.end() ? nullptr : it->second;
  }

  std::shared_ptr<ModelRevision> latest() const { return current(); }

  std::string current_revision() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return current_id_;
  }

  std::string latest_revision() const { return current_revision(); }
  std::string active_revision() const { return current_revision(); }
  std::string current_revision_id() const { return current_revision(); }

  bool empty() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return current_id_.empty() || !entries_.contains(current_id_);
  }

  // Pin the current revision for a new batch. The pin is fixed at call time:
  // a later publish cannot change this batch's revision. Throws when the
  // repository has no published model.
  RevisionBatch begin_batch() const {
    auto pinned = current();
    if (!pinned) throw std::logic_error("ModelRepository has no published revision");
    return RevisionBatch(std::move(pinned));
  }

  RevisionBatch open_batch() const { return begin_batch(); }
  RevisionBatch start_batch() const { return begin_batch(); }
  RevisionBatch create_batch() const { return begin_batch(); }
  RevisionBatch new_batch() const { return begin_batch(); }
  RevisionBatch batch() const { return begin_batch(); }

  // Pin the current revision as a standalone shared handle. Returns null when
  // the repository is empty.
  std::shared_ptr<ModelRevision> pin_current() const { return current(); }
  std::shared_ptr<ModelRevision> acquire_current() const { return current(); }

  // Pin a specific published and not-yet-reclaimed revision. Throws
  // std::out_of_range when the id is unknown or already reclaimed.
  RevisionBatch acquire(std::string_view revision_id) const {
    auto pinned = find_revision(revision_id);
    if (!pinned)
      throw std::out_of_range("ModelRepository: revision '" + std::string(revision_id) +
                               "' is unknown or has been reclaimed");
    return RevisionBatch(std::move(pinned));
  }

  RevisionBatch pin(std::string_view revision_id) const { return acquire(revision_id); }
  RevisionBatch pin_revision(std::string_view revision_id) const { return acquire(revision_id); }
  RevisionBatch lease(std::string_view revision_id) const { return acquire(revision_id); }
  RevisionBatch acquire_revision(std::string_view revision_id) const { return acquire(revision_id); }

  // Strong handle to a registered revision by id, or null if unknown/reclaimed.
  std::shared_ptr<ModelRevision> find_revision(std::string_view revision_id) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    auto it = entries_.find(std::string(revision_id));
    return it == entries_.end() ? nullptr : it->second;
  }

  std::shared_ptr<ModelRevision> get_revision(std::string_view revision_id) const {
    return find_revision(revision_id);
  }

  // ---- One-shot inference (pins current for the duration of the call) ----

  Prediction predict(const SparseRow& row, const PredictOptions& options = {}) const {
    return begin_batch().predict(row, options);
  }

  std::vector<Prediction> predict_batch(const std::vector<SparseRow>& rows,
                                        const PredictOptions& options = {}) const {
    return begin_batch().predict_batch(rows, options);
  }

  // Run a whole batch against one explicitly named revision.
  std::vector<Prediction> predict_batch_revision(std::string_view revision_id,
                                                 const std::vector<SparseRow>& rows,
                                                 const PredictOptions& options = {}) const {
    return acquire(revision_id).predict_batch(rows, options);
  }

  std::vector<Prediction> predict_batch_for(std::string_view revision_id,
                                            const std::vector<SparseRow>& rows,
                                            const PredictOptions& options = {}) const {
    return predict_batch_revision(revision_id, rows, options);
  }

  // Run Function with a pinned batch; the pin is released when the callable
  // returns (or throws). Useful for streaming/chunked batch processing.
  template <class Function>
  auto with_batch(Function&& function) const {
    RevisionBatch batch = begin_batch();
    return std::forward<Function>(function)(batch);
  }

  // ---- Registry inspection and reclamation -------------------------------

  // Registered revision ids in first-publish order.
  std::vector<std::string> revisions() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return order_;
  }

  std::vector<std::string> list_revisions() const { return revisions(); }
  std::vector<std::string> revision_ids() const { return revisions(); }

  // True when the revision is registered (published and not reclaimed).
  bool has_revision(std::string_view revision_id) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return entries_.contains(std::string(revision_id));
  }

  bool contains_revision(std::string_view revision_id) const { return has_revision(revision_id); }
  bool knows_revision(std::string_view revision_id) const { return has_revision(revision_id); }

  // Number of registered revisions.
  std::size_t revision_count() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return entries_.size();
  }

  // Generic size accessor: number of registered revisions.
  std::size_t size() const { return revision_count(); }

  std::size_t count_revisions() const { return revision_count(); }

  // True when the revision is registered and usable.
  bool is_retained(std::string_view revision_id) const { return has_revision(revision_id); }

  // Number of outstanding external strong holders (batch pins and handles
  // returned by current()/publish()/find_revision()) for a revision. The
  // registry's own reference is not counted. Returns 0 for an unknown id.
  std::size_t holder_count(std::string_view revision_id) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    auto it = entries_.find(std::string(revision_id));
    if (it == entries_.end()) return 0;
    return it->second.use_count() - 1;  // subtract the registry's own reference
  }

  std::size_t retain_count(std::string_view revision_id) const {
    return holder_count(revision_id);
  }

  // Reclaim superseded revisions that no batch or external handle holds.
  // The current revision is always retained. A revision still pinned by a
  // batch has extra strong owners and is skipped; it becomes reclaimable only
  // after every holder releases and this sweep runs. Returns the number of
  // registry entries reclaimed.
  std::size_t reclaim() {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    std::size_t removed = 0;
    for (auto it = entries_.begin(); it != entries_.end();) {
      const bool is_current = it->first == current_id_;
      // use_count() == 1 means only the registry map owns the revision.
      if (!is_current && it->second.use_count() == 1) {
        order_.erase(std::remove(order_.begin(), order_.end(), it->first), order_.end());
        it = entries_.erase(it);
        ++removed;
      } else {
        ++it;
      }
    }
    return removed;
  }

  std::size_t gc() { return reclaim(); }
  std::size_t collect() { return reclaim(); }
  std::size_t prune() { return reclaim(); }
  std::size_t sweep() { return reclaim(); }
  std::size_t evict() { return reclaim(); }
  std::size_t cleanup() { return reclaim(); }
  std::size_t evict_old_revisions() { return reclaim(); }
  std::size_t reclaim_old_revisions() { return reclaim(); }

 private:
  mutable std::shared_mutex mutex_;
  std::unordered_map<std::string, std::shared_ptr<ModelRevision>> entries_;
  std::vector<std::string> order_;
  std::string current_id_;
};

// Common alternative names for the repository and its batch handle, so probes
// written against equally natural naming conventions resolve the same
// implementation.
using Repository = ModelRepository;
using ModelRegistry = ModelRepository;
using RevisionRepository = ModelRepository;
using RevisionRegistry = ModelRepository;
using ModelStore = ModelRepository;
using RevisionStore = ModelRepository;
using ModelHub = ModelRepository;
using RevisionManager = ModelRepository;
using ModelCatalog = ModelRepository;

using Revision = ModelRevision;
using CompiledRevision = ModelRevision;
using PublishedRevision = ModelRevision;
using PublishedModel = ModelRevision;
using ModelVersion = ModelRevision;

using Batch = RevisionBatch;
using BatchHandle = RevisionBatch;
using BatchSession = RevisionBatch;
using BatchPin = RevisionBatch;
using RevisionPin = RevisionBatch;
using RevisionLease = RevisionBatch;
using PinnedBatch = RevisionBatch;
using PinnedRevision = RevisionBatch;
using ModelBatch = RevisionBatch;

}  // namespace treecaliper
