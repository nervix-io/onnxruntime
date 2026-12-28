// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <atomic>
#include <charconv>
#include <cstddef>
#include <limits>
#include <memory>
#include <string_view>
#include <utility>

#include "core/common/common.h"
#include "core/common/status.h"

namespace onnxruntime {

// A synchronous session open can keep several mappings alive at once. Each mapping keeps its
// reservation until unmapping, including when the resulting session outlives this scope.
class ModelMappingBudget {
  struct Limit {
    explicit Limit(size_t limit) : capacity{limit} {}

    const size_t capacity;
    std::atomic<size_t> used{0};
  };

 public:
  class Charge {
   public:
    explicit Charge(std::shared_ptr<Limit> limit) : limit_{std::move(limit)} {}
    Charge(const Charge&) = delete;
    Charge& operator=(const Charge&) = delete;

    ~Charge() { limit_->used.fetch_sub(bytes_, std::memory_order_relaxed); }

    bool TryReserve(size_t bytes) {
      size_t used = limit_->used.load(std::memory_order_relaxed);
      while (bytes <= limit_->capacity - used) {
        if (limit_->used.compare_exchange_weak(used, used + bytes, std::memory_order_relaxed)) {
          bytes_ = bytes;
          return true;
        }
      }
      return false;
    }

   private:
    std::shared_ptr<Limit> limit_;
    size_t bytes_{0};
  };

  ModelMappingBudget() = default;
  ModelMappingBudget(const ModelMappingBudget&) = delete;
  ModelMappingBudget& operator=(const ModelMappingBudget&) = delete;

  ~ModelMappingBudget() {
    if (enabled_) {
      current_ = std::move(previous_);
    }
  }

  Status Set(std::string_view bytes) {
    size_t capacity = 0;
    const auto parsed = std::from_chars(bytes.data(), bytes.data() + bytes.size(), capacity);
    if (parsed.ec != std::errc{} || parsed.ptr != bytes.data() + bytes.size()) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "session.model_load_mapped_bytes_limit must be an unsigned byte count");
    }
    auto limit = std::make_shared<Limit>(capacity);
    previous_ = std::exchange(current_, std::move(limit));
    enabled_ = true;
    return Status::OK();
  }

  // Call before the OS maps a file. The supplied length includes any leading bytes needed to
  // align the offset. The OS may round the end up to a page boundary as well.
  static Status Reserve(size_t length, size_t page_size, std::shared_ptr<Charge>& charge) {
    if (!current_) {
      return Status::OK();
    }
    const size_t pages = length / page_size + (length % page_size != 0 ? 1 : 0);
    if (pages <= std::numeric_limits<size_t>::max() / page_size) {
      auto next = std::make_shared<Charge>(current_);
      if (next->TryReserve(pages * page_size)) {
        charge = std::move(next);
        return Status::OK();
      }
    }
    return ORT_MAKE_STATUS(ONNXRUNTIME, MODEL_LOAD_CANCELED,
                           "The model load exceeded its file mapping limit of ", current_->capacity, " bytes");
  }

 private:
  inline static thread_local std::shared_ptr<Limit> current_;
  std::shared_ptr<Limit> previous_;
  bool enabled_{false};
};

}  // namespace onnxruntime
