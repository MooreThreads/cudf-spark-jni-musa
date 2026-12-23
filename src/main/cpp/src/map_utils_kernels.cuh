/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <cstdint>

// The production CUDA/libcudf build gets the canonical cudf aliases and bit
// helpers.  The small standalone MUSA harness intentionally supplies only
// these same ABI-compatible aliases so it can compile without a libcudf SDK.
#if defined(__MUSA__) && defined(SPARK_RAPIDS_JNI_MUSA_STANDALONE)
#include <musa_runtime.h>
namespace cudf {
using bitmask_type = std::uint32_t;
using size_type = std::int32_t;

__device__ inline bool bit_is_set(bitmask_type const *mask, size_type index) {
  auto const word = static_cast<std::uint32_t>(index) / 32U;
  auto const bit = static_cast<std::uint32_t>(index) % 32U;
  return ((mask[word] >> bit) & 1U) != 0U;
}
} // namespace cudf
#else
#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>
#endif

namespace spark_rapids_jni {
namespace map_detail {

// Ordering is part of the production map_from_entries contract.  Max detects
// a null key that must throw; Min is the all-rows-valid fast-path signal.
constexpr std::uint8_t STATE_NULL = 0; // outer-null or null struct entry
constexpr std::uint8_t STATE_VALID =
    1; // valid row (or null-key throw disabled)
constexpr std::uint8_t STATE_NULL_KEY =
    2; // valid row with null key + throw policy

// Phase 1: one thread per row.  No atomics, shared memory, or barriers.
__global__ void compute_row_state_kernel(
    cudf::bitmask_type const *list_null_mask, cudf::size_type const *offsets,
    cudf::bitmask_type const *struct_null_mask,
    cudf::bitmask_type const *key_null_mask, bool throw_on_null_key,
    cudf::size_type num_rows, std::uint8_t *row_state_out,
    cudf::size_type *row_size_out) {
  auto const tid =
      static_cast<cudf::size_type>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= num_rows)
    return;

  bool const outer_valid =
      (list_null_mask == nullptr) || cudf::bit_is_set(list_null_mask, tid);
  if (!outer_valid) {
    row_state_out[tid] = STATE_NULL;
    row_size_out[tid] = 0;
    return;
  }

  auto const start = offsets[tid];
  auto const end = offsets[tid + 1];
  bool any_null_struct = false;
  bool any_null_key_in_valid = false;

  for (auto j = start; j < end; ++j) {
    bool const struct_valid =
        (struct_null_mask == nullptr) || cudf::bit_is_set(struct_null_mask, j);
    if (!struct_valid) {
      any_null_struct = true;
      break;
    }
    if (throw_on_null_key) {
      bool const key_valid =
          (key_null_mask == nullptr) || cudf::bit_is_set(key_null_mask, j);
      if (!key_valid)
        any_null_key_in_valid = true;
    }
  }

  auto const row_extent = end - start;
  if (any_null_struct) {
    row_state_out[tid] = STATE_NULL;
    row_size_out[tid] = 0;
  } else if (any_null_key_in_valid) {
    row_state_out[tid] = STATE_NULL_KEY;
    row_size_out[tid] = row_extent;
  } else {
    row_state_out[tid] = STATE_VALID;
    row_size_out[tid] = row_extent;
  }
}

// Phase 2: one thread per row writes its own contiguous segment of source
// indices.  Non-valid rows intentionally leave holes untouched.
__global__ void build_gather_map_kernel(std::uint8_t const *row_state,
                                        cudf::size_type const *in_offsets,
                                        cudf::size_type const *out_offsets,
                                        cudf::size_type num_rows,
                                        cudf::size_type *gather_map_out) {
  auto const tid =
      static_cast<cudf::size_type>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= num_rows || row_state[tid] != STATE_VALID)
    return;

  auto const src_start = in_offsets[tid];
  auto const dst_start = out_offsets[tid];
  auto const n = in_offsets[tid + 1] - src_start;
  for (cudf::size_type k = 0; k < n; ++k) {
    gather_map_out[dst_start + k] = src_start + k;
  }
}

} // namespace map_detail
} // namespace spark_rapids_jni
