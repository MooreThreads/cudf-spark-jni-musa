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

// Focused standalone smoke for map_utils_kernels.cuh.  It deliberately has
// no row-state or gather replacement: every GPU result comes from the same
// production kernels included by map_utils.cu.
#include "../src/map_utils_kernels.cuh"

#include <musa_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {

using spark_rapids_jni::map_detail::STATE_NULL;
using spark_rapids_jni::map_detail::STATE_NULL_KEY;
using spark_rapids_jni::map_detail::STATE_VALID;

void check_musa(musaError_t status, char const *operation) {
  if (status != musaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             musaGetErrorString(status));
  }
}

template <typename T> struct device_buffer {
  T *ptr{nullptr};
  std::size_t count{0};

  explicit device_buffer(std::size_t n) : count(n) {
    if (n != 0)
      check_musa(musaMalloc(reinterpret_cast<void **>(&ptr), n * sizeof(T)),
                 "musaMalloc");
  }
  device_buffer(device_buffer const &) = delete;
  device_buffer &operator=(device_buffer const &) = delete;
  ~device_buffer() {
    if (ptr != nullptr)
      (void)musaFree(ptr);
  }

  void copy_from(std::vector<T> const &values) {
    if (values.size() != count)
      throw std::runtime_error("device copy size mismatch");
    if (count != 0)
      check_musa(musaMemcpy(ptr, values.data(), count * sizeof(T),
                            musaMemcpyHostToDevice),
                 "musaMemcpy H2D");
  }
  std::vector<T> copy_to() const {
    std::vector<T> values(count);
    if (count != 0)
      check_musa(musaMemcpy(values.data(), ptr, count * sizeof(T),
                            musaMemcpyDeviceToHost),
                 "musaMemcpy D2H");
    return values;
  }
};

std::vector<std::uint32_t> make_mask(std::vector<bool> const &valid) {
  std::vector<std::uint32_t> mask((valid.size() + 31U) / 32U, 0U);
  for (std::size_t i = 0; i < valid.size(); ++i) {
    if (valid[i])
      mask[i / 32U] |= (1U << (i % 32U));
  }
  return mask;
}

struct map_case {
  std::string name;
  std::vector<cudf::size_type> offsets;
  std::vector<bool> list_valid;
  std::vector<bool> struct_valid;
  std::vector<bool> key_valid;
  bool throw_on_null_key;
};

struct oracle_result {
  std::vector<std::uint8_t> states;
  std::vector<cudf::size_type> sizes;
  std::vector<cudf::size_type> out_offsets;
};

// Independent host oracle: intentionally uses no device constants or helper
// and follows the documented null precedence directly.
oracle_result oracle(map_case const &c) {
  auto const rows = c.list_valid.size();
  oracle_result result{std::vector<std::uint8_t>(rows),
                       std::vector<cudf::size_type>(rows),
                       std::vector<cudf::size_type>(rows + 1, 0)};
  for (std::size_t i = 0; i < rows; ++i) {
    if (!c.list_valid[i]) {
      result.states[i] = STATE_NULL;
      continue;
    }
    auto const begin = c.offsets[i];
    auto const end = c.offsets[i + 1];
    bool struct_null = false;
    bool key_null = false;
    for (auto j = begin; j < end; ++j) {
      if (!c.struct_valid[static_cast<std::size_t>(j)]) {
        struct_null = true;
        break;
      }
      if (c.throw_on_null_key && !c.key_valid[static_cast<std::size_t>(j)])
        key_null = true;
    }
    auto const extent = end - begin;
    if (struct_null) {
      result.states[i] = STATE_NULL;
      result.sizes[i] = 0;
    } else if (key_null) {
      result.states[i] = STATE_NULL_KEY;
      result.sizes[i] = extent;
    } else {
      result.states[i] = STATE_VALID;
      result.sizes[i] = extent;
    }
  }
  for (std::size_t i = 0; i < rows; ++i)
    result.out_offsets[i + 1] = result.out_offsets[i] + result.sizes[i];
  return result;
}

std::vector<cudf::size_type>
independent_prefix(std::vector<cudf::size_type> const &sizes) {
  std::vector<cudf::size_type> offsets(sizes.size() + 1, 0);
  for (std::size_t i = 0; i < sizes.size(); ++i)
    offsets[i + 1] = offsets[i] + sizes[i];
  return offsets;
}

void run_case(map_case const &c) {
  auto const expected = oracle(c);
  if (independent_prefix(expected.sizes) != expected.out_offsets)
    throw std::runtime_error(c.name + ": oracle prefix mismatch");
  auto const rows = static_cast<cudf::size_type>(c.list_valid.size());
  auto const entries = c.offsets.empty() ? 0 : c.offsets.back();

  device_buffer<cudf::size_type> d_offsets(c.offsets.size());
  d_offsets.copy_from(c.offsets);
  auto const list_mask = make_mask(c.list_valid);
  auto const struct_mask = make_mask(c.struct_valid);
  auto const key_mask = make_mask(c.key_valid);
  device_buffer<std::uint32_t> d_list_mask(list_mask.size());
  device_buffer<std::uint32_t> d_struct_mask(struct_mask.size());
  device_buffer<std::uint32_t> d_key_mask(key_mask.size());
  if (!list_mask.empty())
    d_list_mask.copy_from(list_mask);
  if (!struct_mask.empty())
    d_struct_mask.copy_from(struct_mask);
  if (!key_mask.empty())
    d_key_mask.copy_from(key_mask);

  // Two guard elements make writes outside the row-state/size outputs visible.
  std::vector<std::uint8_t> state_storage(static_cast<std::size_t>(rows) + 2,
                                          0xA5);
  std::vector<cudf::size_type> size_storage(static_cast<std::size_t>(rows) + 2,
                                            -1234567);
  device_buffer<std::uint8_t> d_state(state_storage.size());
  device_buffer<cudf::size_type> d_size(size_storage.size());
  d_state.copy_from(state_storage);
  d_size.copy_from(size_storage);

  if (rows != 0) {
    constexpr int block_size = 256;
    auto const grid_size = (rows + block_size - 1) / block_size;
    spark_rapids_jni::map_detail::
        compute_row_state_kernel<<<grid_size, block_size>>>(
            list_mask.empty() ? nullptr : d_list_mask.ptr, d_offsets.ptr,
            struct_mask.empty() ? nullptr : d_struct_mask.ptr,
            key_mask.empty() ? nullptr : d_key_mask.ptr, c.throw_on_null_key,
            rows, d_state.ptr + 1, d_size.ptr + 1);
    check_musa(musaGetLastError(), "compute_row_state launch");
    check_musa(musaDeviceSynchronize(), "compute_row_state sync");
  }

  auto const states = [&] {
    auto values = d_state.copy_to();
    return std::vector<std::uint8_t>(values.begin() + 1, values.end() - 1);
  }();
  auto const sizes = [&] {
    auto values = d_size.copy_to();
    return std::vector<cudf::size_type>(values.begin() + 1, values.end() - 1);
  }();
  if (states != expected.states || sizes != expected.sizes) {
    throw std::runtime_error(c.name + ": row-state/size mismatch");
  }
  auto const state_guards = d_state.copy_to();
  auto const size_guards = d_size.copy_to();
  if (state_guards.front() != 0xA5 || state_guards.back() != 0xA5 ||
      size_guards.front() != -1234567 || size_guards.back() != -1234567) {
    throw std::runtime_error(c.name + ": row-state/size sentinel clobbered");
  }

  // Prefix offsets are host-oracle data here; production computes the same
  // offsets with thrust before launching this shared phase-2 kernel.
  auto const total = static_cast<std::size_t>(expected.out_offsets.back());
  std::vector<cudf::size_type> gather_storage(total + 2, -7777777);
  std::vector<cudf::size_type> offsets_storage(expected.out_offsets.size() + 2,
                                               -3333333);
  std::copy(expected.out_offsets.begin(), expected.out_offsets.end(),
            offsets_storage.begin() + 1);
  device_buffer<cudf::size_type> d_out_offsets(offsets_storage.size());
  d_out_offsets.copy_from(offsets_storage);
  device_buffer<cudf::size_type> d_gather(gather_storage.size());
  d_gather.copy_from(gather_storage);
  if (rows != 0) {
    constexpr int block_size = 256;
    auto const grid_size = (rows + block_size - 1) / block_size;
    spark_rapids_jni::map_detail::
        build_gather_map_kernel<<<grid_size, block_size>>>(
            d_state.ptr + 1, d_offsets.ptr, d_out_offsets.ptr + 1, rows,
            d_gather.ptr + 1);
    check_musa(musaGetLastError(), "build_gather_map launch");
    check_musa(musaDeviceSynchronize(), "build_gather_map sync");
  }
  auto const offsets_roundtrip = d_out_offsets.copy_to();
  if (offsets_roundtrip.front() != -3333333 ||
      offsets_roundtrip.back() != -3333333 ||
      !std::equal(expected.out_offsets.begin(), expected.out_offsets.end(),
                  offsets_roundtrip.begin() + 1))
    throw std::runtime_error(c.name + ": output-offset or sentinel mismatch");
  auto const gathered = d_gather.copy_to();
  if (gathered.front() != -7777777 || gathered.back() != -7777777)
    throw std::runtime_error(c.name + ": gather sentinel clobbered");
  for (std::size_t i = 0; i < c.list_valid.size(); ++i) {
    if (expected.states[i] != STATE_VALID)
      continue;
    auto const src = c.offsets[i];
    auto const dst = expected.out_offsets[i];
    for (cudf::size_type k = 0; k < expected.sizes[i]; ++k) {
      if (gathered[static_cast<std::size_t>(dst + k + 1)] != src + k)
        throw std::runtime_error(c.name + ": gather index mismatch");
    }
  }
  std::cout << "PASS " << c.name << " rows=" << rows << " entries=" << entries
            << " total=" << total << '\n';
}

map_case make_large_case() {
  constexpr std::size_t rows = 513;
  map_case c{"more-than-256-rows",
             std::vector<cudf::size_type>(rows + 1),
             std::vector<bool>(rows, true),
             {},
             {},
             true};
  c.offsets[0] = 0;
  for (std::size_t i = 0; i < rows; ++i)
    c.offsets[i + 1] = c.offsets[i] + static_cast<int>(i % 5);
  auto const entries = static_cast<std::size_t>(c.offsets.back());
  c.struct_valid.assign(entries, true);
  c.key_valid.assign(entries, true);
  // Exercise both precedence and the second grid while retaining a valid
  // expected result for the non-throwing rows.
  c.list_valid[300] = false;
  if (c.offsets[401] != c.offsets[402])
    c.struct_valid[c.offsets[401]] = false;
  return c;
}

void run_gather_holes_case() {
  constexpr cudf::size_type rows = 3;
  std::vector<std::uint8_t> states{STATE_VALID, STATE_NULL, STATE_VALID};
  std::vector<cudf::size_type> in_offsets{0, 2, 4, 5};
  // Slot 2 is a deliberate hole owned by the invalid middle row.
  std::vector<cudf::size_type> out_offsets{0, 2, 3, 4};
  std::vector<cudf::size_type> storage(6, -9090909);
  device_buffer<std::uint8_t> d_states(states.size());
  device_buffer<cudf::size_type> d_in(in_offsets.size());
  device_buffer<cudf::size_type> d_out(out_offsets.size());
  device_buffer<cudf::size_type> d_gather(storage.size());
  d_states.copy_from(states);
  d_in.copy_from(in_offsets);
  d_out.copy_from(out_offsets);
  d_gather.copy_from(storage);
  spark_rapids_jni::map_detail::build_gather_map_kernel<<<1, 32>>>(
      d_states.ptr, d_in.ptr, d_out.ptr, rows, d_gather.ptr + 1);
  check_musa(musaGetLastError(), "gather holes launch");
  check_musa(musaDeviceSynchronize(), "gather holes sync");
  auto const got = d_gather.copy_to();
  if (got[0] != -9090909 || got[1] != 0 || got[2] != 1 || got[3] != -9090909 ||
      got[4] != 4 || got[5] != -9090909)
    throw std::runtime_error("gather-holes: hole or sentinel mismatch");
  std::cout << "PASS gather-holes rows=3 hole_slots=1\n";
}

} // namespace

int main() {
  try {
    char const *visible = std::getenv("MTHREADS_VISIBLE_DEVICES");
    if (visible == nullptr || *visible == '\0')
      throw std::runtime_error("MTHREADS_VISIBLE_DEVICES is required");
    // The scheduler owns the visibility mapping.  Consume exactly the single
    // inherited value without rewriting the scheduler mapping here.
    if (std::string{visible}.find(',') != std::string::npos)
      throw std::runtime_error(
          "exactly one inherited MTHREADS_VISIBLE_DEVICES mapping is required");

    int device_count = 0;
    check_musa(musaGetDeviceCount(&device_count), "musaGetDeviceCount");
    if (device_count != 1)
      throw std::runtime_error("expected one scheduler-visible MUSA device");
    check_musa(musaSetDevice(0), "musaSetDevice logical 0");
    int device = 0;
    check_musa(musaGetDevice(&device), "musaGetDevice");
    if (device != 0)
      throw std::runtime_error("scheduler-visible logical device is not 0");
    musaDeviceProp props{};
    check_musa(musaGetDeviceProperties(&props, device),
               "musaGetDeviceProperties");
    std::cout << "MUSA device logical=" << device << " count=" << device_count
              << " name=" << props.name << " visible=" << visible << "\n";
    std::cout << "MUSA inherited mapping consumed unchanged; selected logical=0\n";
    // Every case below allocates device buffers, copies inputs to the device,
    // launches the shared production kernels, synchronizes, and copies results
    // back.  A host oracle is used only for independent expected values.
    std::cout << "MUSA execution path=musaMalloc,musaMemcpy,kernel,musaDeviceSynchronize\n";

    // Empty/zero-row handling is a host-side production fast path: no launch
    // with a zero grid and no device dereference is permitted.
    run_case(map_case{"zero-rows", {0}, {}, {}, {}, true});
    run_case(map_case{"variable-empty-rows",
                      {0, 0, 3, 3, 7},
                      {true, true, true, true},
                      {true, true, true, true, true, true, true},
                      {true, true, true, true, true, true, true},
                      true});
    run_case(map_case{"null-outer-struct-key-throw-on",
                      {0, 2, 4, 6, 6},
                      {false, true, true, true},
                      {true, true, true, false, true, true},
                      {true, true, true, true, false, true},
                      true});
    run_case(map_case{"null-outer-struct-key-throw-off",
                      {0, 2, 4, 6, 6},
                      {false, true, true, true},
                      {true, true, true, false, true, true},
                      {true, true, true, true, false, true},
                      false});
    run_case(make_large_case());
    run_gather_holes_case();
    std::cout << "SUMMARY cases=6 mismatches=0\n";
    return 0;
  } catch (std::exception const &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
  }
}
