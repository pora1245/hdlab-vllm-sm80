// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace pcie {
constexpr int ranks = 4;
constexpr int hidden = 5120;
constexpr int max_rows = 256;
constexpr int max_elements = max_rows * hidden;
constexpr int shard = 32768;  // 64 KiB of BF16
constexpr int wave_limit = (max_elements + ranks * shard - 1) / (ranks * shard);
constexpr int flag_rows = 2 + 2 * wave_limit;

constexpr int piece_elements(int count, bool ce) {
    return ce ? ((count + 31) / 32) * 8 : shard;
}
constexpr int wave_count(int count, int piece) {
    return (count + ranks * piece - 1) / (ranks * piece);
}
constexpr int shard_start(int wave, int owner, int piece) {
    return (wave * ranks + owner) * piece;
}
constexpr int rs_slot(int wave) { return 2 + 2 * wave; }
constexpr int ag_slot(int wave) { return rs_slot(wave) + 1; }
}  // namespace pcie
