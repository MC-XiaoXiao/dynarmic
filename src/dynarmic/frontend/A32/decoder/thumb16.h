/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <algorithm>
#include <array>
#include <functional>
#include <optional>
#include <vector>

#include <mcl/stdint.hpp>

#include "dynarmic/frontend/decoder/decoder_detail.h"
#include "dynarmic/frontend/decoder/matcher.h"

namespace Dynarmic::A32 {

template<typename Visitor>
using Thumb16Matcher = Decoder::Matcher<Visitor, u16>;

template<typename V>
std::optional<std::reference_wrapper<const Thumb16Matcher<V>>> DecodeThumb16(u16 instruction) {
    static const std::vector<Thumb16Matcher<V>> table = {

#define INST(fn, name, bitstring) DYNARMIC_DECODER_GET_MATCHER(Thumb16Matcher, fn, name, Decoder::detail::StringToArray<16>(bitstring)),
#include "./thumb16.inc"
#undef INST

    };

    // Prefix ranges preserve source order and full-mask checks, including
    // overlapping hint/IT patterns. Generate only two bounds per prefix at
    // compile time; no extra handlers or first-decode allocations are needed.
    static constexpr auto index = [] {
        struct Range { u16 first{}; u16 last{}; };
        std::array<Range, 256> result{};
        u16 matcher_index = 0;
        const auto add = [&](u16 mask, u16 expected) {
            for (size_t prefix = 0; prefix < result.size(); ++prefix) {
                if ((prefix & (mask >> 8)) != (expected >> 8))
                    continue;
                auto& range = result[prefix];
                if (range.first == range.last)
                    range.first = matcher_index;
                range.last = matcher_index + 1;
            }
            ++matcher_index;
        };
#define INST(fn, name, bitstring) std::apply(add, Decoder::detail::detail<Thumb16Matcher<V>>::GetMaskAndExpect(Decoder::detail::StringToArray<16>(bitstring)));
#include "./thumb16.inc"
#undef INST
        return result;
    }();
    const auto [first, last] = index[instruction >> 8];
    const auto matches_instruction = [instruction](const auto& matcher) { return matcher.Matches(instruction); };
    const auto end = table.begin() + last;
    const auto iter = std::find_if(table.begin() + first, end, matches_instruction);
    return iter != end ? std::optional<std::reference_wrapper<const Thumb16Matcher<V>>>(*iter) : std::nullopt;
}

}  // namespace Dynarmic::A32
