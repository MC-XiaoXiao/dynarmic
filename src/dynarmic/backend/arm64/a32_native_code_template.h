/* This file is part of the dynarmic project. SPDX-License-Identifier: 0BSD */
#pragma once

#include <algorithm>
#include <cstring>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <tuple>
#include <vector>

#include "dynarmic/backend/arm64/a32_native_code_persistence.h"
#include "dynarmic/backend/arm64/emit_arm64.h"
#include "dynarmic/frontend/A32/a32_location_descriptor.h"
#include "dynarmic/interface/A32/config.h"
#include "dynarmic/interface/A32/native_code_template.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/opcodes.h"

namespace Dynarmic::Backend::Arm64 {

inline auto NativeTemplateConfiguration(const A32::UserConfig& conf) {
    const auto* read_table = conf.read_page_table ? conf.read_page_table : conf.page_table;
    const auto* read_link = conf.read_page_table_link ? conf.read_page_table_link :
        (conf.read_page_table == nullptr ? conf.page_table_link : nullptr);
    return std::tuple{conf.arch_version, conf.optimizations, conf.unsafe_optimizations,
        conf.define_unpredictable_behaviour, conf.hook_hint_instructions, conf.tiered_compilation,
        conf.hook_isb, conf.check_halt_on_memory_access, conf.enable_cycle_counting,
        conf.always_little_endian, conf.wall_clock_cntpct, bool(conf.page_table),
        bool(conf.read_page_table),
        bool(conf.page_table_link), bool(read_link),
        conf.page_table_links_are_bound,
        read_table == conf.page_table && read_link == conf.page_table_link,
        conf.absolute_offset_page_table, conf.page_table_pointer_mask_bits,
        conf.detect_misaligned_access_via_page_table,
        conf.only_detect_misalignment_via_page_table_on_page_boundary,
        bool(conf.global_monitor)};
}

inline bool NativeTemplateRuntimeIsLinked(const A32::UserConfig& conf) {
    return conf.native_code_slab && conf.callbacks_link && conf.lookup_link &&
        conf.runtime_config_link && conf.fast_dispatch_table_link &&
        !conf.fastmem_pointer && !conf.very_verbose_debugging_output &&
        (!conf.page_table || conf.page_table_link) &&
        (!conf.read_page_table || conf.read_page_table_link) &&
        (!conf.global_monitor || (conf.exclusive_monitor_lock_link &&
            conf.exclusive_monitor_addresses_link && conf.exclusive_monitor_values_link));
}

// Immutable typed views into one allocation. Both element types have natural
// alignment 4, so placing words after relocations needs no padding.
class A32NativeTemplatePayload {
public:
    explicit A32NativeTemplatePayload(const EmittedBlockInfo& emitted)
        : code_bytes{emitted.size}, relocation_count{emitted.relocations.size()},
          storage{AllocationBytes() ? new std::byte[AllocationBytes()] : nullptr} {
        static_assert(alignof(Relocation) == alignof(u32));
        static_assert(sizeof(Relocation) % alignof(u32) == 0);
        static_assert(std::is_trivially_copyable_v<Relocation> &&
                      std::is_trivially_destructible_v<Relocation>);
        if (relocation_count)
            std::uninitialized_copy_n(emitted.relocations.data(), relocation_count,
                                      reinterpret_cast<Relocation*>(storage.get()));
        if (code_bytes)
            std::memcpy(storage.get() + RelocationBytes(), emitted.entry_point, code_bytes);
    }
    // The codec is little endian and validates the resulting immutable views.
    // Decode directly into their final allocation, without a relocation vector.
    A32NativeTemplatePayload(std::span<const u8> code, std::span<const u8> relocations)
        : code_bytes{code.size()}, relocation_count{relocations.size() / sizeof(Relocation)},
          storage{AllocationBytes() ? new std::byte[AllocationBytes()] : nullptr} {
        static_assert(sizeof(Relocation) == 12 && sizeof(LinkTarget) == 4);
        static_assert(offsetof(Relocation, target) == 4 && offsetof(Relocation, block_offset) == 8);
        ASSERT(relocations.size() == RelocationBytes() && code.size() % sizeof(u32) == 0);
        if (!relocations.empty())
            std::memcpy(storage.get(), relocations.data(), relocations.size());
        if (!code.empty())
            std::memcpy(storage.get() + RelocationBytes(), code.data(), code.size());
    }
    A32NativeTemplatePayload(A32NativeTemplatePayload&&) noexcept = default;
    size_t CodeSize() const noexcept { return code_bytes; }
    size_t AllocationBytes() const noexcept { return RelocationBytes() + code_bytes; }
    std::span<const Relocation> Relocations() const noexcept {
        return relocation_count ? std::span<const Relocation>{
            reinterpret_cast<const Relocation*>(storage.get()), relocation_count} : std::span<const Relocation>{};
    }
    std::span<const u32> Words() const noexcept {
        return code_bytes ? std::span<const u32>{
            reinterpret_cast<const u32*>(storage.get() + RelocationBytes()), code_bytes / sizeof(u32)} : std::span<const u32>{};
    }
private:
    size_t RelocationBytes() const noexcept { return relocation_count * sizeof(Relocation); }
    size_t code_bytes;
    size_t relocation_count;
    std::unique_ptr<std::byte[]> storage;
};

class A32NativeCodeTemplate final : public A32::NativeCodeTemplate {
public:
    A32NativeCodeTemplate(const A32::UserConfig& conf, const IR::Block& block,
                         EmittedBlockInfo& emitted, bool persistent_safe = false)
        : configuration{NativeTemplateConfiguration(conf)}, baseline{conf.fast_compilation}, location{block.Location()},
          end_location{block.EndLocation()}, hot_size{emitted.hot_size},
          payload{emitted}, block_relocations{ShareRelocations(emitted)}, persistent_safe{persistent_safe} {
        // Own only immutable import inputs, never a producer mapping pointer,
        // fastmem patches, placement offsets or empty relocation-map objects.
    }

    A32NativeCodeTemplate(decltype(NativeTemplateConfiguration(std::declval<A32::UserConfig>())) configuration,
                         bool baseline, IR::LocationDescriptor location, IR::LocationDescriptor end_location,
                         u32 hot_size, A32NativeTemplatePayload payload,
                         std::shared_ptr<const EmittedBlockInfo::BlockRelocationMap> block_relocations)
        : configuration{std::move(configuration)}, baseline{baseline}, location{location},
          end_location{end_location}, hot_size{hot_size}, payload{std::move(payload)},
          block_relocations{std::move(block_relocations)}, persistent_safe{true} {}

    bool IsBaseline() const noexcept override { return baseline; }
    u64 LocationDescriptor() const noexcept override { return location.Value(); }
    size_t CodeSize() const noexcept override { return payload.CodeSize(); }
    size_t MemoryFootprint() const noexcept override {
        size_t bytes = sizeof(*this) + payload.AllocationBytes();
        // Preserve the existing accounting: charge retained shared metadata to
        // every template that references it; an absent map costs nothing.
        if (block_relocations) {
            bytes += sizeof(EmittedBlockInfo::BlockRelocationMap) +
                RelocationMapBytes(*block_relocations);
            for (const auto& [target, links] : *block_relocations) {
                if (links.capacity() > links.internal_capacity())
                    bytes += links.capacity() * sizeof(BlockRelocation);
            }
        }
        return bytes;
    }
    bool Compatible(const A32::UserConfig& conf) const {
        return NativeTemplateRuntimeIsLinked(conf) &&
            configuration == NativeTemplateConfiguration(conf);
    }
    static bool Eligible(const A32::UserConfig& conf, const IR::Block& block,
                         const EmittedBlockInfo& emitted, bool* persistent_safe = nullptr) {
        if (A32::LocationDescriptor{block.EndLocation()}.PC() <= A32::LocationDescriptor{block.Location()}.PC())
            return false;
        if (!conf.enable_native_code_templates || !NativeTemplateRuntimeIsLinked(conf) ||
            !emitted.fastmem_patch_info.empty() || emitted.size == 0 || emitted.size % sizeof(u32))
            return false;
        // Coprocessors and host-call IR can embed caller-specific function or
        // data pointers outside the existing relocation stream.
        bool safe = true;
        const auto capabilities = PersistentA32HostCapabilities();
        for (const auto& inst : block) {
            if (inst.IsCoprocessorInstruction() || inst.GetOpcode() == IR::Opcode::CallHostFunction)
                return false;
            safe &= PersistentA32Opcode(inst.GetOpcode(), capabilities);
        }
        if (persistent_safe)
            *persistent_safe = safe;
        return true;
    }

private:
    static std::shared_ptr<const EmittedBlockInfo::BlockRelocationMap>
    ShareRelocations(EmittedBlockInfo& emitted) {
        // Emission is complete. Share the immutable offsets with the producer,
        // templates and imports; each cache still patches its own native code.
        if (!emitted.block_relocations.empty())
            emitted.shared_block_relocations = std::make_shared<const EmittedBlockInfo::BlockRelocationMap>(std::move(emitted.block_relocations));
        return emitted.shared_block_relocations;
    }

    template<class Map>
    static size_t RelocationMapBytes(const Map& map) noexcept {
        if constexpr (requires { map.capacity(); })
            return map.capacity() * sizeof(typename Map::value_type);
        else
            return map.bucket_count() * (sizeof(typename Map::value_type) + 2 * sizeof(size_t));
    }

public:
    const decltype(NativeTemplateConfiguration(std::declval<A32::UserConfig>())) configuration;
    const bool baseline;
    const IR::LocationDescriptor location;
    const IR::LocationDescriptor end_location;
    const u32 hot_size;
    const A32NativeTemplatePayload payload;
    const std::shared_ptr<const EmittedBlockInfo::BlockRelocationMap> block_relocations;
    const bool persistent_safe;
};

}  // namespace Dynarmic::Backend::Arm64
