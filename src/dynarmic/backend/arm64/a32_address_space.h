/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <optional>
#include <utility>

#include "dynarmic/backend/arm64/address_space.h"
#include "dynarmic/backend/block_range_information.h"
#include "dynarmic/interface/A32/a32.h"

namespace Dynarmic::Backend::Arm64 {

struct EmittedBlockInfo;

class A32AddressSpace final : public AddressSpace {
public:
    explicit A32AddressSpace(const A32::UserConfig& conf, const void* (*lookup)(void*) = nullptr, void* lookup_arg = nullptr, bool template_only = false);

    IR::Block GenerateIR(IR::LocationDescriptor) const override;
    IR::Block TranslateIR(IR::LocationDescriptor) const;
    A32::Jit::PortableIREmitOutcome Precompile(IR::Block& block);
    void SetPortableIRDemandProvider(A32::Jit::PortableIRDemandProvider provider, void* user_arg);
    void SetPortableIREmitCompletion(A32::Jit::PortableIREmitCompletion completion, void* user_arg);

    CodePtr GetOrEmit(IR::LocationDescriptor descriptor) override;
    CodePtr GetOrEmit(IR::LocationDescriptor descriptor, StackLayout& stack);

    tsl::robin_set<IR::LocationDescriptor> InvalidateCacheRanges(const boost::icl::interval_set<u32>& ranges);
    bool InvalidateEmptyCacheRange(u32 start_address, u32 last_address);
    void ClearCache() override;
    using AddressSpace::EnableSegmentedCache;
    struct RetiredCodeStats { std::size_t descriptors; std::size_t code_bytes; };
    RetiredCodeStats RecycleCodeSegment();
    void TouchBlock(IR::LocationDescriptor location, CodePtr entry) const;

    HaltReason RunCode(CodePtr entry, void* state, volatile u32* halt, bool step) const {
        return (step ? prelude_info.step_code : prelude_info.run_code)(entry, state, halt);
    }
    CodePtr ReturnFromRunCode() const { return static_cast<CodePtr>(prelude_info.return_from_run_code); }
    A32::NativeCodeSlab::BlockDescriptor EmitShared(IR::Block& block, const A32::UserConfig& source);
    A32::NativeCodeSlab::BlockDescriptor ImportTemplate(const A32::NativeCodeTemplate& native_template, const A32::UserConfig& source);
    std::shared_ptr<const A32::NativeCodeTemplate> BuildTemplate(IR::Block& block, const A32::UserConfig& source);
    bool IsBaseline(IR::LocationDescriptor location) const;
    size_t SpaceRemaining() { return GetRemainingSize(); }
    bool PublishBranchLinks(IR::LocationDescriptor descriptor) {
        return RelinkBranchesForDescriptor(descriptor);
    }
    void PublishLinks(IR::LocationDescriptor descriptor) {
        UnprotectCodeMemory();
        RelinkForDescriptor(descriptor);
        ProtectCodeMemory();
    }
    A32::NativeCodeSlab::CacheStats SharedCacheStats() const;
    A32::NativeCodeSlab::CodeRangeSnapshot GetCodeRanges(size_t maximum_ranges) const;

    void* FastDispatchTableStorage() const {
        return fast_dispatch_cache ? fast_dispatch_cache->Data() : nullptr;
    }

protected:
    friend class A32Core;

    void EmitPrelude();
    EmitConfig GetEmitConfig() override;
    void CodeTranslationCompleted(const IR::Block& block, u64 translation_nanoseconds) const noexcept override;
    void CaptureEmittedBlock(const IR::Block& block, EmittedBlockInfo& info) override;
    void RegisterNewBasicBlock(const IR::Block& block, const CachedBlockInfo& block_info) override;
    CodePtr PublishEntry(IR::LocationDescriptor, CodePtr) override;
    void FinishEntryPublication(IR::LocationDescriptor, CodePtr) override;

    const A32::UserConfig conf;
    BlockRangeInformation<u32> block_ranges;

private:
    struct Entry {
        CodePtr trampoline{};
        bool baseline{};
        CodePtr body{};
    };
    tsl::robin_map<IR::LocationDescriptor, Entry> entries;
    // Range invalidation retires blocks without reusing their native storage.
    // Segment retirement and full clears can reuse native addresses.
    u64 code_storage_generation{1};
    std::shared_ptr<const A32::NativeCodeTemplate> emitted_template;
    const A32::UserConfig* emission_source{};
    const void* (*shared_lookup)(void*){};
    void* shared_lookup_arg{};
    void CompletePortableEmit(A32::Jit::PortableIREmitOutcome outcome) const noexcept;
    A32::Jit::PortableIRDemandProvider portable_provider{};
    void* portable_provider_arg{};
    A32::Jit::PortableIREmitCompletion portable_completion{};
    void* portable_completion_arg{};
    // Set only after a provider block has been handed off. Ordinary
    // translation exceptions must retain their normal error semantics.
    mutable std::optional<std::pair<u64, u64>> portable_emit;
};

}  // namespace Dynarmic::Backend::Arm64
