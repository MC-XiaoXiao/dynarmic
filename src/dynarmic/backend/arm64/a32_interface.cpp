/* This file is part of the dynarmic project.
 * Copyright (c) 2021 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <chrono>
#include <memory>
#include <mutex>

#include <boost/icl/interval_set.hpp>
#include <mcl/assert.hpp>
#include <mcl/scope_exit.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/backend/arm64/a32_address_space.h"
#include "dynarmic/backend/arm64/a32_core.h"
#include "dynarmic/backend/arm64/a32_jitstate.h"
#include "dynarmic/backend/arm64/a32_ir_translator.h"
#include "dynarmic/backend/arm64/a32_memory_execution_scope.h"
#include "dynarmic/backend/native_code_slab_lifetime.h"
#include "dynarmic/common/atomic.h"
#include "dynarmic/interface/A32/a32.h"
#include "dynarmic/interface/A32/native_code_template.h"

namespace Dynarmic::A32 {

using namespace Backend::Arm64;

struct Jit::Impl final {
    Impl(Jit* jit_interface, A32::UserConfig conf)
            : jit_interface(jit_interface), conf(std::move(conf)), core(this->conf) {
        if (this->conf.native_code_slab) {
            shared_slab = this->conf.native_code_slab;
            if (this->conf.HasOptimization(OptimizationFlag::FastDispatch))
                shared_fast_dispatch = std::make_unique<FastDispatchCache>();
            shared_slab->initialize(this->conf, jit_interface, &current_state, &LookupSharedThunk, this, true);
        } else {
            current_address_space = std::make_unique<A32AddressSpace>(this->conf);
        }
        BindExecutionContext();
        if (shared_slab)
            shared_slab->register_executor(FastDispatchStorage(), &current_state);
    }

    ~Impl() {
        if (shared_slab)
            shared_slab->unregister_executor(FastDispatchStorage(), &current_state);
    }

    HaltReason Run() {
        ASSERT(!jit_interface->is_executing);
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&halt_reason)));

        jit_interface->is_executing = true;
        SCOPE_EXIT {
            jit_interface->is_executing = false;
        };

        HaltReason hr = shared_slab ? ExecuteShared(false) : core.Run(*current_address_space, current_state, &halt_reason);

        PerformRequestedCacheInvalidation(hr);

        return hr;
    }

    HaltReason Step() {
        ASSERT(!jit_interface->is_executing);
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&halt_reason)));

        jit_interface->is_executing = true;
        SCOPE_EXIT {
            jit_interface->is_executing = false;
        };

        HaltReason hr = shared_slab ? ExecuteShared(true) : core.Step(*current_address_space, current_state, &halt_reason);

        PerformRequestedCacheInvalidation(hr);

        return hr;
    }

    bool Precompile(u64 descriptor) {
        ASSERT(!jit_interface->is_executing);
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&halt_reason)));
        const IR::LocationDescriptor location{descriptor};
        if (shared_slab)
            return GetSharedBlock(location, shared_slab->generation()).newly_emitted;
        if (current_address_space->Get(location)) {
            return false;
        }
        current_address_space->GetOrEmit(location);
        return current_address_space->Get(location) != nullptr;
    }

    bool OptimizeBlock(u64 descriptor) {
        ASSERT(!jit_interface->is_executing);
        if (!shared_slab || !conf.tiered_compilation || conf.fast_compilation)
            return false;
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&halt_reason)));
        const auto revision = shared_slab->compilation_revision();
        const auto generation = shared_slab->generation_snapshot();
        NativeCodeSlab::BlockDescriptor previous;
        if (!shared_slab->find_block(descriptor, generation, previous) || !previous.baseline ||
            shared_slab->space_remaining() < 1024U * 1024U)
            return false;
        const auto started = std::chrono::steady_clock::now();
        auto block = TranslateA32IR(conf, IR::LocationDescriptor{descriptor});
        auto native_template = BuildTemplate(block);
        if (!native_template)
            return false;
        const auto emitted = shared_slab->import_template(*native_template, generation, conf, revision);
        if (emitted.newly_emitted) {
            GetA32RuntimeCallbacks(conf)->NativeCodeTemplateProduced(std::move(native_template));
            GetA32RuntimeCallbacks(conf)->CodeTranslationCompleted(descriptor,
                static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - started).count()), block);
        }
        return emitted.newly_emitted;
    }

    PortableIREmitOutcome EmitPreparedBlock(IR::Block block, u64 generation, u64 revision, bool baseline) {
        ASSERT(!jit_interface->is_executing);
        auto source = conf;
        source.fast_compilation = baseline;
        auto native_template = BuildTemplate(block, &source);
        const auto result = native_template
            ? shared_slab->import_template(*native_template, generation, source, revision)
            : shared_slab->emit(block, generation, source, revision);
        if (!result.entrypoint)
            return PortableIREmitOutcome::EmitFailed;
        return result.newly_emitted ? PortableIREmitOutcome::NativeEmitted : PortableIREmitOutcome::AlreadyPresent;
    }

    void GeneratePortableIR(u64 descriptor) {
        ASSERT(!jit_interface->is_executing);
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&halt_reason)));
        const auto started = std::chrono::steady_clock::now();
        auto block = TranslateA32IR(conf, IR::LocationDescriptor{descriptor});
        const auto elapsed = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count());
        conf.callbacks->PortableIRGenerated(descriptor, elapsed, block);
    }

    PortableIREmitOutcome PrecompileWithResult(IR::Block block) {
        ASSERT(!jit_interface->is_executing);
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&halt_reason)));
        if (shared_slab) {
            if (!block.HasTerminal()) return PortableIREmitOutcome::EmitFailed;
            try {
                const auto revision = shared_slab->compilation_revision();
                const auto generation = shared_slab->generation();
                const auto native_template = BuildTemplate(block);
                const auto emitted = native_template
                    ? shared_slab->import_template(*native_template, generation, conf, revision)
                    : shared_slab->emit(block, generation, conf, revision);
                if (!emitted.entrypoint) return PortableIREmitOutcome::EmitFailed;
                return emitted.newly_emitted ? PortableIREmitOutcome::NativeEmitted : PortableIREmitOutcome::AlreadyPresent;
            } catch (...) {
                shared_slab->request_cache_clear();
                shared_slab->service_pending_invalidation();
                return PortableIREmitOutcome::EmitFailed;
            }
        }
        return current_address_space->Precompile(block);
    }

    NativeCodeImportOutcome PrecompileNativeCode(const NativeCodeTemplate& native_template) {
        ASSERT(!jit_interface->is_executing);
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&halt_reason)));
        if (!shared_slab)
            return NativeCodeImportOutcome::Unavailable;
        const auto revision = shared_slab->compilation_revision();
        try {
            const auto block = shared_slab->import_template(native_template, shared_slab->generation(), conf, revision);
            if (!block.entrypoint)
                return NativeCodeImportOutcome::Unavailable;
            return block.newly_emitted ? NativeCodeImportOutcome::Imported : NativeCodeImportOutcome::AlreadyPresent;
        } catch (...) {
            shared_slab->request_cache_clear();
            shared_slab->service_pending_invalidation();
            return NativeCodeImportOutcome::Unavailable;
        }
    }

    void SetPortableIRDemandProvider(PortableIRDemandProvider provider, void* user_arg) {
        portable_provider = provider;
        portable_provider_arg = user_arg;
        if (current_address_space) current_address_space->SetPortableIRDemandProvider(provider, user_arg);
    }

    void SetPortableIREmitCompletion(PortableIREmitCompletion completion, void* user_arg) {
        portable_completion = completion;
        portable_completion_arg = user_arg;
        if (current_address_space) current_address_space->SetPortableIREmitCompletion(completion, user_arg);
    }

    CodeCacheLookup LookupCodeCache(u64 descriptor) {
        ASSERT(!jit_interface->is_executing);
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&halt_reason)));
        if (shared_slab) {
            const auto generation = shared_slab->generation_snapshot();
            NativeCodeSlab::BlockDescriptor block;
            return {generation, shared_slab->find_block(descriptor, generation, block)};
        }
        return {current_address_space->GetCodeCacheGeneration(),
                current_address_space->Get(IR::LocationDescriptor{descriptor}) != nullptr};
    }

    void PrepareRun() {
        ASSERT(!jit_interface->is_executing);
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&halt_reason)));
        if (shared_slab) {
            GetSharedBlock(current_state.GetLocationDescriptor(), shared_slab->generation());
        } else {
            current_address_space->GetOrEmit(current_state.GetLocationDescriptor());
        }
    }

    u64 CodeCacheGeneration() const {
        return shared_slab ? shared_slab->generation_snapshot() : current_address_space->GetCodeCacheGeneration();
    }

    void SetHostExecutionBlockBudget(std::uint32_t) noexcept {}

    HostExecutionBudgetResult GetHostExecutionBudgetResult() const noexcept {
        return HostExecutionBudgetResult{};
    }

    void ClearCache() {
        std::unique_lock lock{invalidation_mutex};
        invalidate_entire_cache = true;
        HaltExecution(HaltReason::CacheInvalidation);
    }

    void InvalidateCacheRange(std::uint32_t start_address, std::size_t length) {
        if (length == 0) {
            return;
        }
        std::unique_lock lock{invalidation_mutex};
        invalid_cache_ranges.add(boost::icl::discrete_interval<u32>::closed(
            start_address, Backend::InclusiveRangeEnd(start_address, length)));
        HaltExecution(HaltReason::CacheInvalidation);
    }

    void Reset() {
        current_state = {};
        BindExecutionContext();
    }

    void HaltExecution(HaltReason hr) {
        Atomic::Or(&halt_reason, static_cast<u32>(hr));
        Atomic::Barrier();
    }

    void ClearHalt(HaltReason hr) {
        Atomic::And(&halt_reason, ~static_cast<u32>(hr));
        Atomic::Barrier();
    }

    std::array<std::uint32_t, 16>& Regs() {
        return current_state.regs;
    }

    const std::array<std::uint32_t, 16>& Regs() const {
        return current_state.regs;
    }

    std::array<std::uint32_t, 64>& ExtRegs() {
        return current_state.ext_regs;
    }

    const std::array<std::uint32_t, 64>& ExtRegs() const {
        return current_state.ext_regs;
    }

    std::uint32_t Cpsr() const {
        return current_state.Cpsr();
    }

    void SetCpsr(std::uint32_t value) {
        current_state.SetCpsr(value);
    }

    std::uint32_t Fpscr() const {
        return current_state.Fpscr();
    }

    void SetFpscr(std::uint32_t value) {
        current_state.SetFpscr(value);
    }

    void ClearExclusiveState() {
        current_state.exclusive_state = false;
    }

    void DumpDisassembly() const {
        ASSERT_FALSE("Unimplemented");
    }

    size_t CodeCacheUsed() const {
        return shared_slab ? shared_slab->code_cache_used() : current_address_space->GetCodeCacheUsed();
    }

private:
    std::shared_ptr<const NativeCodeTemplate> BuildTemplate(IR::Block& block, const UserConfig* source = nullptr) {
        if (!conf.tiered_compilation || !conf.enable_native_code_templates)
            return {};
        if (!private_builder) {
            auto builder_config = conf;
            // A recyclable private emission buffer, no dispatch table/prelude.
            builder_config.code_cache_size = 2U * 1024U * 1024U;
            private_builder = std::make_unique<A32AddressSpace>(builder_config, nullptr, nullptr, true);
        }
        return private_builder->BuildTemplate(block, source ? *source : conf);
    }

    static const void* LookupSharedThunk(void* arg) {
        auto& self = *static_cast<Impl*>(arg);
        const auto entry = self.GetSharedBlock(self.current_state.GetLocationDescriptor(), self.active_generation).entrypoint;
        // A sibling may have emitted this block; the slow lookup resumes
        // through an indirect branch rather than the published direct B.
        __asm__ volatile("isb" ::: "memory");
        return entry;
    }

    HaltReason ExecuteShared(bool step) {
        const auto generation = shared_slab->enter_execution(&current_state);
        active_generation = generation;
        SCOPE_EXIT {
            active_generation = 0;
            shared_slab->leave_execution(&current_state, generation);
        };
        auto location = current_state.GetLocationDescriptor();
        if (step) location = A32::LocationDescriptor{location}.SetSingleStepping(true);
        const auto block = GetSharedBlock(location, generation);
        auto* const callbacks = GetA32RuntimeCallbacks(conf);
        callbacks->MemoryExecutionResume();
        SCOPE_EXIT { callbacks->MemoryExecutionSuspend(); };
        // Synchronize this executor after quiescent patching or code reuse.
        // Cache maintenance on the publishing core does not flush our pipeline.
        __asm__ volatile("isb" ::: "memory");
        return step ? shared_slab->step_code(&current_state, block.entrypoint)
                    : shared_slab->run_code(&current_state, block.entrypoint);
    }

    NativeCodeSlab::BlockDescriptor GetSharedBlock(IR::LocationDescriptor descriptor, u64 generation) {
        // Snapshot before suspending the memory lease: source validation and
        // portable handoff must not adopt an invalidation that races the pause.
        const auto revision = shared_slab->compilation_revision();
        const A32MemoryExecutionPause pause{conf};
        NativeCodeSlab::BlockDescriptor existing;
        if (shared_slab->find_block(descriptor.Value(), generation, existing)) {
            if (shared_fast_dispatch && active_generation != 0) shared_fast_dispatch->Publish(descriptor, reinterpret_cast<CodePtr>(const_cast<void*>(existing.entrypoint)));
            if (jit_interface->is_executing && conf.native_code_block_lookup_callback)
                conf.native_code_block_lookup_callback(conf.native_code_block_lookup_callback_arg, descriptor.Value());
            return existing;
        }
        if (conf.enable_native_code_templates && shared_slab->space_remaining() >= 1024U * 1024U) {
            // A mapping change may have no installed block to halt. Fence the
            // callback's source validation as well as compilation below.
            auto* callbacks = GetA32RuntimeCallbacks(conf);
            if (auto native_template = callbacks->NativeCodeTemplateLookup(descriptor.Value())) {
                NativeCodeSlab::BlockDescriptor imported;
                bool import_failed = false;
                try {
                    if (native_template->LocationDescriptor() == descriptor.Value())
                        imported = shared_slab->import_template(*native_template, generation, conf, revision);
                } catch (...) {
                    // An allocation failure during publication may leave a
                    // partial index. Retire this generation before resuming.
                    import_failed = true;
                    shared_slab->request_cache_clear();
                }
                callbacks->NativeCodeTemplateCompleted(descriptor.Value(), imported.entrypoint != nullptr, imported.newly_emitted);
                if (import_failed)
                    return {shared_slab->return_from_run_code(), 0, generation};
                if (imported.entrypoint) {
                    if (shared_fast_dispatch && active_generation != 0)
                        shared_fast_dispatch->Publish(descriptor, reinterpret_cast<CodePtr>(const_cast<void*>(imported.entrypoint)));
                    return imported;
                }
                if (revision != shared_slab->compilation_revision()) {
                    HaltExecution(HaltReason::CacheInvalidation);
                    return {shared_slab->return_from_run_code(), 0, generation, false, {}};
                }
            }
        }
        if (jit_interface->is_executing && GetA32RuntimeCallbacks(conf)->DeferCodeTranslation(descriptor.Value())) {
            HaltExecution(HaltReason::CodeCacheMiss);
            return {shared_slab->return_from_run_code(), 0, generation};
        }
        const auto started = std::chrono::steady_clock::now();
        auto* prepared = portable_provider ? portable_provider(portable_provider_arg, descriptor.Value(), generation) : nullptr;
        bool completed = false;
        const auto complete = [&](PortableIREmitOutcome outcome) {
            if (prepared && !completed) {
                completed = true;
                if (portable_completion) portable_completion(portable_completion_arg, descriptor.Value(), generation, outcome);
            }
        };
        if (prepared && (prepared->Location() != descriptor || !prepared->HasTerminal())) {
            complete(PortableIREmitOutcome::EmitFailed);
            prepared = nullptr;
        }
        if (shared_slab->space_remaining() < 1024U * 1024U) {
            complete(PortableIREmitOutcome::EmitFailed);
            shared_slab->recycle_cache();
            return {shared_slab->return_from_run_code(), 0, generation};
        }
        NativeCodeSlab::BlockDescriptor emitted;
        try {
            auto ir = prepared ? std::move(*prepared) : TranslateA32IR(conf, descriptor);
            if (!prepared && jit_interface->is_executing && conf.tiered_compilation &&
                GetA32RuntimeCallbacks(conf)->DeferCodeEmission(ir, generation, revision)) {
                HaltExecution(HaltReason::CodeCacheMiss);
                return {shared_slab->return_from_run_code(), 0, generation};
            }
            auto native_template = BuildTemplate(ir);
            emitted = native_template
                ? shared_slab->import_template(*native_template, generation, conf, revision)
                : shared_slab->emit(ir, generation, conf, revision);
            if (emitted.newly_emitted && native_template)
                emitted.native_template = std::move(native_template);
            if (emitted.entrypoint) {
                complete(emitted.newly_emitted ? PortableIREmitOutcome::NativeEmitted : PortableIREmitOutcome::AlreadyPresent);
                if (!prepared && emitted.newly_emitted && emitted.native_template)
                    GetA32RuntimeCallbacks(conf)->NativeCodeTemplateProduced(std::move(emitted.native_template));
                if (!prepared && emitted.newly_emitted)
                    GetA32RuntimeCallbacks(conf)->CodeTranslationCompleted(descriptor.Value(),
                        static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count()), ir);
            } else {
                complete(PortableIREmitOutcome::EmitFailed);
            }
        } catch (...) {
            complete(PortableIREmitOutcome::EmitFailed);
            shared_slab->request_cache_clear();
            if (!prepared) throw;
        }
        if (!emitted.entrypoint) {
            if (revision != shared_slab->compilation_revision())
                HaltExecution(HaltReason::CacheInvalidation);
            return {shared_slab->return_from_run_code(), 0, generation};
        }
        if (shared_fast_dispatch && active_generation != 0) shared_fast_dispatch->Publish(descriptor, reinterpret_cast<CodePtr>(const_cast<void*>(emitted.entrypoint)));
        return emitted;
    }

    void* FastDispatchStorage() const {
        return shared_slab ? (shared_fast_dispatch ? shared_fast_dispatch->Data() : nullptr)
                           : current_address_space->FastDispatchTableStorage();
    }
    void BindExecutionContext() {
        current_state.halt_reason = &halt_reason;
        current_state.callbacks_link = conf.callbacks_link;
        current_state.lookup_link = conf.lookup_link;
        current_state.runtime_config_link = conf.runtime_config_link;
        current_state.fast_dispatch_table_link = conf.fast_dispatch_table_link;
        current_state.page_table_link = conf.page_table_link;
        current_state.read_page_table_link = conf.read_page_table_link;
        current_state.coprocessor_user_arg_link = conf.coprocessor_user_arg_link;
        if (conf.lookup_link) {
            conf.lookup_link->store(reinterpret_cast<u64>(shared_slab ? static_cast<void*>(this) : static_cast<void*>(current_address_space.get())), std::memory_order_release);
        }
        if (conf.runtime_config_link) {
            conf.runtime_config_link->store(reinterpret_cast<u64>(&conf), std::memory_order_release);
        }
        if (conf.fast_dispatch_table_link) {
            conf.fast_dispatch_table_link->store(reinterpret_cast<u64>(FastDispatchStorage()), std::memory_order_release);
        }
    }

    void PerformRequestedCacheInvalidation(HaltReason hr) {
        SCOPE_EXIT { if (shared_slab) shared_slab->service_pending_invalidation(); };
        if (Has(hr, HaltReason::CacheInvalidation)) {
            std::unique_lock lock{invalidation_mutex};

            ClearHalt(HaltReason::CacheInvalidation);

            if (invalidate_entire_cache) {
                if (shared_slab) shared_slab->request_cache_clear();
                else current_address_space->ClearCache();

                invalidate_entire_cache = false;
                invalid_cache_ranges.clear();
                return;
            }

            if (!invalid_cache_ranges.empty()) {
                if (shared_slab) {
                    for (const auto& range : invalid_cache_ranges)
                        shared_slab->request_cache_range(range.lower(), static_cast<size_t>(range.upper() - range.lower()) + 1);
                } else current_address_space->InvalidateCacheRanges(invalid_cache_ranges);

                invalid_cache_ranges.clear();
                return;
            }
        }
    }

    Jit* jit_interface;
    A32::UserConfig conf;
    A32JitState current_state{};
    std::unique_ptr<A32AddressSpace> current_address_space;
    std::unique_ptr<A32AddressSpace> private_builder;
    NativeCodeSlab* shared_slab{};
    std::unique_ptr<FastDispatchCache> shared_fast_dispatch;
    u64 active_generation{};
    PortableIRDemandProvider portable_provider{};
    void* portable_provider_arg{};
    PortableIREmitCompletion portable_completion{};
    void* portable_completion_arg{};
    A32Core core;

    volatile u32 halt_reason = 0;

    std::mutex invalidation_mutex;
    boost::icl::interval_set<u32> invalid_cache_ranges;
    bool invalidate_entire_cache = false;
};

Jit::Jit(UserConfig conf)
        : impl(std::make_unique<Impl>(this, conf)) {}

Jit::~Jit() = default;

Jit::NativeCodeImportOutcome Jit::PrecompileNativeCode(const NativeCodeTemplate& native_template) {
    return impl->PrecompileNativeCode(native_template);
}

void Jit::PrepareRun() {
    impl->PrepareRun();
}

HaltReason Jit::Run() {
    return impl->Run();
}

HaltReason Jit::Step() {
    return impl->Step();
}

void Jit::SetHostExecutionBlockBudget(std::uint32_t block_budget) {
    impl->SetHostExecutionBlockBudget(block_budget);
}

Jit::HostExecutionBudgetResult
Jit::GetHostExecutionBudgetResult() const {
    return impl->GetHostExecutionBudgetResult();
}

bool Jit::Precompile(std::uint64_t descriptor) {
    return impl->Precompile(descriptor);
}

bool Jit::OptimizeBlock(std::uint64_t descriptor) {
    return impl->OptimizeBlock(descriptor);
}

Jit::PortableIREmitOutcome Jit::EmitPreparedBlock(IR::Block block, u64 generation, u64 revision, bool baseline) {
    return impl->EmitPreparedBlock(std::move(block), generation, revision, baseline);
}

void Jit::GeneratePortableIR(std::uint64_t descriptor) {
    impl->GeneratePortableIR(descriptor);
}

Jit::PortableIREmitOutcome Jit::PrecompileWithResult(IR::Block block) {
    return impl->PrecompileWithResult(std::move(block));
}

bool Jit::Precompile(IR::Block block) {
    return PrecompileWithResult(std::move(block)) == PortableIREmitOutcome::NativeEmitted;
}

void Jit::SetPortableIRDemandProvider(PortableIRDemandProvider provider, void* user_arg) {
    impl->SetPortableIRDemandProvider(provider, user_arg);
}

void Jit::SetPortableIREmitCompletion(PortableIREmitCompletion completion, void* user_arg) {
    impl->SetPortableIREmitCompletion(completion, user_arg);
}

Jit::CodeCacheLookup Jit::LookupCodeCache(std::uint64_t descriptor) {
    return impl->LookupCodeCache(descriptor);
}

std::uint64_t Jit::CodeCacheGeneration() const {
    return impl->CodeCacheGeneration();
}

void Jit::ClearCache() {
    impl->ClearCache();
}

void Jit::InvalidateCacheRange(std::uint32_t start_address, std::size_t length) {
    impl->InvalidateCacheRange(start_address, length);
}

void Jit::Reset() {
    impl->Reset();
}

void Jit::HaltExecution(HaltReason hr) {
    impl->HaltExecution(hr);
}

void Jit::ClearHalt(HaltReason hr) {
    impl->ClearHalt(hr);
}

std::array<std::uint32_t, 16>& Jit::Regs() {
    return impl->Regs();
}

const std::array<std::uint32_t, 16>& Jit::Regs() const {
    return impl->Regs();
}

std::array<std::uint32_t, 64>& Jit::ExtRegs() {
    return impl->ExtRegs();
}

const std::array<std::uint32_t, 64>& Jit::ExtRegs() const {
    return impl->ExtRegs();
}

std::uint32_t Jit::Cpsr() const {
    return impl->Cpsr();
}

void Jit::SetCpsr(std::uint32_t value) {
    impl->SetCpsr(value);
}

std::uint32_t Jit::Fpscr() const {
    return impl->Fpscr();
}

void Jit::SetFpscr(std::uint32_t value) {
    impl->SetFpscr(value);
}

void Jit::ClearExclusiveState() {
    impl->ClearExclusiveState();
}

void Jit::DumpDisassembly() const {
    impl->DumpDisassembly();
}

std::size_t Jit::CodeCacheUsed() const {
    return impl->CodeCacheUsed();
}

}  // namespace Dynarmic::A32
