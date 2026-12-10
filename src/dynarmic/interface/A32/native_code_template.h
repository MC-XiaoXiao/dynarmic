/* This file is part of the dynarmic project. SPDX-License-Identifier: 0BSD */
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace Dynarmic::A32 {

// Opaque, immutable, process-local compilation result. It owns its bytes and
// relocations independently of the producing Jit. The object itself must never
// be persisted or transferred between host processes or library instances.
// Only the explicit codec below supports a bounded, audited persistent subset.
// Guest code identity, translation callback semantics and constant
// dependencies remain the client's contract:
// importing a template does not read or validate guest memory.
class NativeCodeTemplate {
public:
    virtual ~NativeCodeTemplate() = default;
    [[nodiscard]] virtual std::uint64_t LocationDescriptor() const noexcept = 0;
    [[nodiscard]] virtual bool IsBaseline() const noexcept { return false; }
    [[nodiscard]] virtual std::size_t CodeSize() const noexcept = 0;
    [[nodiscard]] virtual std::size_t MemoryFootprint() const noexcept = 0;

protected:
    NativeCodeTemplate() = default;
};

// Android ARM64 only. Unsupported or pointer-bearing templates return empty.
// The codec binds the emitter ELF build-id, host ISA and complete runtime ABI
// configuration. Restore only authenticated bytes produced by this codec;
// authentication, guest identity and constant-dependency validation belong to
// the caller. Deserialization never publishes executable memory. Import still
// checks the restored configuration against the destination runtime.
[[nodiscard]] std::vector<std::uint8_t> SerializeNativeCodeTemplate(const NativeCodeTemplate&) noexcept;
[[nodiscard]] std::shared_ptr<const NativeCodeTemplate> DeserializeNativeCodeTemplate(std::span<const std::uint8_t>) noexcept;
// Stable for this linked emitter and host ISA; empty when unsupported. Cache
// owners can discard an incompatible authenticated pack before decoding blocks.
[[nodiscard]] std::vector<std::uint8_t> NativeCodeTemplateCacheIdentity() noexcept;

}  // namespace Dynarmic::A32
