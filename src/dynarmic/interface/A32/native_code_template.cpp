/* This file is part of the dynarmic project. SPDX-License-Identifier: 0BSD */
#include "dynarmic/interface/A32/native_code_template.h"

#if defined(__ANDROID__) && defined(__aarch64__)

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <tuple>
#include <type_traits>

#include <elf.h>
#include <link.h>
#include <sys/auxv.h>

#include "dynarmic/backend/arm64/a32_native_code_template.h"

namespace Dynarmic::A32 {
namespace {
using namespace Backend::Arm64;
using Configuration = decltype(NativeTemplateConfiguration(std::declval<UserConfig>()));
constexpr std::array<u8, 8> magic{'D', 'Y', 'N', 'A', '6', '4', 0, 1};
constexpr size_t maximum_code_bytes = 1024 * 1024;
constexpr size_t maximum_archive_bytes = 8 * 1024 * 1024;

struct Environment {
    std::array<u8, 64> build_id{};
    size_t build_id_size{};
    u64 hwcap{}, hwcap2{};
};

const Environment& CurrentEnvironment() {
    // Bind the actual linked emitter, including ABI offsets, compiler options
    // and local patches. Missing ELF identities disable persistence.
    static const Environment environment = [] {
        Environment result;
        struct Search { std::uintptr_t anchor; Environment* result; } search{
            reinterpret_cast<std::uintptr_t>(&CurrentEnvironment), &result};
        dl_iterate_phdr([](dl_phdr_info* object, size_t, void* opaque) {
            auto& search = *static_cast<Search*>(opaque);
            const auto contains = [&](std::uintptr_t address, size_t size) {
                for (size_t i = 0; i < object->dlpi_phnum; ++i) {
                    const auto& p = object->dlpi_phdr[i];
                    const auto begin = object->dlpi_addr + p.p_vaddr;
                    if (p.p_type == PT_LOAD && address >= begin &&
                        size <= p.p_memsz && address - begin <= p.p_memsz - size)
                        return true;
                }
                return false;
            };
            if (!contains(search.anchor, 1))
                return 0;
            for (size_t i = 0; i < object->dlpi_phnum; ++i) {
                const auto& p = object->dlpi_phdr[i];
                const auto address = object->dlpi_addr + p.p_vaddr;
                if (p.p_type != PT_NOTE || p.p_memsz > 1024 * 1024 || !contains(address, p.p_memsz))
                    continue;
                const auto* bytes = reinterpret_cast<const u8*>(address);
                size_t position = 0;
                while (p.p_memsz - position >= sizeof(ElfW(Nhdr))) {
                    ElfW(Nhdr) note;
                    std::memcpy(&note, bytes + position, sizeof(note));
                    position += sizeof(note);
                    const size_t name_size = (static_cast<size_t>(note.n_namesz) + 3) & ~size_t{3};
                    const size_t data_size = (static_cast<size_t>(note.n_descsz) + 3) & ~size_t{3};
                    if (name_size > p.p_memsz - position || data_size > p.p_memsz - position - name_size)
                        break;
                    if (note.n_type == NT_GNU_BUILD_ID && note.n_namesz == 4 &&
                        std::memcmp(bytes + position, "GNU", 4) == 0 &&
                        note.n_descsz >= 16 && note.n_descsz <= search.result->build_id.size()) {
                        search.result->build_id_size = note.n_descsz;
                        std::memcpy(search.result->build_id.data(), bytes + position + name_size, note.n_descsz);
                        return 1;
                    }
                    position += name_size + data_size;
                }
            }
            return 1;
        }, &search);
        result.hwcap = getauxval(AT_HWCAP);
        result.hwcap2 = getauxval(AT_HWCAP2);
        return result;
    }();
    return environment;
}

struct Writer {
    std::vector<u8> bytes;
    void U8(u8 value) { bytes.push_back(value); }
    void U32(u32 value) { for (size_t i = 0; i < 4; ++i) U8(static_cast<u8>(value >> (8 * i))); }
    void U64(u64 value) { for (size_t i = 0; i < 8; ++i) U8(static_cast<u8>(value >> (8 * i))); }
    void Bytes(std::span<const u8> value) { bytes.insert(bytes.end(), value.begin(), value.end()); }
    template<typename T> void Value(T value) {
        if constexpr (std::is_same_v<T, bool> || sizeof(T) == 1) U8(static_cast<u8>(value));
        else { static_assert(sizeof(T) <= 4); U32(static_cast<u32>(value)); }
    }
};

void WriteEnvironment(Writer& writer, const Environment& environment) {
    writer.Bytes(magic); writer.U8(static_cast<u8>(environment.build_id_size));
    writer.Bytes(std::span{environment.build_id}.first(environment.build_id_size));
    writer.U64(environment.hwcap); writer.U64(environment.hwcap2);
}

struct Reader {
    std::span<const u8> bytes;
    bool U8(u8& value) { if (bytes.empty()) return false; value = bytes.front(); bytes = bytes.subspan(1); return true; }
    bool U32(u32& value) {
        if (bytes.size() < 4) return false;
        value = 0;
        for (size_t i = 0; i < 4; ++i) value |= static_cast<u32>(bytes[i]) << (8 * i);
        bytes = bytes.subspan(4);
        return true;
    }
    bool U64(u64& value) {
        u32 lo, hi;
        if (!U32(lo) || !U32(hi)) return false;
        value = lo | (static_cast<u64>(hi) << 32);
        return true;
    }
    bool Bytes(size_t size, std::span<const u8>& value) {
        if (size > bytes.size()) return false;
        value = bytes.first(size); bytes = bytes.subspan(size); return true;
    }
    template<typename T> bool Value(T& value) {
        if constexpr (std::is_same_v<T, bool> || sizeof(T) == 1) {
            u8 raw;
            if (!U8(raw) || (std::is_same_v<T, bool> && raw > 1)) return false;
            value = static_cast<T>(raw);
        } else {
            static_assert(sizeof(T) <= 4);
            u32 raw;
            if (!U32(raw)) return false;
            if constexpr (std::is_same_v<T, int>)
                if (raw > static_cast<u32>(std::numeric_limits<int>::max())) return false;
            value = static_cast<T>(raw);
        }
        return true;
    }
};

bool ValidConfiguration(const Configuration& configuration) {
    return std::get<0>(configuration) >= ArchVersion::v3 && std::get<0>(configuration) <= ArchVersion::v8 &&
        (static_cast<u32>(std::get<1>(configuration)) & ~0x001fffffU) == 0 &&
        (!std::get<11>(configuration) || std::get<13>(configuration)) &&
        (!std::get<12>(configuration) || std::get<14>(configuration)) &&
        std::get<18>(configuration) >= 0 && std::get<18>(configuration) < 64;
}

bool ValidDescriptor(u64 value) {
    const LocationDescriptor descriptor{IR::LocationDescriptor{value}};
    return descriptor.UniqueHash() == value && (descriptor.PC() & (descriptor.TFlag() ? 1U : 3U)) == 0;
}

s64 SignedImmediate(u32 word, unsigned shift, unsigned bits) {
    const u32 immediate = (word >> shift) & ((u32{1} << bits) - 1);
    return (static_cast<s64>(immediate ^ (u32{1} << (bits - 1))) - (s64{1} << (bits - 1))) * 4;
}

bool ValidPayload(std::span<const u8> bytes, u32 hot_size, std::span<const Relocation> relocations,
                  const EmittedBlockInfo::BlockRelocationMap& links) {
    if (bytes.empty() || bytes.size() > maximum_code_bytes || bytes.size() % 4 ||
        hot_size == 0 || hot_size > bytes.size() || hot_size % 4)
        return false;
    const auto word = [&](size_t offset) { u32 value; std::memcpy(&value, bytes.data() + offset, 4); return value; };
    const auto offset_valid = [&](size_t offset, size_t size = 4) { return offset % 4 == 0 && size <= bytes.size() && offset <= bytes.size() - size; };
    std::vector<u64> occupied((bytes.size() / 4 + 63) / 64);
    const auto claim = [&](u32 offset) {
        const size_t index = offset / 4;
        const u64 bit = u64{1} << (index % 64);
        if (occupied[index / 64] & bit) return false;
        occupied[index / 64] |= bit; return true;
    };
    for (const auto& relocation : relocations) {
        if (!offset_valid(relocation.code_offset) || !claim(relocation.code_offset)) return false;
        const auto instruction = word(relocation.code_offset);
        switch (relocation.target) {
        case LinkTarget::ReturnToDispatcher: case LinkTarget::ReturnFromRunCode:
        case LinkTarget::ReadMemory8: case LinkTarget::ReadMemory16: case LinkTarget::ReadMemory32: case LinkTarget::ReadMemory64:
        case LinkTarget::WrappedReadMemory8: case LinkTarget::WrappedReadMemory16: case LinkTarget::WrappedReadMemory32: case LinkTarget::WrappedReadMemory64:
        case LinkTarget::ExclusiveReadMemory8: case LinkTarget::ExclusiveReadMemory16: case LinkTarget::ExclusiveReadMemory32: case LinkTarget::ExclusiveReadMemory64:
        case LinkTarget::WriteMemory8: case LinkTarget::WriteMemory16: case LinkTarget::WriteMemory32: case LinkTarget::WriteMemory64:
        case LinkTarget::SwapMemory8: case LinkTarget::SwapMemory32:
        case LinkTarget::WrappedWriteMemory8: case LinkTarget::WrappedWriteMemory16: case LinkTarget::WrappedWriteMemory32: case LinkTarget::WrappedWriteMemory64:
        case LinkTarget::ExclusiveWriteMemory8: case LinkTarget::ExclusiveWriteMemory16: case LinkTarget::ExclusiveWriteMemory32: case LinkTarget::ExclusiveWriteMemory64:
        case LinkTarget::CallSVC: case LinkTarget::ExceptionRaised: case LinkTarget::InstructionSynchronizationBarrierRaised:
            if (instruction != 0xd503201fU || relocation.block_offset != 0) return false;
            break;
        case LinkTarget::BlockConditionalBranch:
            if (!offset_valid(relocation.block_offset) ||
                !((instruction & 0xff000010U) == 0x54000000U || (instruction & 0x7e000000U) == 0x34000000U) ||
                static_cast<s64>(relocation.code_offset) + SignedImmediate(instruction, 5, 19) != relocation.block_offset)
                return false;
            break;
        case LinkTarget::BlockBranch:
            if (!offset_valid(relocation.block_offset) || (instruction & 0xfc000000U) != 0x14000000U ||
                static_cast<s64>(relocation.code_offset) + SignedImmediate(instruction, 0, 26) != relocation.block_offset)
                return false;
            break;
        default: return false;
        }
    }
    for (const auto& [target, sites] : links) {
        if (!ValidDescriptor(target.Value()) || sites.empty()) return false;
        for (const auto& site : sites) {
            const size_t size = site.type == BlockRelocationType::MoveToScratch1 ? 8 : 4;
            if (!offset_valid(site.code_offset, size) || site.code_offset + size > hot_size || !claim(site.code_offset)) return false;
            if (site.type == BlockRelocationType::Branch) {
                if (word(site.code_offset) != 0xd503201fU) return false;
            } else if (site.type == BlockRelocationType::MoveToScratch1) {
                if (word(site.code_offset) != 0xd4200000U || word(site.code_offset + 4) != 0xd503201fU || !claim(site.code_offset + 4)) return false;
            } else return false;
        }
    }
    // Audited emitters use no literal pools or absolute code addresses. Reject
    // unexpected PC-address materialization and indirect host-call encodings.
    // Unrelocated immediate branches must remain entirely inside this block.
    for (size_t offset = 0; offset < bytes.size(); offset += 4) {
        const u32 instruction = word(offset);
        if ((instruction & 0xfffffc1fU) == 0xd63f0000U ||
            (instruction & 0x1f000000U) == 0x10000000U ||
            (instruction & 0x3b000000U) == 0x18000000U)
            return false;
        s64 destination;
        if ((instruction & 0x7c000000U) == 0x14000000U) destination = static_cast<s64>(offset) + SignedImmediate(instruction, 0, 26);
        else if ((instruction & 0xff000010U) == 0x54000000U || (instruction & 0x7e000000U) == 0x34000000U)
            destination = static_cast<s64>(offset) + SignedImmediate(instruction, 5, 19);
        else if ((instruction & 0x7e000000U) == 0x36000000U) destination = static_cast<s64>(offset) + SignedImmediate(instruction, 5, 14);
        else continue;
        if (destination < 0 || static_cast<size_t>(destination) >= bytes.size()) return false;
    }
    return true;
}

}  // namespace

std::vector<std::uint8_t> NativeCodeTemplateCacheIdentity() noexcept {
    try {
        const auto& environment = CurrentEnvironment();
        if (environment.build_id_size == 0 || environment.hwcap == 0) return {};
        Writer writer;
        writer.bytes.reserve(89);
        WriteEnvironment(writer, environment);
        return std::move(writer.bytes);
    } catch (...) { return {}; }
}

std::vector<std::uint8_t> SerializeNativeCodeTemplate(const NativeCodeTemplate& opaque) noexcept {
    try {
        static_assert(std::endian::native == std::endian::little);
        const auto* captured = dynamic_cast<const A32NativeCodeTemplate*>(&opaque);
        const auto& environment = CurrentEnvironment();
        if (!captured || !captured->persistent_safe || environment.build_id_size == 0 || environment.hwcap == 0 ||
            !ValidConfiguration(captured->configuration) || !ValidDescriptor(captured->location.Value()) ||
            !ValidDescriptor(captured->end_location.Value()) ||
            LocationDescriptor{captured->end_location}.PC() <= LocationDescriptor{captured->location}.PC())
            return {};
        static const EmittedBlockInfo::BlockRelocationMap no_links;
        const auto& links = captured->block_relocations ? *captured->block_relocations : no_links;
        const auto words = captured->payload.Words();
        const std::span<const u8> code{reinterpret_cast<const u8*>(words.data()), words.size_bytes()};
        const auto relocations = captured->payload.Relocations();
        if (!ValidPayload(code, captured->hot_size, relocations, links)) return {};
        size_t total = 160 + code.size() + relocations.size() * 12;
        for (const auto& [target, sites] : links) total += 12 + sites.size() * 8;
        if (total > maximum_archive_bytes) return {};
        Writer writer;
        writer.bytes.reserve(total);
        WriteEnvironment(writer, environment);
        std::apply([&](auto... fields) { (writer.Value(fields), ...); }, captured->configuration);
        writer.Value(captured->baseline); writer.U64(captured->location.Value()); writer.U64(captured->end_location.Value());
        writer.U32(static_cast<u32>(code.size())); writer.U32(captured->hot_size);
        writer.U32(static_cast<u32>(relocations.size())); writer.U32(static_cast<u32>(links.size()));
        writer.Bytes(code);
        for (const auto& relocation : relocations) {
            writer.U32(relocation.code_offset); writer.U32(static_cast<u32>(relocation.target)); writer.U32(relocation.block_offset);
        }
        for (const auto& [target, sites] : links) {
            writer.U64(target.Value()); writer.U32(static_cast<u32>(sites.size()));
            for (const auto& site : sites) { writer.U32(site.code_offset); writer.U32(static_cast<u32>(site.type)); }
        }
        return std::move(writer.bytes);
    } catch (...) { return {}; }
}

std::shared_ptr<const NativeCodeTemplate> DeserializeNativeCodeTemplate(std::span<const std::uint8_t> bytes) noexcept {
    try {
        if (bytes.size() > maximum_archive_bytes) return {};
        const auto& environment = CurrentEnvironment();
        if (environment.build_id_size == 0 || environment.hwcap == 0) return {};
        Reader reader{bytes};
        std::span<const u8> field;
        u8 build_id_size;
        u64 hwcap, hwcap2;
        if (!reader.Bytes(magic.size(), field) || !std::equal(field.begin(), field.end(), magic.begin()) ||
            !reader.U8(build_id_size) || build_id_size != environment.build_id_size ||
            !reader.Bytes(build_id_size, field) || !std::equal(field.begin(), field.end(), environment.build_id.begin()) ||
            !reader.U64(hwcap) || !reader.U64(hwcap2) || hwcap != environment.hwcap || hwcap2 != environment.hwcap2)
            return {};
        Configuration configuration{};
        if (!std::apply([&](auto&... fields) { return (reader.Value(fields) && ...); }, configuration) || !ValidConfiguration(configuration)) return {};
        bool baseline;
        u64 location, end_location;
        u32 code_size, hot_size, relocation_count, target_count;
        if (!reader.Value(baseline) || !reader.U64(location) || !reader.U64(end_location) ||
            !ValidDescriptor(location) || !ValidDescriptor(end_location) ||
            LocationDescriptor{IR::LocationDescriptor{end_location}}.PC() <= LocationDescriptor{IR::LocationDescriptor{location}}.PC() ||
            !reader.U32(code_size) || code_size == 0 || code_size > maximum_code_bytes || code_size % 4 ||
            !reader.U32(hot_size) || !reader.U32(relocation_count) || relocation_count > code_size / 4 ||
            !reader.U32(target_count) || target_count > code_size / 4 ||
            static_cast<u64>(relocation_count) * 12 + static_cast<u64>(target_count) * 20 + code_size > reader.bytes.size() ||
            !reader.Bytes(code_size, field))
            return {};
        const auto code = field;
        if (!reader.Bytes(static_cast<size_t>(relocation_count) * sizeof(Relocation), field)) return {};
        A32NativeTemplatePayload payload{code, field};
        EmittedBlockInfo::BlockRelocationMap links;
        links.reserve(target_count);
        u64 previous_target = 0;
        size_t site_count = 0;
        for (u32 i = 0; i < target_count; ++i) {
            u64 target;
            u32 count;
            if (!reader.U64(target) || (i && target <= previous_target) || !reader.U32(count) || count == 0 ||
                count > code_size / 4 - site_count || static_cast<u64>(count) * 8 > reader.bytes.size()) return {};
            previous_target = target; site_count += count;
            auto& sites = links.emplace_hint(links.end(), IR::LocationDescriptor{target}, EmittedBlockInfo::BlockRelocationMap::mapped_type{})->second;
            sites.reserve(count);
            for (u32 j = 0; j < count; ++j) {
                u32 offset, type;
                if (!reader.U32(offset) || !reader.U32(type) || type > static_cast<u32>(BlockRelocationType::MoveToScratch1)) return {};
                sites.push_back({offset, static_cast<BlockRelocationType>(type)});
            }
        }
        if (!reader.bytes.empty() || !ValidPayload(code, hot_size, payload.Relocations(), links)) return {};
        auto shared_links = links.empty() ? nullptr : std::make_shared<const EmittedBlockInfo::BlockRelocationMap>(std::move(links));
        return std::make_shared<const A32NativeCodeTemplate>(std::move(configuration), baseline,
            IR::LocationDescriptor{location}, IR::LocationDescriptor{end_location}, hot_size,
            std::move(payload), std::move(shared_links));
    } catch (...) { return {}; }
}

}  // namespace Dynarmic::A32

#if defined(__ANDROID__) && defined(__aarch64__)
namespace Dynarmic::Backend::Arm64 {
u64 PersistentA32HostCapabilities() noexcept {
    // Eligibility runs under the code-slab lock. It needs no ELF traversal;
    // resolve the linked-emitter identity only when the codec is actually used.
    static const u64 capabilities = getauxval(AT_HWCAP);
    return capabilities;
}
}  // namespace Dynarmic::Backend::Arm64
#endif

#else
namespace Dynarmic::A32 {
std::vector<std::uint8_t> SerializeNativeCodeTemplate(const NativeCodeTemplate&) noexcept { return {}; }
std::shared_ptr<const NativeCodeTemplate> DeserializeNativeCodeTemplate(std::span<const std::uint8_t>) noexcept { return {}; }
std::vector<std::uint8_t> NativeCodeTemplateCacheIdentity() noexcept { return {}; }
}  // namespace Dynarmic::A32
#endif
