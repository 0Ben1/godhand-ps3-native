#include "ps3_premium_mod.h"
#include "ps3_godhand_hooks.h"

#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace
{
    // -------------------------------------------------------------------------
    // Explicit little-endian readers (PS3 Cell PPU is BIG-ENDIAN).
    // -------------------------------------------------------------------------
    inline uint32_t readLe32(const uint8_t *p) noexcept
    {
        return static_cast<uint32_t>(p[0]) |
               (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) |
               (static_cast<uint32_t>(p[3]) << 24);
    }

    inline uint64_t readLe64(const uint8_t *p) noexcept
    {
        return static_cast<uint64_t>(readLe32(p)) |
               (static_cast<uint64_t>(readLe32(p + 4)) << 32);
    }

    inline bool seekPack(std::FILE *file, uint64_t offset) noexcept
    {
#if defined(_WIN32)
        return offset <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) &&
               _fseeki64(file, static_cast<int64_t>(offset), SEEK_SET) == 0;
#else
        return offset <= static_cast<uint64_t>(std::numeric_limits<off_t>::max()) &&
               fseeko(file, static_cast<off_t>(offset), SEEK_SET) == 0;
#endif
    }

    // -------------------------------------------------------------------------
    // GHMP v1 pack entry record (decoded into host-endian struct on load).
    // Entries are guaranteed sorted ascending by `isoOffset` and non-overlapping.
    // -------------------------------------------------------------------------
    struct PackRangeEntry
    {
        uint32_t afsIndex;
        uint64_t isoOffset;
        uint32_t vanillaSize;
        uint32_t modSize;
        uint64_t spanEnd;
        uint64_t packOffset;
        uint32_t crc32;
        bool     logged = false;
    };

    static constexpr uint32_t kPackMagicVersion = 1u;
    static constexpr size_t   kPackHeaderBytes  = 32u;
    static constexpr size_t   kPackEntryBytes   = 32u;
    static constexpr uint32_t kRdramSize        = 32u * 1024u * 1024u;

    struct PackState
    {
        std::mutex                  mutex;
        std::FILE                  *file = nullptr;
        std::vector<PackRangeEntry> entries;
        uint32_t                    logicalAfsCount = 0u;
        uint64_t                    totalPayloadBytes = 0u;
        std::atomic<bool>           loaded{false};
        std::atomic<bool>           enabled{false};
        std::atomic<uint64_t>       overlayHits{0u};
        std::atomic<uint64_t>       overlayBytes{0u};
        unsigned                    loggedRanges = 0u;
        std::atomic<uint32_t>       elfDataApplied{0u};
        std::atomic<uint64_t>       hitReactionOverrides{0u};
    };

    PackState &packState() noexcept
    {
        static PackState s;
        return s;
    }

    // -------------------------------------------------------------------------
    // 82 modified `.data` bytes from SLUS_215.03 (technique damage table,
    // 0x003BC914..0x003BD054). Extracted byte-for-byte from mod.iso vs vanilla.
    // -------------------------------------------------------------------------
    static const Ps3PremiumModElfDataPatch kElfDataPatches[82] = {
        {0x003BC914u, 0x00u, 0x0Au}, {0x003BC918u, 0x00u, 0x0Au}, {0x003BC91Cu, 0x00u, 0x0Au}, {0x003BC920u, 0x00u, 0x1Eu},
        {0x003BC924u, 0x04u, 0x08u}, {0x003BC928u, 0x04u, 0x08u}, {0x003BC938u, 0x08u, 0x0Au}, {0x003BC93Cu, 0x08u, 0x0Au},
        {0x003BC94Cu, 0x0Cu, 0x0Fu}, {0x003BC950u, 0x0Cu, 0x0Fu}, {0x003BC964u, 0x00u, 0x0Au}, {0x003BC968u, 0x00u, 0x0Au},
        {0x003BC96Cu, 0x00u, 0x14u}, {0x003BC974u, 0x14u, 0x0Fu}, {0x003BC978u, 0x00u, 0x0Fu}, {0x003BC97Cu, 0x00u, 0x0Fu},
        {0x003BC980u, 0x00u, 0x19u}, {0x003BC988u, 0x1Eu, 0x14u}, {0x003BC98Cu, 0x00u, 0x14u}, {0x003BC990u, 0x00u, 0x14u},
        {0x003BC994u, 0x00u, 0x1Eu}, {0x003BCA00u, 0x14u, 0x20u}, {0x003BCA64u, 0x04u, 0x28u}, {0x003BCA90u, 0x14u, 0x1Eu},
        {0x003BCAF0u, 0x10u, 0x26u}, {0x003BCB04u, 0x09u, 0x05u}, {0x003BCB08u, 0x00u, 0x08u}, {0x003BCB0Cu, 0x00u, 0x0Au},
        {0x003BCB10u, 0x00u, 0x19u}, {0x003BCB18u, 0x05u, 0x0Fu}, {0x003BCB1Cu, 0x05u, 0x23u}, {0x003BCB20u, 0x05u, 0x00u},
        {0x003BCB2Cu, 0x06u, 0x0Au}, {0x003BCB30u, 0x06u, 0x0Au}, {0x003BCB34u, 0x06u, 0x0Au}, {0x003BCB40u, 0x08u, 0x0Cu},
        {0x003BCB44u, 0x08u, 0x0Cu}, {0x003BCB48u, 0x08u, 0x0Cu}, {0x003BCB54u, 0x19u, 0x23u}, {0x003BCB68u, 0x10u, 0x64u},
        {0x003BCB7Cu, 0x06u, 0x14u}, {0x003BCB80u, 0x00u, 0x19u}, {0x003BCB84u, 0x00u, 0x1Eu}, {0x003BCB88u, 0x00u, 0x3Cu},
        {0x003BCBCCu, 0x10u, 0x14u}, {0x003BCBD0u, 0x18u, 0x1Eu}, {0x003BCBE0u, 0x19u, 0x5Au}, {0x003BCBF4u, 0x0Cu, 0x23u},
        {0x003BCC08u, 0x14u, 0x55u}, {0x003BCC30u, 0x1Cu, 0x28u}, {0x003BCC94u, 0x1Eu, 0x22u}, {0x003BCCA8u, 0x05u, 0x0Au},
        {0x003BCCACu, 0x0Au, 0x14u}, {0x003BCD34u, 0x0Au, 0x14u}, {0x003BCD38u, 0x00u, 0x14u}, {0x003BCD3Cu, 0x00u, 0x14u},
        {0x003BCD40u, 0x00u, 0x28u}, {0x003BCD48u, 0x12u, 0x50u}, {0x003BCD5Cu, 0x09u, 0x28u}, {0x003BCD7Cu, 0x00u, 0x0Au},
        {0x003BCD80u, 0x00u, 0x32u}, {0x003BCD98u, 0x19u, 0x28u}, {0x003BCDD4u, 0x08u, 0x32u}, {0x003BCDE8u, 0x17u, 0x14u},
        {0x003BCDECu, 0x00u, 0x1Eu}, {0x003BCDF0u, 0x00u, 0x2Cu}, {0x003BCDFCu, 0x16u, 0x19u}, {0x003BCE00u, 0x00u, 0x19u},
        {0x003BCE04u, 0x00u, 0x19u}, {0x003BCE08u, 0x00u, 0x19u}, {0x003BCE0Cu, 0x00u, 0x3Cu}, {0x003BCE10u, 0x13u, 0x19u},
        {0x003BCE4Cu, 0x0Au, 0x0Fu}, {0x003BCE50u, 0x0Fu, 0x19u}, {0x003BCF78u, 0x14u, 0x0Au}, {0x003BCF7Cu, 0x00u, 0x0Fu},
        {0x003BCF80u, 0x00u, 0x12u}, {0x003BCF84u, 0x00u, 0x17u}, {0x003BCF88u, 0x00u, 0x22u}, {0x003BCF8Cu, 0x28u, 0xC8u},
        {0x003BD004u, 0x32u, 0x46u}, {0x003BD054u, 0x12u, 0x3Cu},
    };

    // -------------------------------------------------------------------------
    // 103 modified `.text` hit-reaction `addiu` immediates across 5 functions:
    //   - func_0010F1F0 (4 sites)
    //   - func_001125A0 (1 site)
    //   - func_00112CB8 (7 sites)
    //   - func_00113228 (2 sites)
    //   - func_001269E0 (89 sites)
    //
    // Every single site loads `$a2` (reg 6) or `$a3` (reg 7) immediately before
    // `JAL 0x0010A408` (53 sites) or `JAL 0x0010A420` (50 sites), with 103
    // strictly unique `$ra` return addresses sorted ascending for O(log N) lookup.
    // -------------------------------------------------------------------------
    static const Ps3PremiumModHitReactionPatch kHitReactionPatches[103] = {
        {0x0010F2A0u, 0x0010F290u, 0x0010A408u, 7u, 28u, 36u},
        {0x0010F2BCu, 0x0010F2A8u, 0x0010A420u, 7u, 28u, 37u},
        {0x0010F300u, 0x0010F2F0u, 0x0010A408u, 7u, 28u, 36u},
        {0x0010F31Cu, 0x0010F30Cu, 0x0010A420u, 7u, 28u, 37u},
        {0x001126A8u, 0x00112694u, 0x0010A420u, 7u, 30u, 37u},
        {0x00112E40u, 0x00112E2Cu, 0x0010A408u, 6u, 10u, 14u},
        {0x00112E94u, 0x00112E84u, 0x0010A408u, 7u, 35u, 36u},
        {0x00112F48u, 0x00112F38u, 0x0010A408u, 7u, 36u, 35u},
        {0x00112FC0u, 0x00112FACu, 0x0010A408u, 6u, 10u, 14u},
        {0x00112FDCu, 0x00112FC8u, 0x0010A420u, 6u, 13u, 14u},
        {0x00113034u, 0x00113024u, 0x0010A408u, 7u, 39u, 37u},
        {0x00113050u, 0x00113040u, 0x0010A420u, 7u, 39u, 37u},
        {0x00113300u, 0x001132F0u, 0x0010A408u, 7u, 38u, 84u},
        {0x0011331Cu, 0x00113308u, 0x0010A420u, 7u, 38u, 84u},
        {0x00126B6Cu, 0x00126B5Cu, 0x0010A408u, 7u, 7u,  3u},
        {0x00126B88u, 0x00126B78u, 0x0010A420u, 7u, 2u,  3u},
        {0x0012705Cu, 0x0012704Cu, 0x0010A408u, 7u, 7u,  44u},
        {0x00127078u, 0x00127068u, 0x0010A420u, 7u, 7u,  39u},
        {0x001270D8u, 0x001270C8u, 0x0010A408u, 7u, 45u, 44u},
        {0x001270F4u, 0x001270E4u, 0x0010A420u, 7u, 45u, 39u},
        {0x00127154u, 0x00127144u, 0x0010A408u, 7u, 7u,  83u},
        {0x00127170u, 0x00127160u, 0x0010A420u, 7u, 7u,  83u},
        {0x001271ECu, 0x001271DCu, 0x0010A420u, 7u, 7u,  39u},
        {0x0012724Cu, 0x0012723Cu, 0x0010A408u, 7u, 1u,  3u},
        {0x00127268u, 0x00127258u, 0x0010A420u, 7u, 1u,  29u},
        {0x0012753Cu, 0x0012752Cu, 0x0010A408u, 7u, 17u, 1u},
        {0x00127558u, 0x00127548u, 0x0010A420u, 7u, 17u, 1u},
        {0x001275B8u, 0x001275A8u, 0x0010A408u, 7u, 17u, 83u},
        {0x001275DCu, 0x001275CCu, 0x0010A420u, 7u, 17u, 83u},
        {0x0012763Cu, 0x0012762Cu, 0x0010A408u, 7u, 23u, 83u},
        {0x00127660u, 0x00127650u, 0x0010A420u, 7u, 23u, 29u},
        {0x001276D0u, 0x001276C0u, 0x0010A408u, 7u, 7u,  44u},
        {0x001276ECu, 0x001276DCu, 0x0010A420u, 7u, 7u,  44u},
        {0x0012774Cu, 0x0012773Cu, 0x0010A408u, 7u, 45u, 39u},
        {0x00127768u, 0x00127758u, 0x0010A420u, 7u, 45u, 39u},
        {0x00127844u, 0x00127834u, 0x0010A408u, 7u, 10u, 28u},
        {0x00127868u, 0x00127858u, 0x0010A420u, 7u, 10u, 28u},
        {0x001278D0u, 0x001278C0u, 0x0010A408u, 7u, 10u, 83u},
        {0x001278F4u, 0x001278E4u, 0x0010A420u, 7u, 10u, 83u},
        {0x001279D8u, 0x001279C8u, 0x0010A408u, 7u, 1u,  39u},
        {0x001279F4u, 0x001279E4u, 0x0010A420u, 7u, 1u,  39u},
        {0x00127B40u, 0x00127B30u, 0x0010A408u, 7u, 1u,  39u},
        {0x00127B5Cu, 0x00127B4Cu, 0x0010A420u, 7u, 1u,  39u},
        {0x00127BBCu, 0x00127BACu, 0x0010A408u, 7u, 1u,  39u},
        {0x00127BE0u, 0x00127BD0u, 0x0010A420u, 7u, 1u,  39u},
        {0x00127CC4u, 0x00127CB4u, 0x0010A408u, 7u, 1u,  39u},
        {0x00127CE0u, 0x00127CD0u, 0x0010A420u, 7u, 1u,  39u},
        {0x00127D40u, 0x00127D30u, 0x0010A408u, 7u, 15u, 29u},
        {0x00127D5Cu, 0x00127D4Cu, 0x0010A420u, 7u, 15u, 29u},
        {0x00127E38u, 0x00127E28u, 0x0010A408u, 7u, 1u,  39u},
        {0x00127E54u, 0x00127E44u, 0x0010A420u, 7u, 1u,  39u},
        {0x00127F30u, 0x00127F20u, 0x0010A408u, 7u, 12u, 39u},
        {0x00127F4Cu, 0x00127F3Cu, 0x0010A420u, 7u, 12u, 39u},
        {0x001280A4u, 0x00128094u, 0x0010A408u, 7u, 7u,  83u},
        {0x001280C0u, 0x001280B0u, 0x0010A420u, 7u, 2u,  83u},
        {0x00128120u, 0x00128110u, 0x0010A408u, 7u, 45u, 83u},
        {0x00128144u, 0x00128134u, 0x0010A420u, 7u, 1u,  15u},
        {0x001281C0u, 0x001281B0u, 0x0010A420u, 7u, 8u,  83u},
        {0x00128220u, 0x00128210u, 0x0010A408u, 7u, 10u, 83u},
        {0x0012823Cu, 0x0012822Cu, 0x0010A420u, 7u, 1u,  15u},
        {0x00128334u, 0x00128324u, 0x0010A408u, 7u, 7u,  2u},
        {0x001283B0u, 0x001283A0u, 0x0010A408u, 7u, 7u,  45u},
        {0x001283CCu, 0x001283BCu, 0x0010A420u, 7u, 2u,  45u},
        {0x00128524u, 0x00128514u, 0x0010A408u, 7u, 25u, 39u},
        {0x00128540u, 0x00128530u, 0x0010A420u, 7u, 25u, 39u},
        {0x001285A0u, 0x00128590u, 0x0010A408u, 7u, 25u, 37u},
        {0x0012861Cu, 0x0012860Cu, 0x0010A408u, 7u, 7u,  44u},
        {0x00128638u, 0x00128628u, 0x0010A420u, 7u, 7u,  34u},
        {0x00128698u, 0x00128688u, 0x0010A408u, 7u, 45u, 35u},
        {0x001286BCu, 0x001286ACu, 0x0010A420u, 7u, 45u, 29u},
        {0x0012879Cu, 0x0012878Cu, 0x0010A408u, 7u, 7u,  45u},
        {0x001287B8u, 0x001287A8u, 0x0010A420u, 7u, 7u,  45u},
        {0x00128818u, 0x00128808u, 0x0010A408u, 7u, 7u,  44u},
        {0x00128834u, 0x00128824u, 0x0010A420u, 7u, 7u,  39u},
        {0x00128894u, 0x00128884u, 0x0010A408u, 7u, 1u,  39u},
        {0x001288B0u, 0x001288A0u, 0x0010A420u, 7u, 1u,  39u},
        {0x00128924u, 0x00128914u, 0x0010A408u, 7u, 2u,  37u},
        {0x00128948u, 0x00128938u, 0x0010A420u, 7u, 2u,  37u},
        {0x001289A8u, 0x00128998u, 0x0010A408u, 7u, 14u, 37u},
        {0x001289CCu, 0x001289BCu, 0x0010A420u, 7u, 14u, 37u},
        {0x00128A2Cu, 0x00128A1Cu, 0x0010A408u, 7u, 5u,  39u},
        {0x00128A48u, 0x00128A38u, 0x0010A420u, 7u, 5u,  39u},
        {0x00128AB8u, 0x00128AA8u, 0x0010A408u, 7u, 5u,  29u},
        {0x00128AD4u, 0x00128AC4u, 0x0010A420u, 7u, 5u,  29u},
        {0x00128BB0u, 0x00128BA0u, 0x0010A408u, 7u, 7u,  28u},
        {0x00128BCCu, 0x00128BBCu, 0x0010A420u, 7u, 7u,  28u},
        {0x00128C3Cu, 0x00128C2Cu, 0x0010A408u, 7u, 10u, 8u},
        {0x00128C58u, 0x00128C48u, 0x0010A420u, 7u, 10u, 15u},
        {0x00128CB8u, 0x00128CA8u, 0x0010A408u, 7u, 22u, 36u},
        {0x00128CD4u, 0x00128CC4u, 0x0010A420u, 7u, 22u, 29u},
        {0x00128D44u, 0x00128D34u, 0x0010A408u, 7u, 6u,  35u},
        {0x00128DC0u, 0x00128DB0u, 0x0010A408u, 7u, 6u,  39u},
        {0x00128DDCu, 0x00128DCCu, 0x0010A420u, 7u, 6u,  39u},
        {0x00128EC8u, 0x00128EB8u, 0x0010A408u, 7u, 5u,  83u},
        {0x00128EE4u, 0x00128ED4u, 0x0010A420u, 7u, 5u,  29u},
        {0x00128F44u, 0x00128F34u, 0x0010A408u, 7u, 19u, 83u},
        {0x00128F60u, 0x00128F50u, 0x0010A420u, 7u, 19u, 83u},
        {0x00128FC0u, 0x00128FB0u, 0x0010A408u, 7u, 5u,  34u},
        {0x00128FDCu, 0x00128FCCu, 0x0010A420u, 7u, 5u,  34u},
        {0x0012904Cu, 0x0012903Cu, 0x0010A408u, 7u, 5u,  40u},
        {0x00129068u, 0x00129058u, 0x0010A420u, 7u, 5u,  40u},
        {0x001290D8u, 0x001290C8u, 0x0010A408u, 7u, 18u, 83u},
        {0x001290F4u, 0x001290E4u, 0x0010A420u, 7u, 10u, 13u},
    };

    inline void applyHitReactionHookCommon(uint8_t *rdram, R5900Context *ctx,
                                           PS2Runtime *runtime,
                                           Ps3PremiumModGuestFn origFn,
                                           uint32_t expectedTarget) noexcept
    {
        auto &st = packState();
        if (ctx && st.enabled.load(std::memory_order_relaxed))
        {
            const uint32_t ra = GPR_U32(ctx, 31);
            const Ps3PremiumModHitReactionPatch *patch = ps3_premium_mod_find_hit_reaction_patch(ra);
            if (patch && patch->targetFn == expectedTarget)
            {
                SET_GPR_S32(ctx, patch->gprReg, static_cast<int32_t>(patch->modImm));
                st.hitReactionOverrides.fetch_add(1u, std::memory_order_relaxed);
            }
        }
        if (origFn)
        {
            origFn(rdram, ctx, runtime);
        }
    }

    bool tryOpenPackPath(PackState &st, const char *path) noexcept
    {
        if (!path || path[0] == '\0')
        {
            return false;
        }
        std::FILE *fp = std::fopen(path, "rb");
        if (!fp)
        {
            return false;
        }

        uint8_t hdr[kPackHeaderBytes];
        if (std::fread(hdr, 1u, kPackHeaderBytes, fp) != kPackHeaderBytes)
        {
            std::fclose(fp);
            return false;
        }
        if (std::memcmp(hdr, "GHMP", 4u) != 0)
        {
            godhand::ps3::ttyLog("[GH-MOD] Bad magic in %s", path);
            std::fclose(fp);
            return false;
        }
        const uint32_t version = readLe32(hdr + 4);
        const uint32_t entryCount = readLe32(hdr + 8);
        const uint64_t totalPayload = readLe64(hdr + 16);
        const uint32_t afsCount = readLe32(hdr + 24);
        if (version != kPackMagicVersion || entryCount == 0u || entryCount > 4096u)
        {
            godhand::ps3::ttyLog("[GH-MOD] Unsupported pack header in %s (ver=%u count=%u)",
                                 path, version, entryCount);
            std::fclose(fp);
            return false;
        }

        std::vector<uint8_t> rawTable(static_cast<size_t>(entryCount) * kPackEntryBytes);
        if (std::fread(rawTable.data(), 1u, rawTable.size(), fp) != rawTable.size())
        {
            godhand::ps3::ttyLog("[GH-MOD] Truncated entry table in %s", path);
            std::fclose(fp);
            return false;
        }

        std::vector<PackRangeEntry> parsed;
        parsed.reserve(entryCount);
        uint64_t prevEnd = 0u;
        for (uint32_t i = 0; i < entryCount; ++i)
        {
            const uint8_t *rec = rawTable.data() + static_cast<size_t>(i) * kPackEntryBytes;
            PackRangeEntry e;
            e.afsIndex    = readLe32(rec + 0);
            e.isoOffset   = static_cast<uint64_t>(readLe32(rec + 4)) |
                            (static_cast<uint64_t>(readLe32(rec + 8)) << 32);
            e.vanillaSize = readLe32(rec + 12);
            e.modSize     = readLe32(rec + 16);
            e.spanEnd     = e.isoOffset + static_cast<uint64_t>(std::max(e.modSize, e.vanillaSize));
            e.packOffset  = static_cast<uint64_t>(readLe32(rec + 20)) |
                            (static_cast<uint64_t>(readLe32(rec + 24)) << 32);
            e.crc32       = readLe32(rec + 28);
            if (i > 0u && e.isoOffset < prevEnd)
            {
                godhand::ps3::ttyLog("[GH-MOD] Unsorted/overlapping entry %u in %s", i, path);
                std::fclose(fp);
                return false;
            }
            // Suppress modded cutscene head overrides (AFS 78 = el01.dat, AFS 82 = el06.dat)
            // which replace Gene's 33-bone cutscene head with Azel's 41-bone head for ALL
            // characters (breaking CustomP1's 33-bone head swap and forcing Azel's head onto
            // Tiger Joe / Demon / etc.). Retail el01.dat and el06.dat have the exact same
            // 149-sector span (304,608 B vs 303,105 B), so reverting their TOC sizes to
            // vanillaSize preserves ADXF sector alignment 100%.
            if (e.afsIndex == 78u || e.afsIndex == 82u)
            {
                prevEnd = e.isoOffset + static_cast<uint64_t>(e.modSize);
                continue;
            }
            prevEnd = e.isoOffset + static_cast<uint64_t>(e.modSize);
            parsed.push_back(e);
        }

        // Extend each entry's effective overlay span to cover sector-aligned trailing padding
        // (up to the next entry's isoOffset) so stale vanilla trailing bytes never leak when
        // modSize < vanillaSize or modSize is not 2048-byte aligned.
        for (size_t i = 0u; i < parsed.size(); ++i)
        {
            const uint64_t maxBytes   = static_cast<uint64_t>(std::max(parsed[i].modSize, parsed[i].vanillaSize));
            const uint64_t alignedEnd = parsed[i].isoOffset + ((maxBytes + 2047u) & ~uint64_t(2047u));
            if (i + 1u < parsed.size())
            {
                parsed[i].spanEnd = std::min(parsed[i + 1u].isoOffset, alignedEnd);
            }
            else
            {
                parsed[i].spanEnd = alignedEnd;
            }
            // Guarantee spanEnd always covers at least the entry's own modSize
            const uint64_t modEnd = parsed[i].isoOffset + static_cast<uint64_t>(parsed[i].modSize);
            if (parsed[i].spanEnd < modEnd)
            {
                parsed[i].spanEnd = modEnd;
            }
        }

        if (st.file)
        {
            std::fclose(st.file);
        }
        st.file = fp;
        st.entries = std::move(parsed);
        st.loggedRanges = 0u;
        st.logicalAfsCount = afsCount;
        st.totalPayloadBytes = totalPayload;
        st.loaded.store(true, std::memory_order_release);
        st.enabled.store(true, std::memory_order_release);

        godhand::ps3::ttyLog("[GH-MOD] Mounted %s (%u ranges, %u AFS files, %.2f MiB payload)",
                             path, entryCount, afsCount,
                             static_cast<double>(totalPayload) / (1024.0 * 1024.0));
        return true;
    }
} // namespace

extern "C" {

uint8_t ps3_premium_mod_init(const char *explicitPackPath) noexcept
{
    auto &st = packState();
    std::lock_guard<std::mutex> lock(st.mutex);

    if (explicitPackPath && explicitPackPath[0] != '\0')
    {
        if (tryOpenPackPath(st, explicitPackPath))
        {
            return 1u;
        }
    }

    static const char *const kDefaultCandidates[] = {
        "/dev_hdd0/game/GHPORT001/USRDIR/mods/gh_premium_afs.pack",
        "/app_home/mods/gh_premium_afs.pack",
        "/dev_usb000/gh_premium_afs.pack",
    };

    for (const char *candidate : kDefaultCandidates)
    {
        if (tryOpenPackPath(st, candidate))
        {
            return 1u;
        }
    }

    st.loaded.store(false, std::memory_order_release);
    st.enabled.store(false, std::memory_order_release);
    godhand::ps3::ttyLog("[GH-MOD] gh_premium_afs.pack not found; running retail vanilla.");
    return 0u;
}

void ps3_premium_mod_shutdown(void) noexcept
{
    auto &st = packState();
    std::lock_guard<std::mutex> lock(st.mutex);
    st.enabled.store(false, std::memory_order_release);
    st.loaded.store(false, std::memory_order_release);
    if (st.file)
    {
        std::fclose(st.file);
        st.file = nullptr;
    }
    st.entries.clear();
}

uint8_t ps3_premium_mod_is_enabled(void) noexcept
{
    const auto &st = packState();
    return (st.loaded.load(std::memory_order_acquire) &&
            st.enabled.load(std::memory_order_acquire))
               ? 1u
               : 0u;
}

void ps3_premium_mod_set_enabled(uint8_t enabled) noexcept
{
    auto &st = packState();
    if (!st.loaded.load(std::memory_order_acquire))
    {
        st.enabled.store(false, std::memory_order_release);
        return;
    }
    st.enabled.store(enabled != 0u, std::memory_order_release);
}

uint8_t ps3_premium_mod_overlay_iso_read(uint64_t isoOffset, void *dst, size_t len) noexcept
{
    auto &st = packState();
    if (!dst || len == 0u ||
        !st.loaded.load(std::memory_order_acquire) ||
        !st.enabled.load(std::memory_order_acquire))
    {
        return 0u;
    }

    const uint64_t readStart = isoOffset;
    const uint64_t readEnd   = isoOffset + static_cast<uint64_t>(len);

    std::lock_guard<std::mutex> lock(st.mutex);
    if (!st.file || st.entries.empty())
    {
        return 0u;
    }

    // Binary search for the first entry whose `spanEnd > readStart`.
    size_t lo = 0u;
    size_t hi = st.entries.size();
    while (lo < hi)
    {
        const size_t mid = lo + ((hi - lo) >> 1u);
        const auto &e = st.entries[mid];
        if (e.spanEnd <= readStart)
        {
            lo = mid + 1u;
        }
        else
        {
            hi = mid;
        }
    }

    uint8_t *outBytes = static_cast<uint8_t *>(dst);
    uint8_t overlaid = 0u;

    for (size_t idx = lo; idx < st.entries.size(); ++idx)
    {
        auto &e = st.entries[idx];
        if (e.isoOffset >= readEnd)
        {
            break;
        }
        const uint64_t ovStart = (readStart > e.isoOffset) ? readStart : e.isoOffset;
        const uint64_t ovEnd   = (readEnd < e.spanEnd) ? readEnd : e.spanEnd;
        if (ovStart >= ovEnd)
        {
            continue;
        }

        const uint64_t eModEnd = e.isoOffset + static_cast<uint64_t>(e.modSize);
        // 1) Copy modded payload bytes in [ovStart, min(ovEnd, eModEnd))
        if (ovStart < eModEnd)
        {
            const uint64_t copyEnd = (ovEnd < eModEnd) ? ovEnd : eModEnd;
            const size_t   copyLen = static_cast<size_t>(copyEnd - ovStart);
            const uint64_t srcOff  = e.packOffset + (ovStart - e.isoOffset);
            const size_t   dstOff  = static_cast<size_t>(ovStart - readStart);

            if (seekPack(st.file, srcOff) &&
                std::fread(outBytes + dstOff, 1u, copyLen, st.file) == copyLen)
            {
                // Revert _DATA.AFS TOC size fields for suppressed cutscene head entries
                // (AFS 78 = el01.dat, AFS 82 = el06.dat) back to retail vanillaSize (304,608 B)
                // so retail el01.dat/el06.dat reads cleanly with exact size & 149-sector alignment.
                if (e.afsIndex == 0xFFFFFFFFu)
                {
                    static constexpr struct { uint32_t idx; uint32_t vanillaSz; } kRevertedTocSizes[] = {
                        {78u, 304608u},
                        {82u, 304608u},
                    };
                    for (const auto &rv : kRevertedTocSizes)
                    {
                        const uint64_t fieldOff = e.isoOffset + 8u + static_cast<uint64_t>(rv.idx) * 8u + 4u;
                        for (uint64_t b = 0u; b < 4u; ++b)
                        {
                            const uint64_t absPos = fieldOff + b;
                            if (absPos >= ovStart && absPos < copyEnd)
                            {
                                outBytes[absPos - readStart] = static_cast<uint8_t>((rv.vanillaSz >> (b * 8u)) & 0xFFu);
                            }
                        }
                    }
                }
                overlaid = 1u;
                st.overlayHits.fetch_add(1u, std::memory_order_relaxed);
                st.overlayBytes.fetch_add(copyLen, std::memory_order_relaxed);
                // Log only the first copy per range so read-ahead chunks from
                // a single large asset cannot crowd out the other boot reads.
                if (st.loggedRanges < 6u && !e.logged)
                {
                    e.logged = true;
                    godhand::ps3::ttyLog("[GH-MOD] overlay #%u AFS=%d%s iso=0x%llX bytes=%lu",
                                         ++st.loggedRanges, static_cast<int32_t>(e.afsIndex),
                                         e.afsIndex == 0xFFFFFFFFu ? " (_DATA.AFS TOC)" : "",
                                         static_cast<unsigned long long>(ovStart), static_cast<unsigned long>(copyLen));
                }
            }
        }

        // 2) Zero-fill any trailing vanilla/padding overlap in [max(ovStart, eModEnd), ovEnd)
        if (ovEnd > eModEnd)
        {
            const uint64_t zeroStart = (ovStart > eModEnd) ? ovStart : eModEnd;
            const size_t   zeroLen   = static_cast<size_t>(ovEnd - zeroStart);
            const size_t   dstOff    = static_cast<size_t>(zeroStart - readStart);
            std::memset(outBytes + dstOff, 0, zeroLen);
            overlaid = 1u;
            st.overlayHits.fetch_add(1u, std::memory_order_relaxed);
            st.overlayBytes.fetch_add(zeroLen, std::memory_order_relaxed);
        }
    }

    return overlaid;
}

uint32_t ps3_premium_mod_apply_elf_data_patches(uint8_t *rdram) noexcept
{
    auto &st = packState();
    if (!rdram || !st.enabled.load(std::memory_order_acquire))
    {
        return 0u;
    }

    uint32_t applied = 0u;
    for (const auto &p : kElfDataPatches)
    {
        if (p.eeAddr < kRdramSize)
        {
            rdram[p.eeAddr] = p.modByte;
            ++applied;
        }
    }
    st.elfDataApplied.store(applied, std::memory_order_release);
    godhand::ps3::ttyLog("[GH-MOD] Applied %u / %u SLUS_215.03 .data technique damage patches.",
                         applied, static_cast<uint32_t>(sizeof(kElfDataPatches) / sizeof(kElfDataPatches[0])));
    return applied;
}

uint32_t ps3_premium_mod_revert_elf_data_patches(uint8_t *rdram) noexcept
{
    auto &st = packState();
    if (!rdram)
    {
        return 0u;
    }
    uint32_t reverted = 0u;
    for (const auto &p : kElfDataPatches)
    {
        if (p.eeAddr < kRdramSize)
        {
            rdram[p.eeAddr] = p.vanillaByte;
            ++reverted;
        }
    }
    st.elfDataApplied.store(0u, std::memory_order_release);
    return reverted;
}

const Ps3PremiumModHitReactionPatch *ps3_premium_mod_find_hit_reaction_patch(uint32_t returnAddress) noexcept
{
    constexpr size_t kCount = sizeof(kHitReactionPatches) / sizeof(kHitReactionPatches[0]);
    size_t lo = 0u;
    size_t hi = kCount;
    while (lo < hi)
    {
        const size_t mid = lo + ((hi - lo) >> 1u);
        const uint32_t cur = kHitReactionPatches[mid].returnAddress;
        if (cur < returnAddress)
        {
            lo = mid + 1u;
        }
        else if (cur > returnAddress)
        {
            hi = mid;
        }
        else
        {
            return &kHitReactionPatches[mid];
        }
    }
    return nullptr;
}

void ps3_premium_mod_hook_set_hit_reaction_a(uint8_t *rdram, R5900Context *ctx,
                                             PS2Runtime *runtime,
                                             Ps3PremiumModGuestFn origFn) noexcept
{
    applyHitReactionHookCommon(rdram, ctx, runtime, origFn, 0x0010A408u);
}

void ps3_premium_mod_hook_set_hit_reaction_b(uint8_t *rdram, R5900Context *ctx,
                                             PS2Runtime *runtime,
                                             Ps3PremiumModGuestFn origFn) noexcept
{
    applyHitReactionHookCommon(rdram, ctx, runtime, origFn, 0x0010A420u);
}

const Ps3PremiumModElfDataPatch *ps3_premium_mod_get_elf_data_table(size_t *outCount) noexcept
{
    if (outCount)
    {
        *outCount = sizeof(kElfDataPatches) / sizeof(kElfDataPatches[0]);
    }
    return kElfDataPatches;
}

const Ps3PremiumModHitReactionPatch *ps3_premium_mod_get_hit_reaction_table(size_t *outCount) noexcept
{
    if (outCount)
    {
        *outCount = sizeof(kHitReactionPatches) / sizeof(kHitReactionPatches[0]);
    }
    return kHitReactionPatches;
}

void ps3_premium_mod_get_stats(Ps3PremiumModStats *outStats) noexcept
{
    if (!outStats)
    {
        return;
    }
    auto &st = packState();
    std::lock_guard<std::mutex> lock(st.mutex);
    outStats->packLoaded            = st.loaded.load(std::memory_order_acquire);
    outStats->enabled               = st.enabled.load(std::memory_order_acquire);
    outStats->packRangeCount        = static_cast<uint32_t>(st.entries.size());
    outStats->logicalAfsCount       = st.logicalAfsCount;
    outStats->totalPayloadBytes     = st.totalPayloadBytes;
    outStats->overlayHitCount       = st.overlayHits.load(std::memory_order_relaxed);
    outStats->overlayBytesServed    = st.overlayBytes.load(std::memory_order_relaxed);
    outStats->elfDataPatchesApplied = st.elfDataApplied.load(std::memory_order_relaxed);
    outStats->hitReactionOverrides  = st.hitReactionOverrides.load(std::memory_order_relaxed);
}

} // extern "C"
