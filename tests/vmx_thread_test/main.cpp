// Native PS3 Cell PPU Verification Suite:
//   1. ps3_endian.h (all assertions from host endian_test.cpp on REAL big-endian Cell PPU)
//   2. sse2vmx.h (exhaustive 8/16/32/64-bit MMI, float, double, load/store, shuffle, blend, pack, CSR)
//   3. ps3_std_thread_shim.h (std::thread, std::mutex, std::recursive_mutex, std::timed_mutex,
//      std::lock_guard, std::unique_lock, std::scoped_lock, std::condition_variable,
//      std::condition_variable_any, std::call_once, std::this_thread)

#include "ps3_endian.h"
#include "sse2vmx.h"

// Verify standard headers & STL compile cleanly AFTER sse2vmx.h and -include ps3_std_thread_shim.h
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <sys/process.h>
#include <sys/tty.h>

SYS_PROCESS_PARAM(1001, 0x100000);

namespace
{

int g_checks = 0;
int g_failures = 0;

void logLine(const char *fmt, ...)
{
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    int n = std::vsnprintf(buf, sizeof(buf) - 2, fmt, ap);
    va_end(ap);
    if (n < 0)
        return;
    if (n >= static_cast<int>(sizeof(buf) - 2))
        n = static_cast<int>(sizeof(buf) - 2);
    buf[n++] = '\n';
    buf[n] = '\0';

    u32 written = 0;
    sysTtyWrite(0, buf, static_cast<u32>(n), &written);
}

void report_fail(const char *expr, int line)
{
    logLine("[VMX-THREAD-TEST] FAIL [line %d]: %s", line, expr);
    ++g_failures;
}

#define CHECK(cond)                       \
    do                                    \
    {                                     \
        ++g_checks;                       \
        if (!(cond))                      \
            report_fail(#cond, __LINE__); \
    } while (0)

#define CHECK_EQ(a, b)                            \
    do                                            \
    {                                             \
        ++g_checks;                               \
        if (!((a) == (b)))                        \
            report_fail(#a " == " #b, __LINE__);  \
    } while (0)

// =============================================================================
// PART 1: ps3_endian.h Full Suite on Real Big-Endian Cell PPU
// =============================================================================

void test_endian_mode_and_bswap()
{
    static_assert(PS3_NATIVE_BIG_ENDIAN == 1, "Cell PPU must be native Big-Endian");
    static_assert(PS3_HOST_IS_BIG_ENDIAN == 1, "Cell PPU host must be Big-Endian");
    static_assert(PS3_SIMULATE_BIG_ENDIAN == 0, "Must not be simulated BE on real PPU");
    static_assert(PS3_HAS_ALTIVEC == 1, "Cell PPU must enable AltiVec fast paths");

    static_assert(ps3::bswap16_const(0x1234u) == 0x3412u, "bswap16_const");
    static_assert(ps3::bswap32_const(0x12345678u) == 0x78563412u, "bswap32_const");
    static_assert(ps3::bswap64_const(0x0123456789ABCDEFull) == 0xEFCDAB8967452301ull, "bswap64_const");

    CHECK_EQ(ps3::bswap16(0xABCDu), 0xCDABu);
    CHECK_EQ(ps3::bswap32(0xDEADBEEFu), 0xEFBEADDEu);
    CHECK_EQ(ps3::bswap64(0x0123456789ABCDEFull), 0xEFCDAB8967452301ull);

    const float f = 1.0f;
    CHECK_EQ(ps3::f32_to_bits(ps3::bswap_f32(f)), 0x0000803Fu);
    CHECK_EQ(ps3::f32_to_bits(ps3::bswap_f32(ps3::bswap_f32(f))), 0x3F800000u);

    const double d = -3.5;
    CHECK_EQ(ps3::f64_to_bits(ps3::bswap_f64(ps3::bswap_f64(d))), ps3::f64_to_bits(d));

    CHECK_EQ(ps3::le16_to_host(ps3::host_to_le16(0xBEEFu)), 0xBEEFu);
    CHECK_EQ(ps3::le32_to_host(ps3::host_to_le32(0xCAFEBABEu)), 0xCAFEBABEu);
    CHECK_EQ(ps3::le64_to_host(ps3::host_to_le64(0x1122334455667788ull)), 0x1122334455667788ull);
}

void test_endian_scalars_aligned_and_unaligned()
{
    alignas(16) uint8_t buf[64];
    const uint8_t ref_bytes[16] = {
        0x78, 0x56, 0x34, 0x12,
        0xEF, 0xCD, 0xAB, 0x89,
        0x00, 0x00, 0x80, 0x3F, // 1.0f
        0x00, 0x00, 0x20, 0xC0  // -2.5f
    };

    for (unsigned off = 0; off < 16u; ++off)
    {
        std::memset(buf, 0xA5, sizeof(buf));
        std::memcpy(buf + off, ref_bytes, sizeof(ref_bytes));

        CHECK_EQ(ps3::le_load_u8(buf + off), 0x78u);
        CHECK_EQ(ps3::le_load_s8(buf + off + 4), static_cast<int8_t>(0xEF));
        CHECK_EQ(ps3::le_load_u16(buf + off), 0x5678u);
        CHECK_EQ(ps3::le_load_s16(buf + off + 4), static_cast<int16_t>(0xCDEF));
        CHECK_EQ(ps3::le_load_u32(buf + off), 0x12345678u);
        CHECK_EQ(ps3::le_load_s32(buf + off + 4), static_cast<int32_t>(0x89ABCDEFu));
        CHECK_EQ(ps3::le_load_u64(buf + off), 0x89ABCDEF12345678ull);
        CHECK_EQ(ps3::le_load_s64(buf + off), static_cast<int64_t>(0x89ABCDEF12345678ull));
        CHECK_EQ(ps3::f32_to_bits(ps3::le_load_f32(buf + off + 8)), 0x3F800000u);
        CHECK_EQ(ps3::f32_to_bits(ps3::le_load_f32(buf + off + 12)), 0xC0200000u);

        if ((off & 1u) == 0u)
        {
            CHECK_EQ(ps3::le_load_u16_aligned(buf + off), 0x5678u);
            CHECK_EQ(ps3::le_load_s16_aligned(buf + off + 4), static_cast<int16_t>(0xCDEF));
        }
        if ((off & 3u) == 0u)
        {
            CHECK_EQ(ps3::le_load_u32_aligned(buf + off), 0x12345678u);
            CHECK_EQ(ps3::le_load_s32_aligned(buf + off + 4), static_cast<int32_t>(0x89ABCDEFu));
            CHECK_EQ(ps3::f32_to_bits(ps3::le_load_f32_aligned(buf + off + 8)), 0x3F800000u);
        }
        if ((off & 7u) == 0u)
        {
            CHECK_EQ(ps3::le_load_u64_aligned(buf + off), 0x89ABCDEF12345678ull);
            CHECK_EQ(ps3::le_load_s64_aligned(buf + off), static_cast<int64_t>(0x89ABCDEF12345678ull));
        }

        std::memset(buf, 0x5A, sizeof(buf));
        ps3::le_store_u16(buf + off + 1, 0xBEEFu);
        CHECK_EQ(buf[off + 0], 0x5Au);
        CHECK_EQ(buf[off + 1], 0xEFu);
        CHECK_EQ(buf[off + 2], 0xBEu);
        CHECK_EQ(buf[off + 3], 0x5Au);
        CHECK_EQ(ps3::le_load_u16(buf + off + 1), 0xBEEFu);

        std::memset(buf, 0x5A, sizeof(buf));
        ps3::le_store_u32(buf + off + 1, 0x13579BDFu);
        CHECK_EQ(buf[off + 0], 0x5Au);
        CHECK_EQ(buf[off + 1], 0xDFu);
        CHECK_EQ(buf[off + 2], 0x9Bu);
        CHECK_EQ(buf[off + 3], 0x57u);
        CHECK_EQ(buf[off + 4], 0x13u);
        CHECK_EQ(buf[off + 5], 0x5Au);
        CHECK_EQ(ps3::le_load_u32(buf + off + 1), 0x13579BDFu);

        std::memset(buf, 0x5A, sizeof(buf));
        ps3::le_store_u64(buf + off + 1, 0xFEDCBA9876543210ull);
        CHECK_EQ(buf[off + 0], 0x5Au);
        CHECK_EQ(buf[off + 1], 0x10u);
        CHECK_EQ(buf[off + 8], 0xFEu);
        CHECK_EQ(buf[off + 9], 0x5Au);
        CHECK_EQ(ps3::le_load_u64(buf + off + 1), 0xFEDCBA9876543210ull);

        std::memset(buf, 0x5A, sizeof(buf));
        const uint32_t special_f32[] = {0x00000000u, 0x80000000u, 0x3F800000u, 0xBF800000u, 0x7FC12345u, 0x00000001u};
        for (uint32_t bits : special_f32)
        {
            ps3::le_store_f32(buf + off + 1, ps3::bits_to_f32(bits));
            CHECK_EQ(ps3::f32_to_bits(ps3::le_load_f32(buf + off + 1)), bits);
        }

        std::memset(buf, 0x5A, sizeof(buf));
        const uint64_t dbl_bits = 0xC00921FB54442D18ull;
        ps3::le_store_f64(buf + off + 1, ps3::bits_to_f64(dbl_bits));
        CHECK_EQ(buf[off + 0], 0x5Au);
        CHECK_EQ(buf[off + 1], 0x18u);
        CHECK_EQ(buf[off + 8], 0xC0u);
        CHECK_EQ(buf[off + 9], 0x5Au);
        CHECK_EQ(ps3::f64_to_bits(ps3::le_load_f64(buf + off + 1)), dbl_bits);
    }

    alignas(16) uint8_t aligned_buf[32];
    std::memset(aligned_buf, 0, sizeof(aligned_buf));
    ps3::le_store_s8(aligned_buf + 0, -42);
    CHECK_EQ(ps3::le_load_s8(aligned_buf + 0), -42);
    ps3::le_store_s16_aligned(aligned_buf + 2, -12345);
    CHECK_EQ(ps3::le_load_s16_aligned(aligned_buf + 2), -12345);
    ps3::le_store_s32_aligned(aligned_buf + 4, -987654321);
    CHECK_EQ(ps3::le_load_s32_aligned(aligned_buf + 4), -987654321);
    ps3::le_store_s64_aligned(aligned_buf + 8, -0x123456789ABCDEF0ll);
    CHECK_EQ(ps3::le_load_s64_aligned(aligned_buf + 8), -0x123456789ABCDEF0ll);
    ps3::le_store_f32_aligned(aligned_buf + 16, 42.125f);
    CHECK_EQ(ps3::f32_to_bits(ps3::le_load_f32_aligned(aligned_buf + 16)), ps3::f32_to_bits(42.125f));
    ps3::le_store_f64_aligned(aligned_buf + 24, 12345.6789);
    CHECK_EQ(ps3::f64_to_bits(ps3::le_load_f64_aligned(aligned_buf + 24)), ps3::f64_to_bits(12345.6789));
}

void test_endian_mmio_qwc_mips_tags()
{
    alignas(16) volatile uint8_t reg8 = 0;
    alignas(16) volatile uint16_t reg16 = 0;
    alignas(16) volatile uint32_t reg32 = 0;
    alignas(16) volatile uint64_t reg64 = 0;

    ps3::le_mmio_store_u8(&reg8, 0xABu);
    ps3::io_barrier();
    CHECK_EQ(ps3::le_mmio_load_u8(&reg8), 0xABu);

    ps3::le_mmio_store_u16(&reg16, 0x1234u);
    ps3::io_barrier();
    CHECK_EQ(ps3::le_mmio_load_u16(&reg16), 0x1234u);

    ps3::le_mmio_store_u32(&reg32, 0x89ABCDEFu);
    ps3::io_barrier();
    CHECK_EQ(ps3::le_mmio_load_u32(&reg32), 0x89ABCDEFu);

    ps3::le_mmio_store_u64(&reg64, 0x0123456789ABCDEFull);
    ps3::io_barrier();
    CHECK_EQ(ps3::le_mmio_load_u64(&reg64), 0x0123456789ABCDEFull);

    // 128-bit AltiVec Qword128 / V4F32 / V4U32 across all 16 byte offsets
    const uint8_t raw_vec[16] = {
        0x00, 0x00, 0x80, 0x3F,
        0x00, 0x00, 0x20, 0xC0,
        0x00, 0x00, 0x50, 0x40,
        0x00, 0x00, 0x00, 0xBE
    };
    const uint64_t expected_lo = 0xC02000003F800000ull;
    const uint64_t expected_hi = 0xBE00000040500000ull;

    alignas(16) uint8_t buf[64];
    for (unsigned off = 0; off < 16u; ++off)
    {
        std::memset(buf, 0xEE, sizeof(buf));
        std::memcpy(buf + off, raw_vec, 16u);

        const ps3::Qword128 q = ps3::le_load_qwc128(buf + off);
        CHECK_EQ(q.lo, expected_lo);
        CHECK_EQ(q.hi, expected_hi);
        CHECK_EQ(q.u32(0), 0x3F800000u);
        CHECK_EQ(q.u32(1), 0xC0200000u);
        CHECK_EQ(q.u32(2), 0x40500000u);
        CHECK_EQ(q.u32(3), 0xBE000000u);
        CHECK_EQ(q.u16(1), 0x3F80u);
        CHECK_EQ(q.u8(3), 0x3Fu);
        CHECK_EQ(q.u8(15), 0xBEu);

        const ps3::V4F32 vf = ps3::le_load_v4f32(buf + off);
        CHECK_EQ(ps3::f32_to_bits(vf.x()), 0x3F800000u);
        CHECK_EQ(ps3::f32_to_bits(vf.y()), 0xC0200000u);
        CHECK_EQ(ps3::f32_to_bits(vf.z()), 0x40500000u);
        CHECK_EQ(ps3::f32_to_bits(vf.w()), 0xBE000000u);
        CHECK(vf.to_qwc128() == q);

        const ps3::V4U32 vu = ps3::le_load_v4u32(buf + off);
        CHECK(vu.to_qwc128() == q);

        std::memset(buf, 0xCC, sizeof(buf));
        ps3::le_store_qwc128(buf + 16u + off, q);
        CHECK_EQ(buf[16u + off - 1u], 0xCCu);
        CHECK_EQ(buf[16u + off + 16u], 0xCCu);
        CHECK_EQ(std::memcmp(buf + 16u + off, raw_vec, 16u), 0);

        std::memset(buf, 0xDD, sizeof(buf));
        ps3::le_store_v4f32(buf + 16u + off, vf);
        CHECK_EQ(std::memcmp(buf + 16u + off, raw_vec, 16u), 0);
    }

    // MIPS unaligned LWL/LWR/SWL/SWR + LDL/LDR/SDL/SDR
    alignas(16) uint8_t mem[48];
    for (uint8_t i = 0; i < 48u; ++i)
        mem[i] = static_cast<uint8_t>(0x10u + i);
    mem[3] = 0x83u;
    mem[7] = 0x97u;
    for (uint32_t addr = 0; addr < 20u; ++addr)
    {
        const uint64_t expected64 =
            static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(ps3::le_load_u32(mem + addr))));
        uint64_t rt = 0xCAFEBABEDEADBEEFull;
        rt = ps3::mips_lwl(mem, addr + 3u, rt);
        rt = ps3::mips_lwr(mem, addr, rt);
        CHECK_EQ(rt, expected64);

        const uint64_t exp_dw = ps3::le_load_u64(mem + addr);
        uint64_t rd = 0xF0E1D2C3B4A59687ull;
        rd = ps3::mips_ldl(mem, addr + 7u, rd);
        rd = ps3::mips_ldr(mem, addr, rd);
        CHECK_EQ(rd, exp_dw);
    }
    for (uint32_t addr = 1; addr < 20u; ++addr)
    {
        alignas(16) uint8_t dst[48];
        std::memset(dst, 0xAA, sizeof(dst));
        ps3::mips_swl(dst, addr + 3u, 0xDEADBEEFu);
        ps3::mips_swr(dst, addr, 0xDEADBEEFu);
        CHECK_EQ(ps3::le_load_u32(dst + addr), 0xDEADBEEFu);
        CHECK_EQ(dst[addr - 1u], 0xAAu);
        CHECK_EQ(dst[addr + 4u], 0xAAu);

        std::memset(dst, 0x55, sizeof(dst));
        ps3::mips_sdl(dst, addr + 7u, 0x0123456789ABCDEFull);
        ps3::mips_sdr(dst, addr, 0x0123456789ABCDEFull);
        CHECK_EQ(ps3::le_load_u64(dst + addr), 0x0123456789ABCDEFull);
        CHECK_EQ(dst[addr - 1u], 0x55u);
        CHECK_EQ(dst[addr + 8u], 0x55u);
    }

    // DMAtag, VIFcode, GIFtag
    const uint8_t raw_dma[16] = {
        0x23, 0x01, 0x00, 0xBC, 0x50, 0x34, 0x12, 0x80,
        0x04, 0x04, 0x00, 0x01, 0x10, 0x80, 0x04, 0x6C
    };
    const ps3::Ps2DmaTag dma = ps3::decode_dma_tag(raw_dma);
    CHECK_EQ(dma.qwc, 0x0123u);
    CHECK_EQ(dma.id, static_cast<uint8_t>(ps3::PS2_DMATAG_REF));
    CHECK(dma.irq);
    CHECK_EQ(dma.addr, 0x00123450u);
    CHECK(dma.spr);

    const uint8_t raw_vif[4] = {0x55, 0xC1, 0x00, 0xF9};
    const ps3::Ps2VifCode vif = ps3::decode_vif_code(raw_vif);
    CHECK(vif.irq);
    CHECK(vif.is_unpack());
    CHECK_EQ(vif.num_effective(), 256u);
    CHECK_EQ(vif.unpack_components(), 3u);
    CHECK_EQ(vif.unpack_addr(), 0x155u);

    const uint8_t raw_gif[16] = {
        0x0A, 0x80, 0x00, 0x00, 0x00, 0xC0, 0xAD, 0x30,
        0x12, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
    };
    const ps3::Ps2GifTag gif = ps3::decode_gif_tag(raw_gif);
    CHECK_EQ(gif.nloop, 10u);
    CHECK(gif.eop);
    CHECK(gif.pre);
    CHECK_EQ(gif.prim, 0x15Bu);
    CHECK_EQ(gif.reg(0), 0x2u);
    CHECK_EQ(gif.reg(1), 0x1u);
    CHECK_EQ(gif.reg(2), 0x5u);
    CHECK_EQ(gif.payload_qwords(), 30ull);
}

// =============================================================================
// PART 2: sse2vmx.h Exhaustive Verification Suite
// =============================================================================

void test_sse_subword_and_64bit_invariants()
{
    // Verify STL vector & bool remain completely intact after altivec.h
    std::vector<bool> flags = {true, false, true};
    CHECK_EQ(flags.size(), 3u);
    CHECK(flags[0] && !flags[1] && flags[2]);

    // Canonical 128-bit pattern:
    //   w0 = 0x03020100, w1 = 0x07060504, w2 = 0x0B0A0908, w3 = 0x0F0E0D0C
    //   logical byte b (0..15) == b
    //   logical half h (0..7)  == (2h+1)<<8 | (2h)
    //   logical dword 0 == 0x0706050403020100, dword 1 == 0x0F0E0D0C0B0A0908
    const __m128i v32 = _mm_set_epi32(0x0F0E0D0C, 0x0B0A0908, 0x07060504, 0x03020100);
    const __m128i v32r = _mm_setr_epi32(0x03020100, 0x07060504, 0x0B0A0908, 0x0F0E0D0C);
    const __m128i v16 = _mm_set_epi16(0x0F0E, 0x0D0C, 0x0B0A, 0x0908, 0x0706, 0x0504, 0x0302, 0x0100);
    const __m128i v8  = _mm_set_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    const __m128i v8r = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m128i v64 = _mm_set_epi64x(0x0F0E0D0C0B0A0908ll, 0x0706050403020100ll);

    // Every constructor MUST produce the exact same bit pattern!
    CHECK_EQ(_mm_movemask_epi8(_mm_cmpeq_epi8(v32, v32r)), 0xFFFF);
    CHECK_EQ(_mm_movemask_epi8(_mm_cmpeq_epi8(v32, v16)),  0xFFFF);
    CHECK_EQ(_mm_movemask_epi8(_mm_cmpeq_epi8(v32, v8)),   0xFFFF);
    CHECK_EQ(_mm_movemask_epi8(_mm_cmpeq_epi8(v32, v8r)),  0xFFFF);
    CHECK_EQ(_mm_movemask_epi8(_mm_cmpeq_epi8(v32, v64)),  0xFFFF);

    // Extract across all 4 granularities
    for (int i = 0; i < 16; ++i)
        CHECK_EQ(_mm_extract_epi8(v32, i), i);
    for (int h = 0; h < 8; ++h)
        CHECK_EQ(_mm_extract_epi16(v32, h), ((2 * h + 1) << 8) | (2 * h));
    CHECK_EQ(static_cast<uint32_t>(_mm_extract_epi32(v32, 0)), 0x03020100u);
    CHECK_EQ(static_cast<uint32_t>(_mm_extract_epi32(v32, 1)), 0x07060504u);
    CHECK_EQ(static_cast<uint32_t>(_mm_extract_epi32(v32, 2)), 0x0B0A0908u);
    CHECK_EQ(static_cast<uint32_t>(_mm_extract_epi32(v32, 3)), 0x0F0E0D0Cu);
    CHECK_EQ(static_cast<uint64_t>(_mm_cvtsi128_si64(v32)), 0x0706050403020100ull);
    CHECK_EQ(static_cast<uint64_t>(_mm_extract_epi64(v32, 0)), 0x0706050403020100ull);
    CHECK_EQ(static_cast<uint64_t>(_mm_extract_epi64(v32, 1)), 0x0F0E0D0C0B0A0908ull);

    // Insert across all 4 granularities
    __m128i m = _mm_insert_epi8(v32, 0xAB, 5);
    CHECK_EQ(_mm_extract_epi8(m, 5), 0xAB);
    CHECK_EQ(static_cast<uint32_t>(_mm_extract_epi32(m, 1)), 0x0706AB04u);

    m = _mm_insert_epi16(v32, 0xCAFE, 2);
    CHECK_EQ(_mm_extract_epi16(m, 2), 0xCAFE);
    CHECK_EQ(static_cast<uint32_t>(_mm_extract_epi32(m, 1)), 0x0706CAFEu);

    m = _mm_insert_epi32(v32, static_cast<int>(0xDEADBEEFu), 2);
    CHECK_EQ(static_cast<uint32_t>(_mm_extract_epi32(m, 2)), 0xDEADBEEFu);

    m = _mm_insert_epi64(v32, 0x1122334455667788ll, 1);
    CHECK_EQ(static_cast<uint64_t>(_mm_extract_epi64(m, 0)), 0x0706050403020100ull);
    CHECK_EQ(static_cast<uint64_t>(_mm_extract_epi64(m, 1)), 0x1122334455667788ull);

    // _mm_movemask_epi8 bit-by-bit probe for all 16 logical bytes
    for (int b = 0; b < 16; ++b)
    {
        __m128i probe = _mm_insert_epi8(_mm_setzero_si128(), 0x80, b);
        CHECK_EQ(_mm_movemask_epi8(probe), 1 << b);
    }
}

void test_sse_load_store_unaligned()
{
    alignas(16) uint8_t buf[64];
    const __m128i src_i = _mm_set_epi32(0x44444444, 0x33333333, 0x22222222, 0x11111111);
    const __m128 src_f = _mm_setr_ps(1.25f, -2.5f, 3.75f, -4.5f);

    for (unsigned off = 0; off < 16u; ++off)
    {
        std::memset(buf, 0xA5, sizeof(buf));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(buf + 16u + off), src_i);
        CHECK_EQ(buf[16u + off - 1u], 0xA5u);
        CHECK_EQ(buf[16u + off + 16u], 0xA5u);
        const __m128i ld_i = _mm_loadu_si128(reinterpret_cast<const __m128i *>(buf + 16u + off));
        CHECK_EQ(_mm_movemask_epi8(_mm_cmpeq_epi32(ld_i, src_i)), 0xFFFF);

        std::memset(buf, 0x5A, sizeof(buf));
        _mm_storeu_ps(reinterpret_cast<float *>(buf + 16u + off), src_f);
        CHECK_EQ(buf[16u + off - 1u], 0x5Au);
        CHECK_EQ(buf[16u + off + 16u], 0x5Au);
        const __m128 ld_f = _mm_loadu_ps(reinterpret_cast<const float *>(buf + 16u + off));
        CHECK_EQ(_mm_movemask_ps(_mm_cmpeq_ps(ld_f, src_f)), 0xF);
    }
}

void test_sse_float_and_double_ops()
{
    const __m128 a = _mm_setr_ps(1.0f, -2.0f, 3.5f, -4.25f);
    const __m128 b = _mm_setr_ps(10.0f, 20.0f, -5.5f, 0.25f);

    alignas(16) float out[4];
    _mm_store_ps(out, _mm_add_ps(a, b));
    CHECK_EQ(out[0], 11.0f); CHECK_EQ(out[1], 18.0f); CHECK_EQ(out[2], -2.0f); CHECK_EQ(out[3], -4.0f);

    _mm_store_ps(out, _mm_sub_ps(a, b));
    CHECK_EQ(out[0], -9.0f); CHECK_EQ(out[1], -22.0f); CHECK_EQ(out[2], 9.0f); CHECK_EQ(out[3], -4.5f);

    _mm_store_ps(out, _mm_mul_ps(a, b));
    CHECK_EQ(out[0], 10.0f); CHECK_EQ(out[1], -40.0f); CHECK_EQ(out[2], -19.25f); CHECK_EQ(out[3], -1.0625f);

    _mm_store_ps(out, _mm_div_ps(_mm_setr_ps(10.0f, -9.0f, 7.0f, 1.0f), _mm_setr_ps(2.0f, 3.0f, 2.0f, 4.0f)));
    CHECK_EQ(out[0], 5.0f); CHECK_EQ(out[1], -3.0f); CHECK_EQ(out[2], 3.5f); CHECK_EQ(out[3], 0.25f);

    CHECK_EQ(_mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(9.0f))), 3.0f);
    CHECK_EQ(_mm_cvtss_f32(_mm_div_ss(_mm_set_ss(15.0f), _mm_set_ss(3.0f))), 5.0f);

    // _mm_min_ps / _mm_max_ps (including NaN SSE semantics: returns second operand!)
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const __m128 mn = _mm_min_ps(_mm_setr_ps(1.0f, 5.0f, qnan, -0.0f), _mm_setr_ps(2.0f, 3.0f, 7.0f, 0.0f));
    _mm_store_ps(out, mn);
    CHECK_EQ(out[0], 1.0f);
    CHECK_EQ(out[1], 3.0f);
    CHECK_EQ(out[2], 7.0f);
    CHECK_EQ(ps3::f32_to_bits(out[3]), 0x00000000u); // SSE min(-0.0, +0.0) returns second operand (+0.0)

    const __m128 mx = _mm_max_ps(_mm_setr_ps(1.0f, 5.0f, qnan, -1.0f), _mm_setr_ps(2.0f, 3.0f, 7.0f, -2.0f));
    _mm_store_ps(out, mx);
    CHECK_EQ(out[0], 2.0f); CHECK_EQ(out[1], 5.0f); CHECK_EQ(out[2], 7.0f); CHECK_EQ(out[3], -1.0f);

    // _mm_shuffle_ps (970 calls in generated code!)
    const __m128 sh = _mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 2, 0));
    _mm_store_ps(out, sh);
    CHECK_EQ(out[0], 1.0f); CHECK_EQ(out[1], 3.5f); CHECK_EQ(out[2], 20.0f); CHECK_EQ(out[3], 0.25f);

    // _mm_blendv_ps with non-all-ones masks (ONLY bit 31 matters!)
    const __m128 mask = _mm_castsi128_ps(_mm_set_epi32(static_cast<int>(0x80000000u), 0x7FFFFFFF,
                                                       static_cast<int>(0x80000001u), 0x00000000));
    _mm_store_ps(out, _mm_blendv_ps(a, b, mask));
    CHECK_EQ(out[0], 1.0f);   // mask[0] bit31=0 -> a[0]
    CHECK_EQ(out[1], 20.0f);  // mask[1] bit31=1 -> b[1]
    CHECK_EQ(out[2], 3.5f);   // mask[2] bit31=0 -> a[2]
    CHECK_EQ(out[3], 0.25f);  // mask[3] bit31=1 -> b[3]

    // Comparisons & movemask_ps (including _mm_cmpnlt_ps on NaN!)
    CHECK_EQ(_mm_movemask_ps(a), 0b1010); // lanes 1 (-2.0) and 3 (-4.25) negative
    CHECK_EQ(_mm_movemask_ps(_mm_cmplt_ps(a, b)), 0b1011);
    CHECK_EQ(_mm_movemask_ps(_mm_cmpnlt_ps(_mm_setr_ps(1.0f, 5.0f, qnan, 2.0f), _mm_setr_ps(2.0f, 3.0f, 1.0f, 2.0f))), 0b1110);
    CHECK_EQ(static_cast<uint32_t>(_mm_extract_ps(a, 3)), ps3::f32_to_bits(-4.25f));

    // _mm_cvttps_epi32 (truncation + out-of-range/NaN -> 0x80000000) & _mm_cvtepi32_ps
    const __m128i cvt = _mm_cvttps_epi32(_mm_setr_ps(3.9f, -7.8f, 3.0e9f, qnan));
    CHECK_EQ(_mm_extract_epi32(cvt, 0), 3);
    CHECK_EQ(_mm_extract_epi32(cvt, 1), -7);
    CHECK_EQ(static_cast<uint32_t>(_mm_extract_epi32(cvt, 2)), 0x80000000u);
    CHECK_EQ(static_cast<uint32_t>(_mm_extract_epi32(cvt, 3)), 0x80000000u);

    _mm_store_ps(out, _mm_cvtepi32_ps(_mm_setr_epi32(-100, 0, 42, 65535)));
    CHECK_EQ(out[0], -100.0f); CHECK_EQ(out[1], 0.0f); CHECK_EQ(out[2], 42.0f); CHECK_EQ(out[3], 65535.0f);

    // Double ops & ps2_vu1_impl.inl exact sign/abs/move_sd patterns!
    const __m128d dLo = _mm_cvtps_pd(a);                 // { 1.0, -2.0 }
    const __m128d dHi = _mm_cvtps_pd(_mm_movehl_ps(a, a)); // { 3.5, -4.25 }
    const __m128d absMask = _mm_castsi128_pd(_mm_set1_epi64x(0x7FFFFFFFFFFFFFFFll));
    const __m128d absLo = _mm_and_pd(dLo, absMask);
    CHECK_EQ(absLo.d[0], 1.0);
    CHECK_EQ(absLo.d[1], 2.0);
    CHECK_EQ(_mm_movemask_pd(dLo), 0b10);
    CHECK_EQ(_mm_movemask_pd(dHi), 0b10);

    // Exact ps2_vu1_impl.inl line 3325 sign extraction via _mm_castpd_ps + _MM_SHUFFLE(3,1,3,1)!
    const __m128 signF = _mm_and_ps(
        _mm_shuffle_ps(_mm_castpd_ps(dLo), _mm_castpd_ps(dHi), _MM_SHUFFLE(3, 1, 3, 1)),
        _mm_set1_ps(-0.0f));
    CHECK_EQ(_mm_movemask_ps(signF), 0b1010);

    // Exact ps2_runtime_macros.h Ps2SetGprLow64 via _mm_move_sd!
    const __m128i origGpr = _mm_set_epi64x(0xAABBCCDDEEFF0011ll, 0x1122334455667788ll);
    const __m128i newLow  = _mm_set_epi64x(0x9999999999999999ll, 0x00000000DEADBEEFll);
    const __m128i merged  = _mm_castpd_si128(_mm_move_sd(_mm_castsi128_pd(origGpr), _mm_castsi128_pd(newLow)));
    CHECK_EQ(static_cast<uint64_t>(_mm_extract_epi64(merged, 0)), 0x00000000DEADBEEFull);
    CHECK_EQ(static_cast<uint64_t>(_mm_extract_epi64(merged, 1)), 0xAABBCCDDEEFF0011ull);
}

void test_sse_mmi_integer_ops()
{
    // 1. Saturating 16-bit add/sub (_mm_adds_epi16 = 384 calls in generated code!)
    const __m128i s16a = _mm_setr_epi16(30000, -30000, 100, -100, 32767, -32768, 0, 1234);
    const __m128i s16b = _mm_setr_epi16(10000, -10000, -50, 200, 1, -1, -1234, -1234);
    const __m128i add16 = _mm_adds_epi16(s16a, s16b);
    CHECK_EQ(static_cast<int16_t>(_mm_extract_epi16(add16, 0)), 32767);
    CHECK_EQ(static_cast<int16_t>(_mm_extract_epi16(add16, 1)), -32768);
    CHECK_EQ(static_cast<int16_t>(_mm_extract_epi16(add16, 2)), 50);
    CHECK_EQ(static_cast<int16_t>(_mm_extract_epi16(add16, 3)), 100);
    CHECK_EQ(static_cast<int16_t>(_mm_extract_epi16(add16, 4)), 32767);
    CHECK_EQ(static_cast<int16_t>(_mm_extract_epi16(add16, 5)), -32768);
    CHECK_EQ(static_cast<int16_t>(_mm_extract_epi16(add16, 6)), -1234);
    CHECK_EQ(static_cast<int16_t>(_mm_extract_epi16(add16, 7)), 0);

    // 2. 16-bit shifts (_mm_srai_epi16 = 260 calls, _mm_srli_epi16 = 50 calls in generated code!)
    const __m128i sh_in = _mm_setr_epi16(-256, 256, static_cast<short>(0x8001), 0x7FFF, -1, 1, -16, 16);
    const __m128i sra4 = _mm_srai_epi16(sh_in, 4);
    CHECK_EQ(static_cast<int16_t>(_mm_extract_epi16(sra4, 0)), -16);
    CHECK_EQ(static_cast<int16_t>(_mm_extract_epi16(sra4, 1)), 16);
    CHECK_EQ(_mm_extract_epi16(sra4, 2), 0xF800);
    CHECK_EQ(_mm_extract_epi16(sra4, 3), 0x07FF);
    CHECK_EQ(static_cast<int16_t>(_mm_extract_epi16(sra4, 4)), -1);

    const __m128i srl4 = _mm_srli_epi16(sh_in, 4);
    CHECK_EQ(_mm_extract_epi16(srl4, 0), 0x0FF0);
    CHECK_EQ(_mm_extract_epi16(srl4, 2), 0x0800);
    CHECK_EQ(_mm_extract_epi16(srl4, 4), 0x0FFF);

    // Out-of-range shift semantics
    CHECK_EQ(_mm_movemask_epi8(_mm_cmpeq_epi16(_mm_slli_epi16(sh_in, 16), _mm_setzero_si128())), 0xFFFF);
    CHECK_EQ(_mm_movemask_epi8(_mm_cmpeq_epi16(_mm_srli_epi16(sh_in, 20), _mm_setzero_si128())), 0xFFFF);
    const __m128i sra_big = _mm_srai_epi16(sh_in, 20);
    CHECK_EQ(_mm_extract_epi16(sra_big, 0), 0xFFFF);
    CHECK_EQ(_mm_extract_epi16(sra_big, 1), 0x0000);

    // 32-bit and 64-bit shifts
    const __m128i w_in = _mm_setr_epi32(-1024, 1024, static_cast<int>(0x80000000u), 0x12345678);
    CHECK_EQ(_mm_extract_epi32(_mm_srai_epi32(w_in, 8), 0), -4);
    CHECK_EQ(static_cast<uint32_t>(_mm_extract_epi32(_mm_srai_epi32(w_in, 40), 2)), 0xFFFFFFFFu);
    CHECK_EQ(_mm_extract_epi32(_mm_slli_epi32(w_in, 4), 3), 0x23456780);
    CHECK_EQ(_mm_extract_epi32(_mm_srli_epi32(w_in, 32), 3), 0);

    const __m128i q_in = _mm_set_epi64x(0xFEDCBA9876543210ll, 0x0123456789ABCDEFll);
    CHECK_EQ(static_cast<uint64_t>(_mm_extract_epi64(_mm_slli_epi64(q_in, 8), 0)), 0x23456789ABCDEF00ull);
    CHECK_EQ(static_cast<uint64_t>(_mm_extract_epi64(_mm_srli_epi64(q_in, 8), 1)), 0x00FEDCBA98765432ull);

    // 3. _mm_unpackhi_epi64 (26 calls in generated code!) & _mm_unpacklo_epi64
    const __m128i qa = _mm_set_epi64x(0xAAAAAAAABBBBBBBBull, 0x1111111122222222ull);
    const __m128i qb = _mm_set_epi64x(0xCCCCCCCCDDDDDDDDull, 0x3333333344444444ull);
    const __m128i ulo64 = _mm_unpacklo_epi64(qa, qb);
    const __m128i uhi64 = _mm_unpackhi_epi64(qa, qb);
    CHECK_EQ(static_cast<uint64_t>(_mm_extract_epi64(ulo64, 0)), 0x1111111122222222ull);
    CHECK_EQ(static_cast<uint64_t>(_mm_extract_epi64(ulo64, 1)), 0x3333333344444444ull);
    CHECK_EQ(static_cast<uint64_t>(_mm_extract_epi64(uhi64, 0)), 0xAAAAAAAABBBBBBBBull);
    CHECK_EQ(static_cast<uint64_t>(_mm_extract_epi64(uhi64, 1)), 0xCCCCCCCCDDDDDDDDull);

    // 4. Unpack 8/16/32
    const __m128i ua = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m128i ub = _mm_setr_epi8(16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31);
    const __m128i ulo8 = _mm_unpacklo_epi8(ua, ub);
    const __m128i uhi8 = _mm_unpackhi_epi8(ua, ub);
    for (int i = 0; i < 8; ++i)
    {
        CHECK_EQ(_mm_extract_epi8(ulo8, 2 * i), i);
        CHECK_EQ(_mm_extract_epi8(ulo8, 2 * i + 1), 16 + i);
        CHECK_EQ(_mm_extract_epi8(uhi8, 2 * i), 8 + i);
        CHECK_EQ(_mm_extract_epi8(uhi8, 2 * i + 1), 24 + i);
    }

    const __m128i ha = _mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7);
    const __m128i hb = _mm_setr_epi16(10, 11, 12, 13, 14, 15, 16, 17);
    const __m128i ulo16 = _mm_unpacklo_epi16(ha, hb);
    const __m128i uhi16 = _mm_unpackhi_epi16(ha, hb);
    for (int i = 0; i < 4; ++i)
    {
        CHECK_EQ(_mm_extract_epi16(ulo16, 2 * i), i);
        CHECK_EQ(_mm_extract_epi16(ulo16, 2 * i + 1), 10 + i);
        CHECK_EQ(_mm_extract_epi16(uhi16, 2 * i), 4 + i);
        CHECK_EQ(_mm_extract_epi16(uhi16, 2 * i + 1), 14 + i);
    }

    const __m128i wa = _mm_setr_epi32(1, 2, 3, 4);
    const __m128i wb = _mm_setr_epi32(11, 12, 13, 14);
    const __m128i ulo32 = _mm_unpacklo_epi32(wa, wb);
    const __m128i uhi32 = _mm_unpackhi_epi32(wa, wb);
    CHECK_EQ(_mm_extract_epi32(ulo32, 0), 1); CHECK_EQ(_mm_extract_epi32(ulo32, 1), 11);
    CHECK_EQ(_mm_extract_epi32(ulo32, 2), 2); CHECK_EQ(_mm_extract_epi32(ulo32, 3), 12);
    CHECK_EQ(_mm_extract_epi32(uhi32, 0), 3); CHECK_EQ(_mm_extract_epi32(uhi32, 1), 13);
    CHECK_EQ(_mm_extract_epi32(uhi32, 2), 4); CHECK_EQ(_mm_extract_epi32(uhi32, 3), 14);

    // 5. Shuffles: PEXEH, PEXEW, PROT3W, PSHUFB (PPACH/PPACB + bit-7 zeroing), bsrl/bsll
    const __m128i pexeh = _mm_shufflelo_epi16(_mm_shufflehi_epi16(ha, _MM_SHUFFLE(3, 0, 1, 2)), _MM_SHUFFLE(3, 0, 1, 2));
    CHECK_EQ(_mm_extract_epi16(pexeh, 0), 2); CHECK_EQ(_mm_extract_epi16(pexeh, 1), 1);
    CHECK_EQ(_mm_extract_epi16(pexeh, 2), 0); CHECK_EQ(_mm_extract_epi16(pexeh, 3), 3);
    CHECK_EQ(_mm_extract_epi16(pexeh, 4), 6); CHECK_EQ(_mm_extract_epi16(pexeh, 5), 5);
    CHECK_EQ(_mm_extract_epi16(pexeh, 6), 4); CHECK_EQ(_mm_extract_epi16(pexeh, 7), 7);

    const __m128i pshufb_mask = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, 15, 0, -128, 3, 2, 1, 0);
    const __m128i pshufb_res = _mm_shuffle_epi8(ua, pshufb_mask);
    CHECK_EQ(_mm_extract_epi8(pshufb_res, 0), 0);
    CHECK_EQ(_mm_extract_epi8(pshufb_res, 1), 1);
    CHECK_EQ(_mm_extract_epi8(pshufb_res, 2), 4);
    CHECK_EQ(_mm_extract_epi8(pshufb_res, 3), 5);
    CHECK_EQ(_mm_extract_epi8(pshufb_res, 8), 0);  // bit7 set -> 0
    CHECK_EQ(_mm_extract_epi8(pshufb_res, 9), 15);
    CHECK_EQ(_mm_extract_epi8(pshufb_res, 11), 0); // bit7 set -> 0
    CHECK_EQ(_mm_extract_epi8(pshufb_res, 12), 3);
    CHECK_EQ(_mm_extract_epi8(pshufb_res, 15), 0);

    const __m128i bsr5 = _mm_bsrli_si128(ua, 5);
    for (int i = 0; i < 16; ++i)
        CHECK_EQ(_mm_extract_epi8(bsr5, i), (i + 5 < 16) ? (i + 5) : 0);

    const __m128i bsl3 = _mm_bslli_si128(ua, 3);
    for (int i = 0; i < 16; ++i)
        CHECK_EQ(_mm_extract_epi8(bsl3, i), (i >= 3) ? (i - 3) : 0);

    // 6. Packs & exact gs_cpu_raster_inline.h RGBA round-trip + sign/zero ext
    const __m128i rgba_in = _mm_setr_epi32(0x12, 0x34, 0xAB, 0xFF);
    const __m128i packed_h = _mm_packs_epi32(rgba_in, _mm_setr_epi32(-50000, 50000, 0, 100));
    CHECK_EQ(_mm_extract_epi16(packed_h, 0), 0x12);
    CHECK_EQ(_mm_extract_epi16(packed_h, 1), 0x34);
    CHECK_EQ(_mm_extract_epi16(packed_h, 2), 0xAB);
    CHECK_EQ(_mm_extract_epi16(packed_h, 3), 0xFF);
    CHECK_EQ(static_cast<int16_t>(_mm_extract_epi16(packed_h, 4)), -32768);
    CHECK_EQ(static_cast<int16_t>(_mm_extract_epi16(packed_h, 5)), 32767);

    const __m128i packed_u8 = _mm_packus_epi16(packed_h, packed_h);
    CHECK_EQ(static_cast<uint32_t>(_mm_cvtsi128_si32(packed_u8)), 0xFFAB3412u);
    CHECK_EQ(_mm_extract_epi8(packed_u8, 4), 0);    // clamped from -32768
    CHECK_EQ(_mm_extract_epi8(packed_u8, 5), 255);  // clamped from 32767

    const __m128i ext_u8 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(0xFFAB3412u)));
    CHECK_EQ(_mm_extract_epi32(ext_u8, 0), 0x12);
    CHECK_EQ(_mm_extract_epi32(ext_u8, 1), 0x34);
    CHECK_EQ(_mm_extract_epi32(ext_u8, 2), 0xAB);
    CHECK_EQ(_mm_extract_epi32(ext_u8, 3), 0xFF);

    const __m128i ext_s8 = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(static_cast<int>(0x807FFE01u)));
    CHECK_EQ(_mm_extract_epi32(ext_s8, 0), 1);
    CHECK_EQ(_mm_extract_epi32(ext_s8, 1), -2);
    CHECK_EQ(_mm_extract_epi32(ext_s8, 2), 127);
    CHECK_EQ(_mm_extract_epi32(ext_s8, 3), -128);

    const __m128i ext_u16 = _mm_cvtepu16_epi32(_mm_set_epi64x(0ll, static_cast<long long>(0x80017FFF0002FFFFull)));
    CHECK_EQ(_mm_extract_epi32(ext_u16, 0), 0xFFFF);
    CHECK_EQ(_mm_extract_epi32(ext_u16, 1), 0x0002);
    CHECK_EQ(_mm_extract_epi32(ext_u16, 2), 0x7FFF);
    CHECK_EQ(_mm_extract_epi32(ext_u16, 3), 0x8001);

    const __m128i ext_s16 = _mm_cvtepi16_epi32(_mm_set_epi64x(0ll, static_cast<long long>(0x80007FFF0002FFFFull)));
    CHECK_EQ(_mm_extract_epi32(ext_s16, 0), -1);
    CHECK_EQ(_mm_extract_epi32(ext_s16, 1), 2);
    CHECK_EQ(_mm_extract_epi32(ext_s16, 2), 32767);
    CHECK_EQ(_mm_extract_epi32(ext_s16, 3), -32768);

    // 7. Multiply, abs (with INT_MIN wrap!), blendv_epi8, andnot
    const __m128i m32 = _mm_mullo_epi32(_mm_setr_epi32(0x10001, -7, 123456, 0x7FFFFFFF),
                                        _mm_setr_epi32(0x20003, 9, -654321, 2));
    CHECK_EQ(static_cast<uint32_t>(_mm_extract_epi32(m32, 0)), static_cast<uint32_t>(0x10001u * 0x20003u));
    CHECK_EQ(_mm_extract_epi32(m32, 1), -63);
    CHECK_EQ(_mm_extract_epi32(m32, 2), static_cast<int32_t>(123456ll * -654321ll));
    CHECK_EQ(static_cast<uint32_t>(_mm_extract_epi32(m32, 3)), 0xFFFFFFFEu);

    const __m128i mepu = _mm_mul_epu32(_mm_setr_epi32(static_cast<int>(0x80000000u), 99, 0x10000, 77),
                                       _mm_setr_epi32(3, 88, 0x20000, 66));
    CHECK_EQ(static_cast<uint64_t>(_mm_extract_epi64(mepu, 0)), 0x180000000ull);
    CHECK_EQ(static_cast<uint64_t>(_mm_extract_epi64(mepu, 1)), 0x200000000ull);

    const __m128i abs32 = _mm_abs_epi32(_mm_setr_epi32(-42, 42, 0, static_cast<int>(0x80000000u)));
    CHECK_EQ(_mm_extract_epi32(abs32, 0), 42);
    CHECK_EQ(_mm_extract_epi32(abs32, 1), 42);
    CHECK_EQ(_mm_extract_epi32(abs32, 2), 0);
    CHECK_EQ(static_cast<uint32_t>(_mm_extract_epi32(abs32, 3)), 0x80000000u);

    const __m128i andn = _mm_andnot_si128(_mm_set1_epi32(0x00FF00FF), _mm_set1_epi32(0x12345678));
    CHECK_EQ(static_cast<uint32_t>(_mm_extract_epi32(andn, 0)), 0x12005600u);
    CHECK_EQ(_mm_testz_si128(_mm_set1_epi32(0x0F0F0F0F), _mm_set1_epi32(static_cast<int>(0xF0F0F0F0u))), 1);
    CHECK_EQ(_mm_testz_si128(_mm_set1_epi32(0x0F0F0F0F), _mm_set1_epi32(0x00010000)), 0);

    // Additional MMI/SSE2 coverage: mulhi, madd, subs/adds unsigned, packs_epi16, packus_epi32,
    // blendv_epi8, add/sub/cmpeq_epi64, double arithmetic/compare/unpack, cvtps_epi32
    const __m128i mhi_s = _mm_mulhi_epi16(_mm_set1_epi16(30000), _mm_set1_epi16(-20000));
    CHECK_EQ(static_cast<int16_t>(_mm_extract_epi16(mhi_s, 0)), static_cast<int16_t>((30000 * -20000) >> 16));
    const __m128i mhi_u = _mm_mulhi_epu16(_mm_set1_epi16(static_cast<short>(60000u)),
                                          _mm_set1_epi16(static_cast<short>(50000u)));
    CHECK_EQ(_mm_extract_epi16(mhi_u, 3), static_cast<int>((60000u * 50000u) >> 16));

    const __m128i madd = _mm_madd_epi16(_mm_setr_epi16(2, 3, -4, 5, 100, 200, -32768, -32768),
                                        _mm_setr_epi16(10, 20, 3, -2, 3, -1, -32768, -32768));
    CHECK_EQ(_mm_extract_epi32(madd, 0), 2 * 10 + 3 * 20);
    CHECK_EQ(_mm_extract_epi32(madd, 1), -4 * 3 + 5 * -2);
    CHECK_EQ(_mm_extract_epi32(madd, 2), 100 * 3 + 200 * -1);
    CHECK_EQ(static_cast<uint32_t>(_mm_extract_epi32(madd, 3)), 0x80000000u);

    const __m128i pu32 = _mm_packus_epi32(_mm_setr_epi32(-5, 0, 1234, 70000), _mm_setr_epi32(65535, -1, 42, 999999));
    CHECK_EQ(_mm_extract_epi16(pu32, 0), 0);
    CHECK_EQ(_mm_extract_epi16(pu32, 1), 0);
    CHECK_EQ(_mm_extract_epi16(pu32, 2), 1234);
    CHECK_EQ(_mm_extract_epi16(pu32, 3), 65535);
    CHECK_EQ(_mm_extract_epi16(pu32, 4), 65535);
    CHECK_EQ(_mm_extract_epi16(pu32, 5), 0);
    CHECK_EQ(_mm_extract_epi16(pu32, 6), 42);
    CHECK_EQ(_mm_extract_epi16(pu32, 7), 65535);

    const __m128i ps16 = _mm_packs_epi16(_mm_setr_epi16(-200, -128, 0, 127, 200, 50, -50, 1),
                                         _mm_set1_epi16(10));
    CHECK_EQ(static_cast<int8_t>(_mm_extract_epi8(ps16, 0)), -128);
    CHECK_EQ(static_cast<int8_t>(_mm_extract_epi8(ps16, 1)), -128);
    CHECK_EQ(static_cast<int8_t>(_mm_extract_epi8(ps16, 2)), 0);
    CHECK_EQ(static_cast<int8_t>(_mm_extract_epi8(ps16, 3)), 127);
    CHECK_EQ(static_cast<int8_t>(_mm_extract_epi8(ps16, 4)), 127);
    CHECK_EQ(static_cast<int8_t>(_mm_extract_epi8(ps16, 5)), 50);
    CHECK_EQ(static_cast<int8_t>(_mm_extract_epi8(ps16, 6)), -50);
    CHECK_EQ(static_cast<int8_t>(_mm_extract_epi8(ps16, 7)), 1);

    const __m128i bv8 = _mm_blendv_epi8(_mm_set1_epi8(0x11), _mm_set1_epi8(0x22),
                                        _mm_setr_epi8(0, -1, 127, -128, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, -1));
    CHECK_EQ(_mm_extract_epi8(bv8, 0), 0x11);
    CHECK_EQ(_mm_extract_epi8(bv8, 1), 0x22);
    CHECK_EQ(_mm_extract_epi8(bv8, 2), 0x11);
    CHECK_EQ(_mm_extract_epi8(bv8, 3), 0x22);
    CHECK_EQ(_mm_extract_epi8(bv8, 8), 0x22);
    CHECK_EQ(_mm_extract_epi8(bv8, 15), 0x22);

    const __m128i sum64 = _mm_add_epi64(_mm_set_epi64x(100ll, 0xFFFFFFFFll), _mm_set_epi64x(23ll, 1ll));
    CHECK_EQ(_mm_extract_epi64(sum64, 0), 0x100000000ll);
    CHECK_EQ(_mm_extract_epi64(sum64, 1), 123ll);
    const __m128i eq64 = _mm_cmpeq_epi64(sum64, _mm_set_epi64x(123ll, 0x100000001ll));
    CHECK_EQ(static_cast<uint64_t>(_mm_extract_epi64(eq64, 0)), 0ull);
    CHECK_EQ(static_cast<uint64_t>(_mm_extract_epi64(eq64, 1)), 0xFFFFFFFFFFFFFFFFull);

    const __m128d pd_a = _mm_set_pd(10.0, 2.5);
    const __m128d pd_b = _mm_set_pd(4.0, 2.5);
    const __m128d pd_sum = _mm_add_pd(pd_a, pd_b);
    const __m128d pd_sub = _mm_sub_pd(pd_a, pd_b);
    const __m128d pd_mul = _mm_mul_pd(pd_a, pd_b);
    CHECK_EQ(pd_sum.d[0], 5.0);  CHECK_EQ(pd_sum.d[1], 14.0);
    CHECK_EQ(pd_sub.d[0], 0.0);  CHECK_EQ(pd_sub.d[1], 6.0);
    CHECK_EQ(pd_mul.d[0], 6.25); CHECK_EQ(pd_mul.d[1], 40.0);
    CHECK_EQ(_mm_movemask_pd(_mm_cmpeq_pd(pd_a, pd_b)), 0b01);
    CHECK_EQ(_mm_movemask_pd(_mm_cmpgt_pd(pd_a, pd_b)), 0b10);
    CHECK_EQ(_mm_movemask_pd(_mm_cmplt_pd(pd_b, pd_a)), 0b10);
    const __m128d pd_ulo = _mm_unpacklo_pd(pd_a, pd_b);
    CHECK_EQ(pd_ulo.d[0], 2.5); CHECK_EQ(pd_ulo.d[1], 2.5);

    // 8. MXCSR control (VSCR NJ toggle + FPSCR RN + pause + mfence)
    const unsigned int orig_csr = _mm_getcsr();
    CHECK((orig_csr & 0x1F80u) == 0x1F80u);

    // Verify VSCR NJ bit (FTZ/DAZ) round-trips through hardware mfvscr/mtvscr
    _mm_setcsr(orig_csr & ~(_MM_FLUSH_ZERO_MASK | _MM_DENORMALS_ZERO_MASK));
    CHECK_EQ(_mm_getcsr() & (_MM_FLUSH_ZERO_MASK | _MM_DENORMALS_ZERO_MASK), 0u);
    _mm_setcsr(orig_csr | _MM_FLUSH_ZERO_ON | _MM_DENORMALS_ZERO_ON);
    CHECK_EQ(_mm_getcsr() & (_MM_FLUSH_ZERO_MASK | _MM_DENORMALS_ZERO_MASK),
             _MM_FLUSH_ZERO_ON | _MM_DENORMALS_ZERO_ON);

    // Exercise FPSCR rounding mode switch. Note: real Cell PPU hardware updates FPSCR.RN
    // on mtfsf 1, whereas RPCS3 PPU does not emulate dynamic FPSCR.RN changes.
    _MM_SET_ROUNDING_MODE(_MM_ROUND_TOWARD_ZERO);
    volatile float three = 3.0f;
    volatile float two = 2.0f;
    const unsigned int rm_after_rz = _MM_GET_ROUNDING_MODE();
    const uint32_t div_rz = ps3::f32_to_bits(two / three);
    _MM_SET_ROUNDING_MODE(_MM_ROUND_NEAREST);
    CHECK_EQ(_MM_GET_ROUNDING_MODE(), _MM_ROUND_NEAREST);
    const uint32_t div_rn = ps3::f32_to_bits(two / three);
    CHECK_EQ(div_rn, 0x3F2AAAABu);
    if (rm_after_rz == _MM_ROUND_TOWARD_ZERO)
    {
        // Real PS3 hardware (or FPSCR-accurate emulator): verify hardware RZ took effect!
        CHECK_EQ(div_rz, 0x3F2AAAAAu);
        logLine("[VMX-THREAD-TEST] FPSCR_RN: dynamic hardware rounding verified (RZ=0x%08X RN=0x%08X)", div_rz, div_rn);
    }
    else
    {
        logLine("[VMX-THREAD-TEST] FPSCR_RN: emulator ignores dynamic mtfsf RN (rm=0x%04X, VSCR.NJ toggle PASS)", rm_after_rz);
    }
    _mm_setcsr(orig_csr);
    _mm_pause();
    _mm_mfence();
}

// =============================================================================
// PART 3: ps3_std_thread_shim.h Multi-Threading Suite on Real RPCS3
// =============================================================================

// Verify constexpr/static global construction has zero static-init hazards.
std::mutex g_global_mtx;
std::recursive_mutex g_global_rec_mtx;
std::condition_variable g_global_cv;
std::once_flag g_global_once;

void test_std_thread_and_sync()
{
    CHECK_EQ(std::thread::hardware_concurrency(), 2u);

    const std::thread::id main_id = std::this_thread::get_id();
    CHECK(main_id != std::thread::id{});
    {
        std::ostringstream oss;
        oss << main_id;
        CHECK(!oss.str().empty());
    }

    // 1. Default-constructed thread is not joinable; move semantics work
    {
        std::thread empty_t;
        CHECK(!empty_t.joinable());
        std::atomic<int> moved_ran{0};
        std::thread t1([&]() { moved_ran.store(42, std::memory_order_release); });
        CHECK(t1.joinable());
        std::thread t2 = std::move(t1);
        CHECK(!t1.joinable());
        CHECK(t2.joinable());
        t2.join();
        CHECK(!t2.joinable());
        CHECK_EQ(moved_ran.load(std::memory_order_acquire), 42);
    }

    // 2. 4 worker threads contending on std::mutex + std::lock_guard (C++17 CTAD) + std::call_once
    {
        int shared_counter = 0;
        std::atomic<int> once_calls{0};
        int once_value = 0;
        std::vector<std::thread::id> worker_ids(4);
        std::vector<std::thread> workers;

        for (int w = 0; w < 4; ++w)
        {
            workers.emplace_back([&, w]() {
                worker_ids[w] = std::this_thread::get_id();
                std::call_once(g_global_once, [&]() {
                    once_value = 777;
                    once_calls.fetch_add(1, std::memory_order_acq_rel);
                });
                for (int i = 0; i < 2000; ++i)
                {
                    std::lock_guard lock(g_global_mtx);
                    ++shared_counter;
                    if ((i & 0xFF) == 0)
                        std::this_thread::yield();
                }
            });
        }
        for (auto &t : workers)
            t.join();

        CHECK_EQ(shared_counter, 8000);
        CHECK_EQ(once_calls.load(), 1);
        CHECK_EQ(once_value, 777);
        for (int w = 0; w < 4; ++w)
        {
            CHECK(worker_ids[w] != std::thread::id{});
            CHECK(worker_ids[w] != main_id);
        }
    }

    // 3. std::recursive_mutex & std::scoped_lock (multiple mutexes)
    {
        {
            std::lock_guard<std::recursive_mutex> lk1(g_global_rec_mtx);
            std::lock_guard<std::recursive_mutex> lk2(g_global_rec_mtx);
            CHECK(g_global_rec_mtx.try_lock());
            g_global_rec_mtx.unlock();
        }
        std::mutex m1, m2;
        {
            std::scoped_lock sl(m1, m2);
            CHECK(!m1.try_lock());
            CHECK(!m2.try_lock());
        }
        CHECK(m1.try_lock());
        m1.unlock();
    }

    // 4. std::timed_mutex try_lock_for timeout & acquisition
    {
        std::timed_mutex tm;
        tm.lock();
        std::atomic<bool> timed_out{false};
        std::atomic<bool> acquired_after{false};
        std::thread waiter([&]() {
            const bool got1 = tm.try_lock_for(std::chrono::milliseconds(15));
            timed_out.store(!got1, std::memory_order_release);
            const bool got2 = tm.try_lock_for(std::chrono::milliseconds(500));
            if (got2)
            {
                acquired_after.store(true, std::memory_order_release);
                tm.unlock();
            }
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        tm.unlock();
        waiter.join();
        CHECK(timed_out.load(std::memory_order_acquire));
        CHECK(acquired_after.load(std::memory_order_acquire));
    }

    // 5. Producer-consumer with std::condition_variable + std::unique_lock + wait_for timeout
    {
        std::mutex q_mtx;
        std::condition_variable q_cv;
        std::deque<int> queue;
        bool done = false;
        int sum_received = 0;
        int count_received = 0;

        // First test wait_for timeout when nothing notifies
        {
            std::unique_lock lk(q_mtx);
            const auto t0 = std::chrono::steady_clock::now();
            const bool woken = q_cv.wait_for(lk, std::chrono::milliseconds(20), [&]() { return done; });
            const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now() - t0)
                                   .count();
            CHECK(!woken);
            CHECK(dt_ms >= 10);
        }

        std::thread consumer([&]() {
            while (true)
            {
                std::unique_lock lk(q_mtx);
                q_cv.wait(lk, [&]() { return !queue.empty() || done; });
                while (!queue.empty())
                {
                    sum_received += queue.front();
                    queue.pop_front();
                    ++count_received;
                }
                if (done)
                    break;
            }
        });

        for (int v = 1; v <= 100; ++v)
        {
            {
                std::lock_guard lk(q_mtx);
                queue.push_back(v);
            }
            q_cv.notify_one();
        }
        {
            std::lock_guard lk(q_mtx);
            done = true;
        }
        q_cv.notify_all();
        consumer.join();

        CHECK_EQ(count_received, 100);
        CHECK_EQ(sum_received, 5050);
    }

    // 6. std::condition_variable_any with std::recursive_mutex
    {
        std::recursive_mutex rmtx;
        std::condition_variable_any cva;
        bool ready = false;
        std::thread signaler([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            {
                std::lock_guard lk(rmtx);
                ready = true;
            }
            cva.notify_one();
        });
        {
            std::unique_lock lk(rmtx);
            const bool ok = cva.wait_for(lk, std::chrono::milliseconds(500), [&]() { return ready; });
            CHECK(ok);
        }
        signaler.join();
    }

    // 7. Detached thread + this_thread::sleep_until
    {
        std::mutex dmtx;
        std::condition_variable dcv;
        bool detached_done = false;
        std::thread dt([&]() {
            std::this_thread::sleep_until(std::chrono::steady_clock::now() + std::chrono::milliseconds(10));
            {
                std::lock_guard lk(dmtx);
                detached_done = true;
            }
            dcv.notify_one();
        });
        dt.detach();
        CHECK(!dt.joinable());
        {
            std::unique_lock lk(dmtx);
            const bool ok = dcv.wait_for(lk, std::chrono::milliseconds(500), [&]() { return detached_done; });
            CHECK(ok);
        }
    }
}

} // namespace

int main()
{
    logLine("[VMX-THREAD-TEST] === START Cell PPU Endian + SSE2VMX + std::thread Test ===");

    const int before_endian = g_failures;
    test_endian_mode_and_bswap();
    test_endian_scalars_aligned_and_unaligned();
    test_endian_mmio_qwc_mips_tags();
    const bool endian_ok = (g_failures == before_endian);
    logLine("[VMX-THREAD-TEST] ENDIAN: checks=%d ok=%d", g_checks, endian_ok ? 1 : 0);

    const int before_sse = g_failures;
    const int checks_before_sse = g_checks;
    test_sse_subword_and_64bit_invariants();
    test_sse_load_store_unaligned();
    test_sse_float_and_double_ops();
    test_sse_mmi_integer_ops();
    const bool sse_ok = (g_failures == before_sse);
    logLine("[VMX-THREAD-TEST] SSE2VMX: checks=%d ok=%d", g_checks - checks_before_sse, sse_ok ? 1 : 0);

    const int before_thr = g_failures;
    const int checks_before_thr = g_checks;
    test_std_thread_and_sync();
    const bool thr_ok = (g_failures == before_thr);
    logLine("[VMX-THREAD-TEST] STD_THREAD: checks=%d ok=%d", g_checks - checks_before_thr, thr_ok ? 1 : 0);

    const bool all_ok = (g_failures == 0);
    logLine("[VMX-THREAD-TEST] SUMMARY: total_checks=%d failures=%d endian=%s sse2vmx=%s std_thread=%s => %s",
            g_checks, g_failures,
            endian_ok ? "PASS" : "FAIL",
            sse_ok ? "PASS" : "FAIL",
            thr_ok ? "PASS" : "FAIL",
            all_ok ? "ALL_PASS" : "FAIL");
    logLine("[VMX-THREAD-TEST] === EXIT ===");

    sysProcessExit(all_ok ? 0 : 1);
    return all_ok ? 0 : 1;
}
