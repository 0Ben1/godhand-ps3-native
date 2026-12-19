#include "../runtime/ps3_endian.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace
{

int g_checks = 0;
int g_failures = 0;

void report_fail(const char *expr, int line)
{
    std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
    ++g_failures;
}

#define CHECK(cond)                       \
    do                                    \
    {                                     \
        ++g_checks;                       \
        if (!(cond))                      \
            report_fail(#cond, __LINE__); \
    } while (0)

#define CHECK_EQ(a, b)                    \
    do                                    \
    {                                     \
        ++g_checks;                       \
        if (!((a) == (b)))                \
            report_fail(#a " == " #b, __LINE__); \
    } while (0)

void test_mode_and_bswap()
{
#if defined(PS3_FORCE_SIMULATE_BIG_ENDIAN)
    static_assert(PS3_HOST_IS_BIG_ENDIAN == 1, "Simulated BE must set PS3_HOST_IS_BIG_ENDIAN=1");
#  if !PS3_NATIVE_BIG_ENDIAN
    static_assert(PS3_SIMULATE_BIG_ENDIAN == 1, "Simulated BE must set PS3_SIMULATE_BIG_ENDIAN=1 on LE host");
    // Verify raw_host_load genuinely reads memory as Big-Endian in simulation mode.
    const uint8_t probe[4] = {0x12, 0x34, 0x56, 0x78};
    CHECK_EQ(ps3::detail::raw_host_load_u32(probe), 0x12345678u);
    CHECK_EQ(ps3::le_load_u32(probe), 0x78563412u);
#  endif
#else
#  if !PS3_NATIVE_BIG_ENDIAN
    static_assert(PS3_HOST_IS_BIG_ENDIAN == 0, "LE host without force macro must be LE");
    static_assert(PS3_SIMULATE_BIG_ENDIAN == 0, "LE host without force macro must not simulate BE");
#  endif
#endif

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

void test_scalars_aligned_and_unaligned()
{
    alignas(16) uint8_t buf[64];

    // Known LE byte patterns
    const uint8_t ref_bytes[16] = {
        0x78, 0x56, 0x34, 0x12,
        0xEF, 0xCD, 0xAB, 0x89,
        0x00, 0x00, 0x80, 0x3F, // 1.0f
        0x00, 0x00, 0x20, 0xC0  // -2.5f
    };

    // Test loads & stores at every byte offset 0..15 with surrounding canary bytes.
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

        // Store u16 and verify exact LE bytes and untouched canaries
        std::memset(buf, 0x5A, sizeof(buf));
        ps3::le_store_u16(buf + off + 1, 0xBEEFu);
        CHECK_EQ(buf[off + 0], 0x5Au);
        CHECK_EQ(buf[off + 1], 0xEFu);
        CHECK_EQ(buf[off + 2], 0xBEu);
        CHECK_EQ(buf[off + 3], 0x5Au);
        CHECK_EQ(ps3::le_load_u16(buf + off + 1), 0xBEEFu);

        // Store u32 and verify exact LE bytes and untouched canaries
        std::memset(buf, 0x5A, sizeof(buf));
        ps3::le_store_u32(buf + off + 1, 0x13579BDFu);
        CHECK_EQ(buf[off + 0], 0x5Au);
        CHECK_EQ(buf[off + 1], 0xDFu);
        CHECK_EQ(buf[off + 2], 0x9Bu);
        CHECK_EQ(buf[off + 3], 0x57u);
        CHECK_EQ(buf[off + 4], 0x13u);
        CHECK_EQ(buf[off + 5], 0x5Au);
        CHECK_EQ(ps3::le_load_u32(buf + off + 1), 0x13579BDFu);

        // Store u64 and verify exact LE bytes and untouched canaries
        std::memset(buf, 0x5A, sizeof(buf));
        ps3::le_store_u64(buf + off + 1, 0xFEDCBA9876543210ull);
        CHECK_EQ(buf[off + 0], 0x5Au);
        CHECK_EQ(buf[off + 1], 0x10u);
        CHECK_EQ(buf[off + 2], 0x32u);
        CHECK_EQ(buf[off + 3], 0x54u);
        CHECK_EQ(buf[off + 4], 0x76u);
        CHECK_EQ(buf[off + 5], 0x98u);
        CHECK_EQ(buf[off + 6], 0xBAu);
        CHECK_EQ(buf[off + 7], 0xDCu);
        CHECK_EQ(buf[off + 8], 0xFEu);
        CHECK_EQ(buf[off + 9], 0x5Au);
        CHECK_EQ(ps3::le_load_u64(buf + off + 1), 0xFEDCBA9876543210ull);

        // Store f32 (including negative zero and custom quiet NaN payload)
        std::memset(buf, 0x5A, sizeof(buf));
        const uint32_t special_f32[] = {0x00000000u, 0x80000000u, 0x3F800000u, 0xBF800000u, 0x7FC12345u, 0x00000001u};
        for (uint32_t bits : special_f32)
        {
            ps3::le_store_f32(buf + off + 1, ps3::bits_to_f32(bits));
            CHECK_EQ(ps3::f32_to_bits(ps3::le_load_f32(buf + off + 1)), bits);
        }

        // Store f64
        std::memset(buf, 0x5A, sizeof(buf));
        const uint64_t dbl_bits = 0xC00921FB54442D18ull; // -pi
        ps3::le_store_f64(buf + off + 1, ps3::bits_to_f64(dbl_bits));
        CHECK_EQ(buf[off + 0], 0x5Au);
        CHECK_EQ(buf[off + 1], 0x18u);
        CHECK_EQ(buf[off + 8], 0xC0u);
        CHECK_EQ(buf[off + 9], 0x5Au);
        CHECK_EQ(ps3::f64_to_bits(ps3::le_load_f64(buf + off + 1)), dbl_bits);
    }

    // Aligned store fast-path checks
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

void test_mmio()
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
}

void test_qwc128_and_v4f32()
{
    // Guest LE bytes for 4 IEEE-754 floats: [1.0f, -2.5f, 3.25f, -0.125f]
    // 1.0f    = 0x3F800000 -> 00 00 80 3F
    // -2.5f   = 0xC0200000 -> 00 00 20 C0
    // 3.25f   = 0x40500000 -> 00 00 50 40
    // -0.125f = 0xBE000000 -> 00 00 00 BE
    const uint8_t raw_vec[16] = {
        0x00, 0x00, 0x80, 0x3F,
        0x00, 0x00, 0x20, 0xC0,
        0x00, 0x00, 0x50, 0x40,
        0x00, 0x00, 0x00, 0xBE
    };

    const uint64_t expected_lo = 0xC02000003F800000ull;
    const uint64_t expected_hi = 0xBE00000040500000ull;

    // Verify all 16 alignments (aligned=0, unaligned=1..15)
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
        CHECK_EQ(q.u64(0), expected_lo);
        CHECK_EQ(q.u64(1), expected_hi);
        CHECK_EQ(q.u16(1), 0x3F80u);
        CHECK_EQ(q.u8(3), 0x3Fu);
        CHECK_EQ(q.u8(15), 0xBEu);

        const ps3::V4F32 vf = ps3::le_load_v4f32(buf + off);
        CHECK_EQ(ps3::f32_to_bits(vf.x()), 0x3F800000u);
        CHECK_EQ(ps3::f32_to_bits(vf.y()), 0xC0200000u);
        CHECK_EQ(ps3::f32_to_bits(vf.z()), 0x40500000u);
        CHECK_EQ(ps3::f32_to_bits(vf.w()), 0xBE000000u);

        // Cross-check Qword128 <-> V4F32 <-> V4U32 conversion consistency
        const ps3::V4F32 vf_from_q = ps3::V4F32::from_qwc128(q);
        CHECK_EQ(ps3::f32_to_bits(vf_from_q.x()), ps3::f32_to_bits(vf.x()));
        CHECK_EQ(ps3::f32_to_bits(vf_from_q.y()), ps3::f32_to_bits(vf.y()));
        CHECK_EQ(ps3::f32_to_bits(vf_from_q.z()), ps3::f32_to_bits(vf.z()));
        CHECK_EQ(ps3::f32_to_bits(vf_from_q.w()), ps3::f32_to_bits(vf.w()));
        CHECK(vf.to_qwc128() == q);

        const ps3::V4U32 vu = ps3::le_load_v4u32(buf + off);
        CHECK_EQ(vu.v[0], 0x3F800000u);
        CHECK_EQ(vu.v[1], 0xC0200000u);
        CHECK_EQ(vu.v[2], 0x40500000u);
        CHECK_EQ(vu.v[3], 0xBE000000u);
        CHECK(vu.to_qwc128() == q);

#if defined(__SIZEOF_INT128__)
        const ps3::uint128_t u128 = ps3::le_load_u128(buf + off);
        CHECK_EQ(static_cast<uint64_t>(u128), expected_lo);
        CHECK_EQ(static_cast<uint64_t>(u128 >> 64u), expected_hi);
#endif

        // Store Qword128 at offset+16 and verify exact LE bytes + canaries
        std::memset(buf, 0xCC, sizeof(buf));
        ps3::le_store_qwc128(buf + 16u + off, q);
        CHECK_EQ(buf[16u + off - 1u], 0xCCu);
        CHECK_EQ(buf[16u + off + 16u], 0xCCu);
        CHECK_EQ(std::memcmp(buf + 16u + off, raw_vec, 16u), 0);

        // Store V4F32 at offset+16 and verify exact LE bytes + canaries
        std::memset(buf, 0xDD, sizeof(buf));
        ps3::le_store_v4f32(buf + 16u + off, vf);
        CHECK_EQ(buf[16u + off - 1u], 0xDDu);
        CHECK_EQ(buf[16u + off + 16u], 0xDDu);
        CHECK_EQ(std::memcmp(buf + 16u + off, raw_vec, 16u), 0);

        // Store V4U32 at offset+16 and verify exact LE bytes
        std::memset(buf, 0xBB, sizeof(buf));
        ps3::le_store_v4u32(buf + 16u + off, vu);
        CHECK_EQ(std::memcmp(buf + 16u + off, raw_vec, 16u), 0);

#if defined(__SIZEOF_INT128__)
        std::memset(buf, 0xAA, sizeof(buf));
        ps3::le_store_u128(buf + 16u + off, u128);
        CHECK_EQ(std::memcmp(buf + 16u + off, raw_vec, 16u), 0);
#endif
    }

    // Verify all 4 AltiVec permutation tables explicitly
    ps3::detail::SimVec128 seq{};
    for (uint8_t i = 0; i < 16u; ++i)
        seq.b[i] = i;

    const ps3::detail::SimVec128 p16 = ps3::detail::sim_vec_perm(seq, seq, ps3::kPermSwap16);
    CHECK_EQ(p16.b[0], 1u);  CHECK_EQ(p16.b[1], 0u);  CHECK_EQ(p16.b[14], 15u); CHECK_EQ(p16.b[15], 14u);

    const ps3::detail::SimVec128 p32 = ps3::detail::sim_vec_perm(seq, seq, ps3::kPermSwap32);
    CHECK_EQ(p32.b[0], 3u);  CHECK_EQ(p32.b[3], 0u);  CHECK_EQ(p32.b[12], 15u); CHECK_EQ(p32.b[15], 12u);

    const ps3::detail::SimVec128 p64 = ps3::detail::sim_vec_perm(seq, seq, ps3::kPermSwap64);
    CHECK_EQ(p64.b[0], 7u);  CHECK_EQ(p64.b[7], 0u);  CHECK_EQ(p64.b[8], 15u);  CHECK_EQ(p64.b[15], 8u);

    const ps3::detail::SimVec128 p128 = ps3::detail::sim_vec_perm(seq, seq, ps3::kPermReverse128);
    for (uint8_t i = 0; i < 16u; ++i)
        CHECK_EQ(p128.b[i], static_cast<uint8_t>(15u - i));
}

void test_mips_unaligned_word()
{
    alignas(16) uint8_t mem[32];
    for (uint8_t i = 0; i < 32u; ++i)
        mem[i] = static_cast<uint8_t>(0x10u + i);
    // Make some high bytes have bit 7 set to exercise 32->64 sign extension!
    mem[3] = 0x83u;
    mem[7] = 0x97u;
    mem[11] = 0xABu;
    mem[15] = 0xFFu;

    // 1. Verify LWL + LWR pairs in BOTH orders at every byte address 0..19.
    for (uint32_t addr = 0; addr < 20u; ++addr)
    {
        const uint32_t expected32 = ps3::le_load_u32(mem + addr);
        const uint64_t expected64 = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(expected32)));

        // Standard MIPS LE sequence: LWL rt, 3(addr); LWR rt, 0(addr)
        uint64_t rt_a = 0xCAFEBABEDEADBEEFull;
        rt_a = ps3::mips_lwl(mem, addr + 3u, rt_a);
        rt_a = ps3::mips_lwr(mem, addr, rt_a);
        CHECK_EQ(rt_a, expected64);

        // Reverse order: LWR rt, 0(addr); LWL rt, 3(addr)
        uint64_t rt_b = 0x1122334455667788ull;
        rt_b = ps3::mips_lwr(mem, addr, rt_b);
        rt_b = ps3::mips_lwl(mem, addr + 3u, rt_b);
        CHECK_EQ(rt_b, expected64);
    }

    // 2. Verify R5900 LWR upper-32 preservation when offset != 0 vs sign-extension when offset == 0.
    // mem[0..3] = {0x10, 0x11, 0x12, 0x83} -> LE word = 0x83121110 (bit 31 = 1!)
    {
        const uint64_t init = 0x123456789ABCDEF0ull;
        const uint64_t r0 = ps3::mips_lwr(mem, 0u, init);
        CHECK_EQ(r0, 0xFFFFFFFF83121110ull); // offset==0 sign-extends

        const uint64_t r1 = ps3::mips_lwr(mem, 1u, init);
        CHECK_EQ(r1, 0x123456789A831211ull); // offset==1 keeps upper 32 bits + top byte of low32

        const uint64_t r2 = ps3::mips_lwr(mem, 2u, init);
        CHECK_EQ(r2, 0x123456789ABC8312ull);

        const uint64_t r3 = ps3::mips_lwr(mem, 3u, init);
        CHECK_EQ(r3, 0x123456789ABCDE83ull);
    }

    // 3. Verify individual LWL offsets and sign extension.
    {
        const uint64_t init = 0x123456789ABCDEF0ull;
        // offset=0: loads mem[0]=0x10 into bits [31:24] -> 0x10BCDEF0 -> sign-ext = 0x0000000010BCDEF0
        CHECK_EQ(ps3::mips_lwl(mem, 0u, init), 0x0000000010BCDEF0ull);
        // offset=3: loads mem[3..0]=0x83121110 -> sign-ext = 0xFFFFFFFF83121110
        CHECK_EQ(ps3::mips_lwl(mem, 3u, init), 0xFFFFFFFF83121110ull);
    }

    // 4. Verify SWL + SWR pairs at every byte address 1..20 with untouched surrounding bytes.
    for (uint32_t addr = 1; addr < 20u; ++addr)
    {
        alignas(16) uint8_t dst[32];
        for (uint8_t i = 0; i < 32u; ++i)
            dst[i] = static_cast<uint8_t>(0xA0u + i);
        alignas(16) uint8_t orig[32];
        std::memcpy(orig, dst, sizeof(orig));

        const uint32_t val = 0xDEADBEEFu;
        ps3::mips_swl(dst, addr + 3u, val);
        ps3::mips_swr(dst, addr, val);

        CHECK_EQ(ps3::le_load_u32(dst + addr), val);
        CHECK_EQ(dst[addr + 0], 0xEFu);
        CHECK_EQ(dst[addr + 1], 0xBEu);
        CHECK_EQ(dst[addr + 2], 0xADu);
        CHECK_EQ(dst[addr + 3], 0xDEu);
        for (uint32_t i = 0; i < 32u; ++i)
        {
            if (i < addr || i >= addr + 4u)
                CHECK_EQ(dst[i], orig[i]);
        }
    }
}

void test_mips_unaligned_dword()
{
    alignas(16) uint8_t mem[48];
    for (uint8_t i = 0; i < 48u; ++i)
        mem[i] = static_cast<uint8_t>(0x20u + i * 3u);

    // 1. Verify LDL + LDR pairs in BOTH orders at every byte address 0..31.
    for (uint32_t addr = 0; addr < 32u; ++addr)
    {
        const uint64_t expected = ps3::le_load_u64(mem + addr);

        uint64_t rt_a = 0xF0E1D2C3B4A59687ull;
        rt_a = ps3::mips_ldl(mem, addr + 7u, rt_a);
        rt_a = ps3::mips_ldr(mem, addr, rt_a);
        CHECK_EQ(rt_a, expected);

        uint64_t rt_b = 0x0123456789ABCDEFull;
        rt_b = ps3::mips_ldr(mem, addr, rt_b);
        rt_b = ps3::mips_ldl(mem, addr + 7u, rt_b);
        CHECK_EQ(rt_b, expected);
    }

    // 2. Verify SDL + SDR pairs at every byte address 1..31 with untouched surrounding bytes.
    for (uint32_t addr = 1; addr < 32u; ++addr)
    {
        alignas(16) uint8_t dst[48];
        for (uint8_t i = 0; i < 48u; ++i)
            dst[i] = static_cast<uint8_t>(0x60u + i);
        alignas(16) uint8_t orig[48];
        std::memcpy(orig, dst, sizeof(orig));

        const uint64_t val = 0x0123456789ABCDEFull;
        ps3::mips_sdl(dst, addr + 7u, val);
        ps3::mips_sdr(dst, addr, val);

        CHECK_EQ(ps3::le_load_u64(dst + addr), val);
        CHECK_EQ(dst[addr + 0], 0xEFu);
        CHECK_EQ(dst[addr + 7], 0x01u);
        for (uint32_t i = 0; i < 48u; ++i)
        {
            if (i < addr || i >= addr + 8u)
                CHECK_EQ(dst[i], orig[i]);
        }
    }
}

void test_ps2_hardware_tags()
{
    // --- 1. 128-bit DMAtag ---
    // QWC=0x0123, PCE=3 (bits 27:26), ID=REF (3, bits 30:28), IRQ=1 (bit 31)
    // Lower 32 bits = (1<<31) | (3<<28) | (3<<26) | 0x0123 = 0xBC000123
    // ADDR=0x00123450, SPR=1 (bit 63 -> bit 31 of word 1)
    // Word 1 = 0x80123450
    // DATA0 (VIF NOP/STCYCL) = 0x01000404
    // DATA1 (VIF UNPACK)     = 0x6C048010
    const uint8_t raw_dma[16] = {
        0x23, 0x01, 0x00, 0xBC,
        0x50, 0x34, 0x12, 0x80,
        0x04, 0x04, 0x00, 0x01,
        0x10, 0x80, 0x04, 0x6C
    };

    const ps3::Ps2DmaTag dma = ps3::decode_dma_tag(raw_dma);
    CHECK_EQ(dma.qwc, 0x0123u);
    CHECK_EQ(dma.pce, 3u);
    CHECK_EQ(dma.id, static_cast<uint8_t>(ps3::PS2_DMATAG_REF));
    CHECK(dma.irq);
    CHECK_EQ(dma.addr, 0x00123450u);
    CHECK(dma.spr);
    CHECK_EQ(dma.data0, 0x01000404u);
    CHECK_EQ(dma.data1, 0x6C048010u);

    alignas(16) uint8_t out_dma[16] = {};
    ps3::store_dma_tag(out_dma, dma);
    CHECK_EQ(std::memcmp(out_dma, raw_dma, 16u), 0);

    // --- 2. 32-bit VIFcode ---
    // Test embedded STCYCL from dma.data0: 0x01000404 (CMD=0x01, NUM=0, WL=4, CL=4)
    const ps3::Ps2VifCode stcycl = ps3::decode_vif_code_u32(dma.data0);
    CHECK_EQ(stcycl.cmd, 0x01u);
    CHECK(!stcycl.irq);
    CHECK(!stcycl.is_unpack());
    CHECK_EQ(stcycl.stcycl_cl(), 4u);
    CHECK_EQ(stcycl.stcycl_wl(), 4u);

    // Test UNPACK V3-16 with M=1, IRQ=1, NUM=0 (->256), USN=1, FLG=1, ADDR=0x155
    // CMD = 0x60 | (1<<4) | (2<<2) | 1 = 0x79; with IRQ=1 -> top byte 0xF9
    // NUM = 0x00
    // IMM = 0x8000 | 0x4000 | 0x0155 = 0xC155
    const uint8_t raw_vif[4] = {0x55, 0xC1, 0x00, 0xF9};
    const ps3::Ps2VifCode unpack = ps3::decode_vif_code(raw_vif);
    CHECK(unpack.irq);
    CHECK(unpack.is_unpack());
    CHECK_EQ(unpack.cmd, 0x79u);
    CHECK_EQ(unpack.num, 0u);
    CHECK_EQ(unpack.num_effective(), 256u);
    CHECK_EQ(unpack.unpack_vl(), 1u);         // 16-bit
    CHECK_EQ(unpack.unpack_vn(), 2u);         // V3
    CHECK_EQ(unpack.unpack_components(), 3u); // 3 components
    CHECK(unpack.unpack_mask());
    CHECK_EQ(unpack.unpack_addr(), 0x155u);
    CHECK(unpack.unpack_usn());
    CHECK(unpack.unpack_flg());

    uint8_t out_vif[4] = {};
    ps3::store_vif_code(out_vif, unpack);
    CHECK_EQ(std::memcmp(out_vif, raw_vif, 4u), 0);

    // --- 3. 128-bit GIFtag ---
    // PACKED mode: NLOOP=10, EOP=1, PRE=1, PRIM=0x15B (tri strip + gouraud + tex + alpha),
    // FLG=0 (PACKED), NREG=3, REGS = [ST(2), RGBAQ(1), XYZ2(5)] -> 0x0000000000000512
    // lo = 10 | (1<<15) | (1ULL<<46) | (0x15BULL<<47) | (0ULL<<58) | (3ULL<<60)
    //    = 0x30ADC0000000800A
    const uint8_t raw_gif[16] = {
        0x0A, 0x80, 0x00, 0x00, 0x00, 0xC0, 0xAD, 0x30,
        0x12, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
    };

    const ps3::Ps2GifTag gif = ps3::decode_gif_tag(raw_gif);
    CHECK_EQ(gif.nloop, 10u);
    CHECK(gif.eop);
    CHECK(gif.pre);
    CHECK_EQ(gif.prim, 0x15Bu);
    CHECK_EQ(gif.flg, static_cast<uint8_t>(ps3::PS2_GIF_PACKED));
    CHECK_EQ(gif.nreg, 3u);
    CHECK_EQ(gif.nreg_effective(), 3u);
    CHECK_EQ(gif.reg(0), 0x2u); // ST
    CHECK_EQ(gif.reg(1), 0x1u); // RGBAQ
    CHECK_EQ(gif.reg(2), 0x5u); // XYZ2
    CHECK_EQ(gif.payload_bytes(), 10ull * 3ull * 16ull);
    CHECK_EQ(gif.payload_qwords(), 30ull);

    alignas(16) uint8_t out_gif[16] = {};
    ps3::store_gif_tag(out_gif, gif);
    CHECK_EQ(std::memcmp(out_gif, raw_gif, 16u), 0);

    // REGLIST padding & NREG==0 -> 16 check
    ps3::Ps2GifTag reglist{};
    reglist.nloop = 3;
    reglist.eop = true;
    reglist.pre = false;
    reglist.prim = 0;
    reglist.flg = ps3::PS2_GIF_REGLIST;
    reglist.nreg = 1; // 3 * 1 * 8 = 24 bytes -> pads to 32 bytes (2 qwords)
    reglist.regs = 0x5ull;
    CHECK_EQ(reglist.payload_bytes(), 32ull);
    CHECK_EQ(reglist.payload_qwords(), 2ull);

    ps3::Ps2GifTag img{};
    img.nloop = 256;
    img.eop = true;
    img.flg = ps3::PS2_GIF_IMAGE;
    img.nreg = 0; // denotes 16
    CHECK_EQ(img.nreg_effective(), 16u);
    CHECK_EQ(img.payload_bytes(), 256ull * 16ull);
    CHECK_EQ(img.payload_qwords(), 256ull);
}

void test_godhand_vu1_and_afs_patterns()
{
    // Simulate a God Hand VU1 column-major 4x4 matrix * vec4 transform stored in LE guest VU1 memory.
    alignas(16) uint8_t vu1_mem[5 * 16];
    const ps3::V4F32 col0{{2.0f, 0.0f, 0.0f, 0.0f}};
    const ps3::V4F32 col1{{0.0f, 3.0f, 0.0f, 0.0f}};
    const ps3::V4F32 col2{{0.0f, 0.0f, 4.0f, 0.0f}};
    const ps3::V4F32 col3{{10.0f, -20.0f, 30.0f, 1.0f}};
    const ps3::V4F32 pos{{1.5f, -2.0f, 0.5f, 1.0f}};

    ps3::le_store_v4f32_aligned(vu1_mem + 0 * 16, col0);
    ps3::le_store_v4f32_aligned(vu1_mem + 1 * 16, col1);
    ps3::le_store_v4f32_aligned(vu1_mem + 2 * 16, col2);
    ps3::le_store_v4f32_aligned(vu1_mem + 3 * 16, col3);
    ps3::le_store_v4f32_aligned(vu1_mem + 4 * 16, pos);

    const ps3::V4F32 m0 = ps3::le_load_v4f32_aligned(vu1_mem + 0 * 16);
    const ps3::V4F32 m1 = ps3::le_load_v4f32_aligned(vu1_mem + 1 * 16);
    const ps3::V4F32 m2 = ps3::le_load_v4f32_aligned(vu1_mem + 2 * 16);
    const ps3::V4F32 m3 = ps3::le_load_v4f32_aligned(vu1_mem + 3 * 16);
    const ps3::V4F32 p  = ps3::le_load_v4f32_aligned(vu1_mem + 4 * 16);

    ps3::V4F32 out{};
    for (int i = 0; i < 4; ++i)
        out.v[i] = m0.v[i] * p.x() + m1.v[i] * p.y() + m2.v[i] * p.z() + m3.v[i] * p.w();

    CHECK_EQ(out.x(), 13.0f);  // 2*1.5 + 10
    CHECK_EQ(out.y(), -26.0f); // 3*-2 - 20
    CHECK_EQ(out.z(), 32.0f);  // 4*0.5 + 30
    CHECK_EQ(out.w(), 1.0f);

    // Simulate God Hand _DATA.AFS header ("AFS\0", fileCount LE32, entry[0] = {offset LE32, size LE32})
    const uint8_t afs_hdr[16] = {
        'A', 'F', 'S', 0x00,
        0x2A, 0x01, 0x00, 0x00, // count = 0x12A (298)
        0x00, 0x08, 0x00, 0x00, // offset = 0x800
        0x40, 0x42, 0x0F, 0x00  // size = 1,000,000 (0x0F4240)
    };
    CHECK_EQ(std::memcmp(afs_hdr, "AFS\0", 4), 0);
    CHECK_EQ(ps3::le_load_u32(afs_hdr + 4), 298u);
    CHECK_EQ(ps3::le_load_u32(afs_hdr + 8), 0x800u);
    CHECK_EQ(ps3::le_load_u32(afs_hdr + 12), 1000000u);
}

} // namespace

int main()
{
    test_mode_and_bswap();
    test_scalars_aligned_and_unaligned();
    test_mmio();
    test_qwc128_and_v4f32();
    test_mips_unaligned_word();
    test_mips_unaligned_dword();
    test_ps2_hardware_tags();
    test_godhand_vu1_and_afs_patterns();

    const char *mode = PS3_SIMULATE_BIG_ENDIAN
                           ? "SIMULATED_BIG_ENDIAN"
                           : (PS3_HOST_IS_BIG_ENDIAN ? "NATIVE_BIG_ENDIAN" : "HOST_LITTLE_ENDIAN");
    std::printf("[%s] checks=%d failures=%d\n", mode, g_checks, g_failures);
    return (g_failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
