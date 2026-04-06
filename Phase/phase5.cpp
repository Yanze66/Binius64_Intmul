#include <ap_int.h>
#include <stdint.h>
#include <hls_stream.h>
#include <ap_axi_sdata.h>
#include <ap_int.h>



using u8   = ap_uint<8>;
using u16  = ap_uint<16>;
using u32 = ap_uint<32>;
using u64  = ap_uint<64>;
using u128 = ap_uint<128>;
using u256 = ap_uint<256>;


typedef ap_axiu<32, 0, 0, 0>  axis32_t;
typedef ap_axiu<64, 0, 0, 0>  axis64_t;
typedef ap_axiu<128, 0, 0, 0> axis128_t;



static const int LOG_BITS = 6;
static const int HEIGHT   = 1 << LOG_BITS;   // 64
// static const int N_VARS   = 4;
static const int N_VARS   = 15;

static const int N        = 1 << N_VARS;     // 32768
static const int B_LEAVES_LEN = HEIGHT * N;  // 2097152

// ============================================================
// GF(2^128) GHASH arithmetic
// modulus: x^128 + x^7 + x^2 + x + 1
// ============================================================

static u64 reverse_bits_64(u64 x) {
#pragma HLS INLINE off//
    u64 r = 0;
    for (int i = 0; i < 64; i++) {
#pragma HLS UNROLL //不要用流水，就一个周期
// #pragma HLS PIPELINE II=1 // 流水，64个周期，面积更大，追求吞吐率
        r[63 - i] = x[i];
    }
    return r;
}


static u128 reverse_bits_each_64(u128 x) {
#pragma HLS INLINE off
    u64 lo = (u64)x;
    u64 hi = (u64)(x >> 64);

    //  #pragma HLS DATAFLOW //两个一起执行

    u64 lo_r = reverse_bits_64(lo);
    u64 hi_r = reverse_bits_64(hi);

    return (u128(hi_r) << 64) | u128(lo_r);
}

static u128 shr_each_64(u128 x, unsigned s) {
#pragma HLS INLINE off
    u64 lo = (u64)x;
    u64 hi = (u64)(x >> 64);

    
    lo >>= s;
    hi >>= s;

    return (u128(hi) << 64) | u128(lo);
}



// multiplication in GF(2), so no carry chain
// 流水线设计，每个clk迭代一次
static u128 clmul64(u64 a, u64 b) {
// #pragma HLS PIPELINE II=1

#pragma HLS INLINE off
    u128 acc = 0;
    for (int i = 0; i < 64; i++) {
        #pragma HLS UNROLL   // 完全展开，组合逻辑
        if (b[i]) {
            acc ^= (u128(a) << i);
        }
    }
    return acc;
}

// //块写法，尝试增加频率
// static u128 clmul64(u64 a, u64 b) {
// #pragma HLS INLINE off
//     u128 acc = 0;
//     for (int blk = 0; blk < 8; blk++) {
// #pragma HLS PIPELINE II=1
//         u128 part = 0;
//         for (int j = 0; j < 8; j++) {
// #pragma HLS UNROLL
//             int i = blk * 8 + j;
//             if (b[i]) {
//                 part ^= (u128(a) << i);
//             }
//         }
//         acc ^= part;
//     }
//     return acc;
// }


// 组合逻辑，看后续要不要变成pipeline，很有可能成为bottleneck
static u128 reduce_ghash_256_by_64(u64 v0, u64 v1, u64 v2, u64 v3) {
#pragma HLS INLINE 
// #pragma HLS PIPELINE II=1 //尝试流水线
    v1 ^= v3 ^ (v3 << 1) ^ (v3 << 2) ^ (v3 << 7);
    v2 ^= (v3 >> 63) ^ (v3 >> 62) ^ (v3 >> 57);
    v0 ^= v2 ^ (v2 << 1) ^ (v2 << 2) ^ (v2 << 7);
    v1 ^= (v2 >> 63) ^ (v2 >> 62) ^ (v2 >> 57);
    return (u128(v1) << 64) | u128(v0);
}

//GHASH irreducible polynomial: x^128 + x^7 + x^2 + x + 1 


/////////////////////////////////////////////////////////////
// pipelined mul ， improve its throughput 
/////////////////////////////////////////////////////////


static u128 ghash_mul_pipe_half(u128 x, u128 y) {
#pragma HLS INLINE 

    u64 x1 = (u64)(x >> 64);
    u64 x0 = (u64)(x);
    u64 y1 = (u64)(y >> 64);
    u64 y0 = (u64)(y);

    u64 x2 = x0 ^ x1;
    u64 y2 = y0 ^ y1;

    // only 3 carry-less multiplications
    u128 z0 = clmul64(y0, x0);
    u128 z1 = clmul64(y1, x1);
    u128 z2 = clmul64(y2, x2);

    // Karatsuba cross term
    z2 ^= z0 ^ z1;

    // assemble 256-bit product as 4x64-bit words
    u64 v0 = (u64)(z0);
    u64 v1 = (u64)(z0 >> 64) ^ (u64)(z2);
    u64 v2 = (u64)(z1) ^ (u64)(z2 >> 64);
    u64 v3 = (u64)(z1 >> 64);

    return reduce_ghash_256_by_64(v0, v1, v2, v3);
}



static u64 clmul32_base(u32 a, u32 b) {
#pragma HLS INLINE off
    u64 acc = 0;

    for (int blk = 0; blk < 8; blk++) {
#pragma HLS PIPELINE II=1
        u64 part = 0;

        for (int j = 0; j < 4; j++) {
#pragma HLS UNROLL
            int i = blk * 4 + j;
            if (b[i]) {
                part ^= (u64(a) << i);
            }
        }

        acc ^= part;
    }

    return acc;
}

static u128 clmul64_karatsuba32(u64 a, u64 b) {
#pragma HLS INLINE off

    u32 a0 = (u32)a;
    u32 a1 = (u32)(a >> 32);
    u32 b0 = (u32)b;
    u32 b1 = (u32)(b >> 32);

    u32 a2 = a0 ^ a1;
    u32 b2 = b0 ^ b1;

    u64 z0 = clmul32_base(a0, b0);
    u64 z1 = clmul32_base(a1, b1);
    u64 z2 = clmul32_base(a2, b2);

    z2 ^= z0 ^ z1;

    u128 res = 0;
    res ^= (u128)z0;
    res ^= ((u128)z2 << 32);
    res ^= ((u128)z1 << 64);

    return res;
}




static u128 clmul64_serial(u64 a, u64 b) {
#pragma HLS INLINE off
    u128 acc = 0;

    for (int blk = 0; blk < 16; blk++) {
#pragma HLS PIPELINE II=1
        u128 part = 0;

        for (int j = 0; j < 4; j++) {
#pragma HLS UNROLL
            int i = blk * 4 + j;
            if (b[i]) {
                part ^= (u128(a) << i);
            }
        }

        acc ^= part;
    }

    return acc;
}

static u128 ghash_mul_pipe_serial(u128 x, u128 y) {
#pragma HLS INLINE off

    u64 x1 = (u64)(x >> 64);
    u64 x0 = (u64)(x);
    u64 y1 = (u64)(y >> 64);
    u64 y0 = (u64)(y);

    u64 x2 = x0 ^ x1;
    u64 y2 = y0 ^ y1;

    // only 3 serial carry-less multiplications
    u128 z0 = clmul64_serial(y0, x0);
    u128 z1 = clmul64_serial(y1, x1);
    u128 z2 = clmul64_serial(y2, x2);
     

    // Karatsuba cross term
    z2 ^= z0 ^ z1;

    // assemble 256-bit product
    u64 v0 = (u64)(z0);
    u64 v1 = (u64)(z0 >> 64) ^ (u64)(z2);
    u64 v2 = (u64)(z1) ^ (u64)(z2 >> 64);
    u64 v3 = (u64)(z1 >> 64);

    return reduce_ghash_256_by_64(v0, v1, v2, v3);
}




static u128 ghash_mul_pipe_kara2(u128 x, u128 y) {
#pragma HLS INLINE off

    u64 x1 = (u64)(x >> 64);
    u64 x0 = (u64)(x);
    u64 y1 = (u64)(y >> 64);
    u64 y0 = (u64)(y);

    u64 x2 = x0 ^ x1;
    u64 y2 = y0 ^ y1;

    // only 3 serial carry-less multiplications
    
    u128 z0 = clmul64_karatsuba32(y0, x0);
    u128 z1 = clmul64_karatsuba32(y1, x1);
    u128 z2 = clmul64_karatsuba32(y2, x2);

    // Karatsuba cross term
    z2 ^= z0 ^ z1;

    // assemble 256-bit product
    u64 v0 = (u64)(z0);
    u64 v1 = (u64)(z0 >> 64) ^ (u64)(z2);
    u64 v2 = (u64)(z1) ^ (u64)(z2 >> 64);
    u64 v3 = (u64)(z1 >> 64);

    return reduce_ghash_256_by_64(v0, v1, v2, v3);
}

////////////////////////// 3-阶段karaatsuba ///////////////////////////////////////////////////


static u8 clmul4_lut(ap_uint<4> a, ap_uint<4> b) {
#pragma HLS INLINE off

    static const u8 table[256] = {
        // 预计算：clmul4(a, b)
        // index = (a << 4) | b

         // a = 0x0
        0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
        // a = 0x1
        0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07,0x08,0x09,0x0a,0x0b,0x0c,0x0d,0x0e,0x0f,
        // a = 0x2
        0x00,0x02,0x04,0x06,0x08,0x0a,0x0c,0x0e,0x10,0x12,0x14,0x16,0x18,0x1a,0x1c,0x1e,
        // a = 0x3
        0x00,0x03,0x06,0x05,0x0c,0x0f,0x0a,0x09,0x18,0x1b,0x1e,0x1d,0x14,0x17,0x12,0x11,

        // a = 0x4
        0x00,0x04,0x08,0x0c,0x10,0x14,0x18,0x1c,0x20,0x24,0x28,0x2c,0x30,0x34,0x38,0x3c,
        // a = 0x5
        0x00,0x05,0x0a,0x0f,0x14,0x11,0x1e,0x1b,0x28,0x2d,0x22,0x27,0x3c,0x39,0x36,0x33,
        // a = 0x6
        0x00,0x06,0x0c,0x0a,0x18,0x1e,0x14,0x12,0x30,0x36,0x3c,0x3a,0x28,0x2e,0x24,0x22,
        // a = 0x7
        0x00,0x07,0x0e,0x09,0x1c,0x1b,0x12,0x15,0x38,0x3f,0x36,0x31,0x24,0x23,0x2a,0x2d,

        // a = 0x8
        0x00,0x08,0x10,0x18,0x20,0x28,0x30,0x38,0x40,0x48,0x50,0x58,0x60,0x68,0x70,0x78,
        // a = 0x9
        0x00,0x09,0x12,0x1b,0x24,0x2d,0x36,0x3f,0x48,0x41,0x5a,0x53,0x6c,0x65,0x7e,0x77,
        // a = 0xa
        0x00,0x0a,0x14,0x1e,0x28,0x22,0x3c,0x36,0x50,0x5a,0x44,0x4e,0x78,0x72,0x6c,0x66,
        // a = 0xb
        0x00,0x0b,0x16,0x1d,0x2c,0x27,0x3a,0x31,0x58,0x53,0x4e,0x45,0x74,0x7f,0x62,0x69,

        // a = 0xc
        0x00,0x0c,0x18,0x14,0x30,0x3c,0x28,0x24,0x60,0x6c,0x78,0x74,0x50,0x5c,0x48,0x44,
        // a = 0xd
        0x00,0x0d,0x1a,0x17,0x34,0x39,0x2e,0x23,0x68,0x65,0x72,0x7f,0x5c,0x51,0x46,0x4b,
        // a = 0xe
        0x00,0x0e,0x1c,0x12,0x38,0x36,0x24,0x2a,0x70,0x7e,0x6c,0x62,0x48,0x46,0x54,0x5a,
        // a = 0xf
        0x00,0x0f,0x1e,0x11,0x3c,0x33,0x22,0x2d,0x78,0x77,0x66,0x69,0x44,0x4b,0x5a,0x55
    };

#pragma HLS BIND_STORAGE variable=table type=rom_1p impl=lutram

    ap_uint<8> idx = (a, b);
    return table[idx];
}

static u8 clmul4_comb(ap_uint<4> a, ap_uint<4> b) {
#pragma HLS INLINE off
    u8 acc = 0;

    for (int i = 0; i < 4; i++) {
#pragma HLS UNROLL
        if (b[i]) {
            acc ^= (u8(a) << i);
        }
    }

    return acc;
}


static u16 clmul8_partial4(u8 a, u8 b) {
#pragma HLS INLINE off
    u16 acc = 0;
    for (int blk = 0; blk < 2; blk++) {
#pragma HLS PIPELINE II=1
        u16 part = 0;
        for (int j = 0; j < 4; j++) {
#pragma HLS UNROLL
            int i = blk * 4 + j;
            if (b[i]) {
                part ^= (u16(a) << i);
            }
        }
        acc ^= part;
    }
    return acc;
}

static u16 clmul8_karatsuba4(u8 a, u8 b) {
#pragma HLS INLINE off

    ap_uint<4> a0 = a.range(3, 0);
    ap_uint<4> a1 = a.range(7, 4);
    ap_uint<4> b0 = b.range(3, 0);
    ap_uint<4> b1 = b.range(7, 4);

    ap_uint<4> a2 = a0 ^ a1;
    ap_uint<4> b2 = b0 ^ b1;

    u8 z0 = clmul4_lut(a0, b0);
    u8 z1 = clmul4_lut(a1, b1);
    u8 z2 = clmul4_lut(a2, b2);

    // u8 z0 = clmul4_comb(a0, b0);
    // u8 z1 = clmul4_comb(a1, b1);
    // u8 z2 = clmul4_comb(a2, b2);

    z2 ^= z0 ^ z1;

    u16 res = 0;
    res ^= (u16)z0;
    res ^= ((u16)z2 << 4);
    res ^= ((u16)z1 << 8);

    return res;
}

static u32 clmul16_karatsuba8(u16 a, u16 b) {
#pragma HLS INLINE off

    u8 a0 = (u8)a;
    u8 a1 = (u8)(a >> 8);
    u8 b0 = (u8)b;
    u8 b1 = (u8)(b >> 8);

    u8 a2 = a0 ^ a1;
    u8 b2 = b0 ^ b1;

    // u16 z0 = clmul8_partial4(a0, b0); 3阶段karatsuba
    // u16 z1 = clmul8_partial4(a1, b1);
    // u16 z2 = clmul8_partial4(a2, b2);
    u16 z0 = clmul8_karatsuba4(a0, b0); //4阶段karatsuba
    u16 z1 = clmul8_karatsuba4(a1, b1);
    u16 z2 = clmul8_karatsuba4(a2, b2);

    z2 ^= z0 ^ z1;

    u32 res = 0;
    res ^= (u32)z0;
    res ^= ((u32)z2 << 8);
    res ^= ((u32)z1 << 16);

    return res;
}

static u64 clmul32_karatsuba16(u32 a, u32 b) {
#pragma HLS INLINE off

    u16 a0 = (u16)a;
    u16 a1 = (u16)(a >> 16);
    u16 b0 = (u16)b;
    u16 b1 = (u16)(b >> 16);

    u16 a2 = a0 ^ a1;
    u16 b2 = b0 ^ b1;

    u32 z0 = clmul16_karatsuba8(a0, b0);
    u32 z1 = clmul16_karatsuba8(a1, b1);
    u32 z2 = clmul16_karatsuba8(a2, b2);

    z2 ^= z0 ^ z1;

    u64 res = 0;
    res ^= (u64)z0;
    res ^= ((u64)z2 << 16);
    res ^= ((u64)z1 << 32);

    return res;
}

static u128 clmul64_karatsuba(u64 a, u64 b) {
#pragma HLS INLINE off

    u32 a0 = (u32)a;
    u32 a1 = (u32)(a >> 32);
    u32 b0 = (u32)b;
    u32 b1 = (u32)(b >> 32);

    u32 a2 = a0 ^ a1;
    u32 b2 = b0 ^ b1;

    u64 z0 = clmul32_karatsuba16(a0, b0);
    u64 z1 = clmul32_karatsuba16(a1, b1);
    u64 z2 = clmul32_karatsuba16(a2, b2);

    z2 ^= z0 ^ z1;

    u128 res = 0;
    res ^= (u128)z0;
    res ^= ((u128)z2 << 32);
    res ^= ((u128)z1 << 64);

    return res;
}


static u128 ghash_mul_pipe_kara3(u128 x, u128 y) {
#pragma HLS INLINE off

    u64 x1 = (u64)(x >> 64);
    u64 x0 = (u64)(x);
    u64 y1 = (u64)(y >> 64);
    u64 y0 = (u64)(y);

    u64 x2 = x0 ^ x1;
    u64 y2 = y0 ^ y1;

    // only 3 serial carry-less multiplications
    
    u128 z0 = clmul64_karatsuba(y0, x0);
    u128 z1 = clmul64_karatsuba(y1, x1);
    u128 z2 = clmul64_karatsuba(y2, x2);

    // Karatsuba cross term
    z2 ^= z0 ^ z1;

    // assemble 256-bit product
    u64 v0 = (u64)(z0);
    u64 v1 = (u64)(z0 >> 64) ^ (u64)(z2);
    u64 v2 = (u64)(z1) ^ (u64)(z2 >> 64);
    u64 v3 = (u64)(z1 >> 64);

    return reduce_ghash_256_by_64(v0, v1, v2, v3);
}

////////////////////////// 4-阶段karaatsuba ///////////////////////////////////////////////////

static u128 ghash_mul(u128 x, u128 y) {
#pragma HLS INLINE off

    u64 x1 = (u64)(x >> 64);
    u64 x0 = (u64)(x);
    u64 y1 = (u64)(y >> 64);
    u64 y0 = (u64)(y);

    u64 x2 = x0 ^ x1;
    u64 y2 = y0 ^ y1;

    // only 3 serial carry-less multiplications
    
    u128 z0 = clmul64_karatsuba(y0, x0);
    u128 z1 = clmul64_karatsuba(y1, x1);
    u128 z2 = clmul64_karatsuba(y2, x2);

    // Karatsuba cross term
    z2 ^= z0 ^ z1;

    // assemble 256-bit product
    u64 v0 = (u64)(z0);
    u64 v1 = (u64)(z0 >> 64) ^ (u64)(z2);
    u64 v2 = (u64)(z1) ^ (u64)(z2 >> 64);
    u64 v3 = (u64)(z1 >> 64);

    return reduce_ghash_256_by_64(v0, v1, v2, v3);
}

static inline u128 gf_add(u128 a, u128 b) {
#pragma HLS INLINE
    return a ^ b;
}

static inline u128 gf_square(u128 a) {
#pragma HLS INLINE
    return ghash_mul(a, a);
}

static inline u128 gf_one() {
#pragma HLS INLINE
    return (u128)1;
}

static u128 gf_pow_u64(u128 base, u64 exp) {
#pragma HLS INLINE off    //
    u128 result = gf_one();
    u128 cur = base;
    for (int i = 0; i < 64; i++) {
// #pragma HLS PIPELINE II=1   这里不可以pipeline，因为它是前后有关联的数据，强行打流水会让面积爆炸
        if (exp[i]) {
            result = ghash_mul(result, cur);
        }
        cur = gf_square(cur);
    }
    return result;
}

// ============================================================
// GHASH field constants from Rust
// ============================================================

// F::MULTIPLICATIVE_GENERATOR for BinaryField128bGhash
static const u128 GHASH_GENERATOR =
    (((u128)0x494ef99794d5244full) << 64) |
     (u128)0x9152df59d87a9186ull;

// g_c_hi = iterate(g, |g| g.square()).nth(1 << log_bits)
// log_bits = 6 => 64 squarings
static u128 compute_g_c_hi() {
#pragma HLS INLINE off
    u128 g = GHASH_GENERATOR;
    for (int i = 0; i < HEIGHT; i++) {
// #pragma HLS PIPELINE II=1
        g = gf_square(g);
    }
    return g;
}

// ============================================================
// Build root table for BinaryTree::constant_base(log_bits=6, base, exponents)
// Since the full tree root equals base^(exponent[i]) per vertex, we can compute
// the final root directly.
// ============================================================

// static void build_constant_base_root(
//     const u64 exponents[N],
//     u128 base,
//     u128 root_out[N]
// ) {
// #pragma HLS INLINE off
//     for (int i = 0; i < N; i++) {
// // #pragma HLS PIPELINE II=1
//         root_out[i] = gf_pow_u64(base, exponents[i]);
//     }
// }


/// buffer 实现 vs stream实现
static void build_constant_base_root(
    hls::stream<u64> &exponents_stream,   // 输入流：指数
    u128 base,                             // 标量输入
    hls::stream<u128> &root_out_stream     // 输出流：计算结果
) {
#pragma HLS INLINE off
    for (int i = 0; i < N; i++) {
        // 从流中读取一个指数
        u64 exp = exponents_stream.read();
        // 计算 base^exp
        u128 result = gf_pow_u64(base, exp);
        // 将结果写入输出流
        root_out_stream.write(result);
    }
}




// ============================================================
// compute_b_leaves(log_bits, bases=a_root, exponents=b)
// out[z * N + i] = bit z of b[i] ? (a_root[i])^(2^z) : 1
// ============================================================

//buffer vs stream. stream 的优点是可以并行处理，但这里有个小缺点：buffer实现完全照搬rust工程，但是stream为流处理，一个a(x)产出64个leaves，然后进入下一个a(x+1); 但是前者也是一样的逻辑，但是它的存储方式有点奇怪？ 如果要对照rust gold-ref，就用前者，否则就用后者
//
// static void build_b_leaves(
//     const u128 a_root[N],
//     const u64 b_exp[N],
//     u128 b_leaves[B_LEAVES_LEN]
// ) {
// #pragma HLS INLINE off
//     for (int i = 0; i < N; i++) {
// #pragma HLS PIPELINE off
//         u128 cur = a_root[i];
//         u64 exp  = b_exp[i];

//         for (int z = 0; z < HEIGHT; z++) {
// // #pragma HLS PIPELINE II=1
//             bool bit = (bool)((exp >> z) & 1);
//             b_leaves[z * N + i] = bit ? cur : gf_one();
//             cur = gf_square(cur);
//         }
//     }
// }

static void build_b_leaves(
    hls::stream<u128> &a_root_stream,
    hls::stream<u64>  &b_exp_stream,
    hls::stream<u128> &b_leaves_stream
) {
#pragma HLS INLINE off

    for (int i = 0; i < N; i++) {
        u128 cur = a_root_stream.read();
        u64 exp  = b_exp_stream.read();

        for (int z = 0; z < HEIGHT; z++) {
#pragma HLS PIPELINE II=1
            bool bit = (bool)((exp >> z) & 1);
            b_leaves_stream.write(bit ? cur : gf_one());
            cur = gf_square(cur);
        }
    }
}

// ============================================================
// ProdcheckProver::new(k=6, witness=b_leaves)
// Final products layer => b_root
//
// witness length = 2^(n_vars + log_bits) = 2^21
// each reduction halves the front dimension by pairwise product of split halves
// after 6 rounds => length 2^15 = 32768
// ============================================================

//这一套root计算方法对应buffer式存储，也就是rust存储


// static void build_b_root_from_b_leaves(
//     const u128 b_leaves[B_LEAVES_LEN],
//     u128 b_root[N]
// ) {
// #pragma HLS INLINE off

//     static u128 layer0[B_LEAVES_LEN];
//     static u128 layer1[B_LEAVES_LEN / 2];
//     static u128 layer2[B_LEAVES_LEN / 4];
//     static u128 layer3[B_LEAVES_LEN / 8];
//     static u128 layer4[B_LEAVES_LEN / 16];
//     static u128 layer5[B_LEAVES_LEN / 32];
// #pragma HLS BIND_STORAGE variable=layer0 type=ram_2p impl=uram
// #pragma HLS BIND_STORAGE variable=layer1 type=ram_2p impl=uram
// #pragma HLS BIND_STORAGE variable=layer2 type=ram_2p impl=uram
// #pragma HLS BIND_STORAGE variable=layer3 type=ram_2p impl=uram
// #pragma HLS BIND_STORAGE variable=layer4 type=ram_2p impl=uram
// #pragma HLS BIND_STORAGE variable=layer5 type=ram_2p impl=uram

//     for (int i = 0; i < B_LEAVES_LEN; i++) {
// #pragma HLS PIPELINE II=1
//         layer0[i] = b_leaves[i];
//     }

//     // 2^21 -> 2^20
//     for (int i = 0; i < (B_LEAVES_LEN / 2); i++) {
// #pragma HLS PIPELINE II=1
//         layer1[i] = ghash_mul(layer0[i], layer0[i + (B_LEAVES_LEN / 2)]);
//     }

//     // 2^20 -> 2^19
//     for (int i = 0; i < (B_LEAVES_LEN / 4); i++) {
// #pragma HLS PIPELINE II=1
//         layer2[i] = ghash_mul(layer1[i], layer1[i + (B_LEAVES_LEN / 4)]);
//     }

//     // 2^19 -> 2^18
//     for (int i = 0; i < (B_LEAVES_LEN / 8); i++) {
// #pragma HLS PIPELINE II=1
//         layer3[i] = ghash_mul(layer2[i], layer2[i + (B_LEAVES_LEN / 8)]);
//     }

//     // 2^18 -> 2^17
//     for (int i = 0; i < (B_LEAVES_LEN / 16); i++) {
// #pragma HLS PIPELINE II=1
//         layer4[i] = ghash_mul(layer3[i], layer3[i + (B_LEAVES_LEN / 16)]);
//     }

//     // 2^17 -> 2^16
//     for (int i = 0; i < (B_LEAVES_LEN / 32); i++) {
// #pragma HLS PIPELINE II=1
//         layer5[i] = ghash_mul(layer4[i], layer4[i + (B_LEAVES_LEN / 32)]);
//     }

//     // 2^16 -> 2^15 = b_root
//     for (int i = 0; i < N; i++) {
// #pragma HLS PIPELINE II=1
//         b_root[i] = ghash_mul(layer5[i], layer5[i + N]);
//     }
// }

//这一套root计算方法对应流式存储，也就是我们自己的存储结构

static void build_b_root_from_b_leaves(
    hls::stream<u128> &b_leaves_stream,
    hls::stream<u128> &b_root_stream
) {
#pragma HLS INLINE off

    for (int i = 0; i < N; i++) {
        u128 acc = gf_one();
        for (int z = 0; z < HEIGHT; z++) {
#pragma HLS PIPELINE II=1
            u128 leaf = b_leaves_stream.read();
            acc = ghash_mul(acc, leaf);
        }
        b_root_stream.write(acc);
    }
}

// ============================================================
// c_root = c_lo.root * c_hi.root
// ============================================================

// static void build_c_root(
//     const u128 clo_root[N],
//     const u128 chi_root[N],
//     u128 c_root[N]
// ) {
// #pragma HLS INLINE off
//     for (int i = 0; i < N; i++) {
// #pragma HLS PIPELINE II=1
//         c_root[i] = ghash_mul(clo_root[i], chi_root[i]);
//     }
// }

//改成流式结构
static void build_c_root(
    hls::stream<u128> &clo_root_stream,
    hls::stream<u128> &chi_root_stream,
    hls::stream<u128> &c_root_stream
) {
#pragma HLS INLINE off
    for (int i = 0; i < N; i++) {
#pragma HLS PIPELINE II=1
        u128 clo = clo_root_stream.read();
        u128 chi = chi_root_stream.read();
        c_root_stream.write(ghash_mul(clo, chi));
    }
}

static u64 read_axis64(hls::stream<axis64_t>& s) {
#pragma HLS INLINE
    axis64_t v = s.read();
    return (u64)v.data;
}

static void write_axis128(hls::stream<axis128_t>& s, u128 x) {
#pragma HLS INLINE
    axis128_t v;
    v.data = (ap_uint<128>)x;
    s.write(v);
}

//复制stream
static void fork_u128_stream(
    hls::stream<u128> &in_stream,
    hls::stream<u128> &out1_stream,
    hls::stream<u128> &out2_stream
) {
#pragma HLS INLINE off
    for (int i = 0; i < N; i++) {
#pragma HLS PIPELINE II=1
        u128 v = in_stream.read();
        out1_stream.write(v);
        out2_stream.write(v);
    }
}

//通用长度
static void fork_u128_stream_len(  
    hls::stream<u128> &in_stream,
    hls::stream<u128> &out1_stream,
    hls::stream<u128> &out2_stream,
    int len
) {
#pragma HLS INLINE off
    for (int i = 0; i < len; i++) {
#pragma HLS PIPELINE II=1
        u128 v = in_stream.read();
        out1_stream.write(v);
        out2_stream.write(v);
    }
}

static void load_inputs(
    hls::stream<axis64_t> &a_in,
    hls::stream<axis64_t> &b_in,
    hls::stream<u64> &a_exp_stream,
    hls::stream<u64> &b_exp_stream
) {
#pragma HLS INLINE off
    for (int i = 0; i < N; i++) {
#pragma HLS PIPELINE II=1
        a_exp_stream.write(read_axis64(a_in));
        b_exp_stream.write(read_axis64(b_in));
    }
}

static void load_inputs4(
    hls::stream<axis64_t> &a_in,
    hls::stream<axis64_t> &b_in,
    hls::stream<axis64_t> &clo_in,
    hls::stream<axis64_t> &chi_in,
    hls::stream<u64> &a_exp_stream,
    hls::stream<u64> &b_exp_stream,
    hls::stream<u64> &clo_exp_stream,
    hls::stream<u64> &chi_exp_stream
) {
#pragma HLS INLINE off
    for (int i = 0; i < N; i++) {
#pragma HLS PIPELINE II=1
        a_exp_stream.write(read_axis64(a_in));
        b_exp_stream.write(read_axis64(b_in));
        clo_exp_stream.write(read_axis64(clo_in));
        chi_exp_stream.write(read_axis64(chi_in));
    }
}

static u128 read_axis128(hls::stream<axis128_t>& s) {
#pragma HLS INLINE
    axis128_t v = s.read();
    return (u128)v.data;
}

static void write_u128_stream_to_axis(
    hls::stream<u128> &in_stream,
    hls::stream<axis128_t> &out_axis,
    int len
) {
#pragma HLS INLINE off
    for (int i = 0; i < len; i++) {
#pragma HLS PIPELINE II=1
        write_axis128(out_axis, in_stream.read());
    }
}



// ============================================================
// Phase 3 array-based reference HLS core
// External challenges are provided by caller.
// No transcript / no batch_coeff / no round-proof output.
// This computes only the final Phase3Output values.
// ============================================================

struct RoundEvals2Scalar {
    u128 y1;
    u128 yinf;
};

struct QuadCoeffs {
    // c0 + c1*X + c2*X^2
    u128 c0, c1, c2;
};

static inline u128 gf_zero() {
#pragma HLS INLINE
    return (u128)0;
}

static inline u128 gf_sub(u128 a, u128 b) {
#pragma HLS INLINE
    // characteristic 2
    return a ^ b;
}

static inline u128 gf_mul(u128 a, u128 b) {
#pragma HLS INLINE
    return ghash_mul(a, b);
}

static inline u128 eq_one_var(u128 x, u128 alpha) {
#pragma HLS INLINE
    // In characteristic 2:
    // eq(X, alpha) = 1 + alpha + X
    return gf_add(gf_add(gf_one(), alpha), x);
}

static inline u128 poly2_eval(const QuadCoeffs &q, u128 x) {
#pragma HLS INLINE
    // c0 + c1*x + c2*x^2
    u128 x2 = gf_mul(x, x);
    return gf_add(q.c0, gf_add(gf_mul(q.c1, x), gf_mul(q.c2, x2)));
}

static inline QuadCoeffs interpolate_eq_deg2(RoundEvals2Scalar ev, u128 sum, u128 alpha) {
#pragma HLS INLINE
    // Rust:
    // y0 = (sum - y1 * alpha) * (1 - alpha)^(-1)
    // In char2, 1-alpha = 1+alpha
    u128 one_minus_alpha = gf_add(gf_one(), alpha);
    u128 y0_num = gf_sub(sum, gf_mul(ev.y1, alpha));

    // Need inverse of one_minus_alpha in GF(2^128)
    // Use Fermat/invert if you already have one; here use square/mul exponentiation
    // inverse_or_zero(x) = x^(2^128-2)
    auto gf_inv_or_zero = [](u128 a) -> u128 {
#pragma HLS INLINE off
        if (a == 0) return 0;

        // exponentiate to 2^128 - 2 using square-and-multiply over 128 bits
        // exp = (2^128 - 2) = 0xFF..FE
        u128 result = gf_one();
        u128 cur = a;

        // bits 127..1 are 1, bit0 is 0
        for (int i = 127; i >= 0; i--) {
#pragma HLS PIPELINE II=1
            result = gf_square(result);
            bool bit = (i != 0); // all ones except LSB
            if (bit) result = gf_mul(result, cur);
        }
        return result;
    };

    u128 y0 = gf_mul(y0_num, gf_inv_or_zero(one_minus_alpha));

    // degree-2 interpolation:
    // c0 = y0
    // c2 = yinf
    // c1 = y1 - y0 - yinf
    QuadCoeffs q;
    q.c0 = y0;
    q.c2 = ev.yinf;
    q.c1 = gf_sub(ev.y1, gf_add(y0, ev.yinf));
    return q;
}

// Build eq tensor for the first m coordinates in point[].
// out length = 2^m.
static void build_eq_tensor_prefix(const u128 point[N_VARS], int m, u128 *out) {
#pragma HLS INLINE off
    int len = 1 << m;

    for (int i = 0; i < len; i++) {
#pragma HLS PIPELINE II=1
        out[i] = 0;
    }
    out[0] = gf_one();

    int cur = 1;
    for (int k = 0; k < m; k++) {
        u128 r = point[k];
        u128 one_minus_r = gf_add(gf_one(), r);
        for (int i = cur - 1; i >= 0; i--) {
#pragma HLS PIPELINE II=1
            u128 oldv = out[i];
            out[i]       = gf_mul(oldv, one_minus_r);
            out[i + cur] = gf_mul(oldv, r);
        }
        cur <<= 1;
    }
}

// Fold one multilinear in place along highest variable.
// len must be power-of-two, representing 2^m values.
// new length becomes len/2.
static void fold_highest_var_inplace_scalar(u128 *table, int len, u128 challenge) {
#pragma HLS INLINE off
    int half = len >> 1;
    for (int i = 0; i < half; i++) {
#pragma HLS PIPELINE II=1
        u128 v0 = table[i];
        u128 v1 = table[i + half];
        // v0 + (v1 - v0) * r ; in char2, - = +
        table[i] = gf_add(v0, gf_mul(gf_add(v1, v0), challenge));
    }
}

// Materialize the 64 selector columns b_i(x) from b_exponents.
// selector_cols[bit][row] in {0,1} embedded in GF(2^128)
static void build_selector_columns(
    const u64 b_exponents[N],
    u128 selector_cols[HEIGHT][N]
) {
#pragma HLS INLINE off
    for (int row = 0; row < N; row++) {
        u64 word = b_exponents[row];
        for (int bit = 0; bit < HEIGHT; bit++) {
#pragma HLS PIPELINE II=1
            bool b = (bool)((word >> bit) & 1);
            selector_cols[bit][row] = b ? gf_one() : gf_zero();
        }
    }
}

// One execute-step of SelectorMlecheckProver for one claim i.
// Inputs:
//   point = twisted_points[i]
//   sum   = current claim value
//   selected table length = 2^m
//   selector table length = 2^m
static QuadCoeffs selector_execute_one_claim(
    const u128 point[N_VARS],
    int m,
    u128 sum,
    const u128 *selected,
    const u128 *selector
) {
#pragma HLS INLINE off
    // Need eq over first m-1 coordinates
    static u128 eq_tensor[1 << (N_VARS - 1)];
#pragma HLS BIND_STORAGE variable=eq_tensor type=ram_2p impl=uram

    build_eq_tensor_prefix(point, m - 1, eq_tensor);

    int half = 1 << (m - 1);
    RoundEvals2Scalar ev;
    ev.y1 = gf_zero();
    ev.yinf = gf_zero();

    for (int idx = 0; idx < half; idx++) {
#pragma HLS PIPELINE II=1
        u128 eqi = eq_tensor[idx];

        u128 s0 = selected[idx];
        u128 s1 = selected[idx + half];
        u128 b0 = selector[idx];
        u128 b1 = selector[idx + half];

        u128 s_inf = gf_add(s0, s1);
        u128 b_inf = gf_add(b0, b1);

        // Rust:
        // y1   += eq_i * (b1 * (s1 - 1) + 1)
        // yinf += eq_i * b_inf * s_inf
        u128 term1 = gf_add(gf_mul(b1, gf_add(s1, gf_one())), gf_one());
        ev.y1   = gf_add(ev.y1,   gf_mul(eqi, term1));
        ev.yinf = gf_add(ev.yinf, gf_mul(gf_mul(eqi, b_inf), s_inf));
    }

    u128 alpha = point[m - 1];
    return interpolate_eq_deg2(ev, sum, alpha);
}

// One execute-step of quadratic c_root prover.
// composition(a,b)=a*b ; infinity same
static QuadCoeffs quadratic_execute_product(
    const u128 point[N_VARS],
    int m,
    u128 sum,
    const u128 *a,
    const u128 *b
) {
#pragma HLS INLINE off
    static u128 eq_tensor[1 << (N_VARS - 1)];
#pragma HLS BIND_STORAGE variable=eq_tensor type=ram_2p impl=uram

    build_eq_tensor_prefix(point, m - 1, eq_tensor);

    int half = 1 << (m - 1);
    RoundEvals2Scalar ev;
    ev.y1 = gf_zero();
    ev.yinf = gf_zero();

    for (int idx = 0; idx < half; idx++) {
#pragma HLS PIPELINE II=1
        u128 eqi = eq_tensor[idx];

        u128 a0 = a[idx];
        u128 a1 = a[idx + half];
        u128 b0 = b[idx];
        u128 b1 = b[idx + half];

        u128 a_inf = gf_add(a0, a1);
        u128 b_inf = gf_add(b0, b1);

        ev.y1   = gf_add(ev.y1,   gf_mul(gf_mul(eqi, a1), b1));
        ev.yinf = gf_add(ev.yinf, gf_mul(gf_mul(eqi, a_inf), b_inf));
    }

    u128 alpha = point[m - 1];
    return interpolate_eq_deg2(ev, sum, alpha);
}

// ============================================================
// Phase 4 constants
// ============================================================

static const int PHASE4_DEPTHS = LOG_BITS - 1;  // 5
static const int TOTAL_LAYER_TABLES_PER_FAMILY = 62; // 2+4+8+16+32

// prefix offset for each depth:
// depth0 -> 0
// depth1 -> 2
// depth2 -> 6
// depth3 -> 14
// depth4 -> 30
static int phase4_depth_offset(int depth) {
#pragma HLS INLINE
    int off = 0;
    for (int d = 0; d < depth; d++) {
#pragma HLS UNROLL
        off += (2 << d);
    }
    return off;
}

// Return pointer to the concat-ordered table:
// [a_l][c_lo_l][c_hi_l]
static u128* phase4_concat_table_ptr(
    u128 *a_layers_work,
    u128 *c_lo_layers_work,
    u128 *c_hi_layers_work,
    int depth,
    int concat_idx
) {
#pragma HLS INLINE
    int num_each = 2 << depth;
    int off = phase4_depth_offset(depth);

    if (concat_idx < num_each) {
        return a_layers_work + (off + concat_idx) * N;
    } else if (concat_idx < 2 * num_each) {
        return c_lo_layers_work + (off + (concat_idx - num_each)) * N;
    } else {
        return c_hi_layers_work + (off + (concat_idx - 2 * num_each)) * N;
    }
}

// ============================================================
// One execute-step for one pair in Phase 4
// This is exactly quadratic product mlecheck on one pair of tables.
// point is fixed across all pairs within one depth.
// ============================================================

static QuadCoeffs phase4_execute_one_pair(
    const u128 point[N_VARS],
    int m,
    u128 sum,
    const u128 *table_a,
    const u128 *table_b
) {
#pragma HLS INLINE off
    return quadratic_execute_product(point, m, sum, table_a, table_b);
}
// ============================================================
// Phase 5 HLS core
// External challenges are provided by caller.
// No transcript / no round-proof / no batch_coeff generation.
// Computes final Phase5Output numerically.
// ============================================================

// --------------------------------------------
// Helpers for Phase 5
// --------------------------------------------

// pointer layout for:
// [a_layer(64)][c_lo_layer(64)][c_hi_layer(64)][a0][b0]
static u128* phase5_concat_table_ptr(
    u128 *a_layer_work,
    u128 *c_lo_layer_work,
    u128 *c_hi_layer_work,
    u128 *a0_work,
    u128 *b0_work,
    int concat_idx
) {
#pragma HLS INLINE
    if (concat_idx < HEIGHT) {
        return a_layer_work + concat_idx * N;
    } else if (concat_idx < 2 * HEIGHT) {
        return c_lo_layer_work + (concat_idx - HEIGHT) * N;
    } else if (concat_idx < 3 * HEIGHT) {
        return c_hi_layer_work + (concat_idx - 2 * HEIGHT) * N;
    } else if (concat_idx == 3 * HEIGHT) {
        return a0_work;
    } else {
        return b0_work;
    }
}

// Build one binary column table from bit_offset of exponents.
// Equivalent to two_valued_field_buffer(bit_offset, exponents, [0,1])
static void build_binary_bit_column(
    const u64 exponents[N],
    int bit_offset,
    u128 out_table[N]
) {
#pragma HLS INLINE off
    for (int i = 0; i < N; i++) {
#pragma HLS PIPELINE II=1
        bool bit = (bool)((exponents[i] >> bit_offset) & 1);
        out_table[i] = bit ? gf_one() : gf_zero();
    }
}

// Evaluate one bit-column multilinear at a point.
// Equivalent to:
//   eq_ind_partial_eval(point) dotted with selector(bit_offset, exponents)
static u128 eval_bit_column_at_point(
    const u64 exponents[N],
    int bit_offset,
    const u128 point[N_VARS]
) {
#pragma HLS INLINE off
    static u128 eq_tensor[N];
#pragma HLS BIND_STORAGE variable=eq_tensor type=ram_2p impl=uram

    build_eq_tensor_prefix(point, N_VARS, eq_tensor);

    u128 acc = gf_zero();
    for (int i = 0; i < N; i++) {
#pragma HLS PIPELINE II=1
        bool bit = (bool)((exponents[i] >> bit_offset) & 1);
        if (bit) {
            acc = gf_add(acc, eq_tensor[i]);
        }
    }
    return acc;
}

// Evaluate all 64 bit-columns of b_exponents at a final point.
// Numerically this matches RerandMlecheckProver finish values under the same
// externally supplied final evaluation point.
static void eval_all_64_bit_columns_at_point(
    const u64 exponents[N],
    const u128 point[N_VARS],
    u128 out[HEIGHT]
) {
#pragma HLS INLINE off
    static u128 eq_tensor[N];
#pragma HLS BIND_STORAGE variable=eq_tensor type=ram_2p impl=uram

    build_eq_tensor_prefix(point, N_VARS, eq_tensor);

    for (int bit = 0; bit < HEIGHT; bit++) {
#pragma HLS UNROLL
        out[bit] = gf_zero();
    }

    for (int i = 0; i < N; i++) {
#pragma HLS PIPELINE II=1
        u64 word = exponents[i];
        u128 eqi = eq_tensor[i];

        for (int bit = 0; bit < HEIGHT; bit++) {
#pragma HLS UNROLL
            if ((word >> bit) & 1) {
                out[bit] = gf_add(out[bit], eqi);
            }
        }
    }
}

// One execute-step for one pair in phase5 bivariate part.
// Same quadratic product mlecheck as phase4.
static QuadCoeffs phase5_execute_one_pair(
    const u128 point[N_VARS],
    int m,
    u128 sum,
    const u128 *table_a,
    const u128 *table_b
) {
#pragma HLS INLINE off
    return quadratic_execute_product(point, m, sum, table_a, table_b);
}

// ============================================================
// Top
//
// Inputs:
//   a_c_eval_point_in[15]         : phase4_eval_point
//   a_evals_in[32]                : phase4 a_evals
//   c_lo_evals_in[32]             : phase4 c_lo_evals
//   c_hi_evals_in[32]             : phase4 c_hi_evals
//
//   a_layer_work                  : final widest layer of a, 64 tables * N
//   c_lo_layer_work               : final widest layer of c_lo, 64 tables * N
//   c_hi_layer_work               : final widest layer of c_hi, 64 tables * N
//
//   b_exponents                   : raw b words
//   a_exponents                   : raw a words
//   c_lo_exponents                : raw c_lo words
//
//   round_challenges_all[15]      : externally supplied batch-prove challenges
//
// Outputs:
//   phase5_eval_point_out[15]
//   scaled_a_c_exponent_evals_out[192]   = 64 a + 64 c_lo + 64 c_hi
//   b_exponent_evals_out[64]
//   a_0_eval_out[1]
//   b_0_eval_out[1]
//   c_lo_0_eval_out[1]
//
// Notes:
//   - This is a numeric kernel like your phase4_core_m_axi.
//   - It does NOT emit transcript/round proofs.
//   - For the rerand branches, we use the final eval point to obtain the same
//     finish() outputs numerically.
// ============================================================

extern "C" {
void phase5_core_m_axi(
    const u128 a_c_eval_point_in[N_VARS],

    const u128 a_evals_in[32],
    const u128 c_lo_evals_in[32],
    const u128 c_hi_evals_in[32],

    u128 *a_layer_work,       // length = 64 * N
    u128 *c_lo_layer_work,    // length = 64 * N
    u128 *c_hi_layer_work,    // length = 64 * N

    const u64 b_exponents[N],
    const u64 a_exponents[N],
    const u64 c_lo_exponents[N],

    const u128 round_challenges_all[N_VARS],

    u128 phase5_eval_point_out[N_VARS],
    u128 scaled_a_c_exponent_evals_out[192],
    u128 b_exponent_evals_out[HEIGHT],
    u128 a_0_eval_out[1],
    u128 b_0_eval_out[1],
    u128 c_lo_0_eval_out[1]
) {
#pragma HLS INTERFACE ap_ctrl_hs port=return

#pragma HLS INTERFACE mode=m_axi port=a_layer_work        offset=slave depth=2097152
#pragma HLS INTERFACE mode=m_axi port=c_lo_layer_work     offset=slave depth=2097152
#pragma HLS INTERFACE mode=m_axi port=c_hi_layer_work     offset=slave depth=2097152

#pragma HLS INTERFACE mode=m_axi port=a_c_eval_point_in   offset=slave depth=15
#pragma HLS INTERFACE mode=m_axi port=a_evals_in          offset=slave depth=32
#pragma HLS INTERFACE mode=m_axi port=c_lo_evals_in       offset=slave depth=32
#pragma HLS INTERFACE mode=m_axi port=c_hi_evals_in       offset=slave depth=32

#pragma HLS INTERFACE mode=m_axi port=b_exponents         offset=slave depth=32768
#pragma HLS INTERFACE mode=m_axi port=a_exponents         offset=slave depth=32768
#pragma HLS INTERFACE mode=m_axi port=c_lo_exponents      offset=slave depth=32768

#pragma HLS INTERFACE mode=m_axi port=round_challenges_all offset=slave depth=15

#pragma HLS INTERFACE mode=m_axi port=phase5_eval_point_out         offset=slave depth=15
#pragma HLS INTERFACE mode=m_axi port=scaled_a_c_exponent_evals_out offset=slave depth=192
#pragma HLS INTERFACE mode=m_axi port=b_exponent_evals_out          offset=slave depth=64
#pragma HLS INTERFACE mode=m_axi port=a_0_eval_out                  offset=slave depth=1
#pragma HLS INTERFACE mode=m_axi port=b_0_eval_out                  offset=slave depth=1
#pragma HLS INTERFACE mode=m_axi port=c_lo_0_eval_out               offset=slave depth=1

#pragma HLS INTERFACE s_axilite port=return bundle=control

    // --------------------------------------------
    // local mutable state
    // --------------------------------------------

    u128 cur_eval_point[N_VARS];
#pragma HLS ARRAY_PARTITION variable=cur_eval_point complete

    // claims for the bivariate side:
    // [a_evals(32), c_lo_evals(32), c_hi_evals(32), c_lo_0_eval_init]
    u128 cur_evals[97];
    u128 next_evals[194];
#pragma HLS ARRAY_PARTITION variable=cur_evals cyclic factor=16
#pragma HLS ARRAY_PARTITION variable=next_evals cyclic factor=16

    static u128 a0_work[N];
    static u128 b0_work[N];
#pragma HLS BIND_STORAGE variable=a0_work type=ram_2p impl=uram
#pragma HLS BIND_STORAGE variable=b0_work type=ram_2p impl=uram

    u128 final_b_evals[HEIGHT];
#pragma HLS ARRAY_PARTITION variable=final_b_evals complete

    // --------------------------------------------
    // init eval point
    // --------------------------------------------
    for (int i = 0; i < N_VARS; i++) {
#pragma HLS PIPELINE II=1
        cur_eval_point[i] = a_c_eval_point_in[i];
    }

    // --------------------------------------------
    // init claims from phase4 output
    // --------------------------------------------
    for (int i = 0; i < 32; i++) {
#pragma HLS PIPELINE II=1
        cur_evals[i]       = a_evals_in[i];
        cur_evals[32 + i]  = c_lo_evals_in[i];
        cur_evals[64 + i]  = c_hi_evals_in[i];
    }

    // Build a_0 and b_0 tables
    build_binary_bit_column(a_exponents, 0, a0_work);
    build_binary_bit_column(b_exponents, 0, b0_work);

    // Initial c_lo_0 evaluation at a_c_eval_point.
    // This is the exact Rust:
    //   let c_lo_0_eval = evaluate(c_lo bit0 column, a_c_eval_point)
    u128 c_lo_0_eval_init = eval_bit_column_at_point(c_lo_exponents, 0, a_c_eval_point_in);
    cur_evals[96] = c_lo_0_eval_init;

    // --------------------------------------------
    // 15 rounds over the bivariate side:
    // pairs =
    //   32 pairs from a_layer
    //   32 pairs from c_lo_layer
    //   32 pairs from c_hi_layer
    //   1 pair  from (a_0, b_0)
    //
    // total pairs = 97
    // total tables = 194
    // --------------------------------------------
    int cur_len = N;

    for (int round = 0; round < N_VARS; round++) {
        int m = N_VARS - round;
        u128 challenge = round_challenges_all[round];

        // execute on all 97 pairs
        for (int p = 0; p < 97; p++) {
#pragma HLS LOOP_TRIPCOUNT min=97 max=97
            int t0 = 2 * p;
            int t1 = 2 * p + 1;

            u128 *table_a = phase5_concat_table_ptr(
                a_layer_work, c_lo_layer_work, c_hi_layer_work, a0_work, b0_work, t0
            );
            u128 *table_b = phase5_concat_table_ptr(
                a_layer_work, c_lo_layer_work, c_hi_layer_work, a0_work, b0_work, t1
            );

            QuadCoeffs q = phase5_execute_one_pair(
                cur_eval_point,
                m,
                cur_evals[p],
                table_a,
                table_b
            );

            cur_evals[p] = poly2_eval(q, challenge);
        }

        // fold all 194 tables
        for (int t = 0; t < 194; t++) {
#pragma HLS LOOP_TRIPCOUNT min=194 max=194
            u128 *table = phase5_concat_table_ptr(
                a_layer_work, c_lo_layer_work, c_hi_layer_work, a0_work, b0_work, t
            );
            fold_highest_var_inplace_scalar(table, cur_len, challenge);
        }

        cur_len >>= 1;
    }

    // --------------------------------------------
    // Final eval point = reversed challenges
    // This matches batch_prove() returning reversed challenges.
    // --------------------------------------------
    for (int i = 0; i < N_VARS; i++) {
#pragma HLS PIPELINE II=1
        phase5_eval_point_out[i] = round_challenges_all[N_VARS - 1 - i];
        cur_eval_point[i]        = phase5_eval_point_out[i];
    }

    // --------------------------------------------
    // Finish bivariate side:
    // multilinear_evals =
    //   [a_layer(64), c_lo_layer(64), c_hi_layer(64), a_0, b_0]
    //
    // Rust then:
    //   b_0_eval = pop()
    //   a_0_eval = pop()
    //   remaining 192 = scaled_a_c_exponent_evals
    // --------------------------------------------
    for (int t = 0; t < 194; t++) {
#pragma HLS LOOP_TRIPCOUNT min=194 max=194
        u128 *table = phase5_concat_table_ptr(
            a_layer_work, c_lo_layer_work, c_hi_layer_work, a0_work, b0_work, t
        );
        next_evals[t] = table[0];
    }

    for (int i = 0; i < 192; i++) {
#pragma HLS PIPELINE II=1
        scaled_a_c_exponent_evals_out[i] = next_evals[i];
    }

    a_0_eval_out[0] = next_evals[192];
    b_0_eval_out[0] = next_evals[193];

    // --------------------------------------------
    // Rerand branches:
    //
    // Rust outputs:
    //   c_lo_0_eval     = c_lo_0_rerand_prover.finish()[0]
    //   b_exponent_evals = b_rerand_prover.finish()
    //
    // Numerically, with externally provided final challenges, this equals
    // evaluating the corresponding 1-bit multilinears at phase5_eval_point.
    // --------------------------------------------
    c_lo_0_eval_out[0] = eval_bit_column_at_point(c_lo_exponents, 0, cur_eval_point);
    eval_all_64_bit_columns_at_point(b_exponents, cur_eval_point, final_b_evals);

    for (int bit = 0; bit < HEIGHT; bit++) {
#pragma HLS PIPELINE II=1
        b_exponent_evals_out[bit] = final_b_evals[bit];
    }
}
}