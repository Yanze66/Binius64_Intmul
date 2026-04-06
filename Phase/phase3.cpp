#include <ap_int.h>
#include <stdint.h>
#include <hls_stream.h>
#include <ap_axi_sdata.h>
#include <ap_int.h>


using u8   = ap_uint<8>;
using u16  = ap_uint<16>;
using u32 =  ap_uint<32>;
using u64  = ap_uint<64>;
using u128 = ap_uint<128>;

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
#pragma HLS INLINE //
    u64 r = 0;
    for (int i = 0; i < 64; i++) {
#pragma HLS UNROLL //不要用流水，就一个周期
// #pragma HLS PIPELINE II=1 // 流水，64个周期，面积更大，追求吞吐率
        r[63 - i] = x[i];
    }
    return r;
}


static u128 reverse_bits_each_64(u128 x) {
#pragma HLS INLINE
    u64 lo = (u64)x;
    u64 hi = (u64)(x >> 64);

    //  #pragma HLS DATAFLOW //两个一起执行

    u64 lo_r = reverse_bits_64(lo);
    u64 hi_r = reverse_bits_64(hi);

    return (u128(hi_r) << 64) | u128(lo_r);
}

static u128 shr_each_64(u128 x, unsigned s) {
#pragma HLS INLINE
    u64 lo = (u64)x;
    u64 hi = (u64)(x >> 64);

    
    lo >>= s;
    hi >>= s;

    return (u128(hi) << 64) | u128(lo);
}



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
#pragma HLS INLINE off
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




static void write_axis128(hls::stream<axis128_t>& s, u128 x) {
#pragma HLS INLINE
    axis128_t v;
    v.data = (ap_uint<128>)x;
    s.write(v);
}



static u128 read_axis128(hls::stream<axis128_t>& s) {
#pragma HLS INLINE
    axis128_t v = s.read();
    return (u128)v.data;
}



// ============================================================
// Phase 3 array-based  HLS core
// 以rust reference 为参考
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
    // characteristic 2 等价于add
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
#pragma HLS INLINE off
    // return c0 + c1*x + c2*x^2

    // u128 x2 = gf_mul(x, x);
    // return gf_add(q.c0, gf_add(gf_mul(q.c1, x), gf_mul(q.c2, x2)));

    u128 t = gf_mul(q.c2, x);             // first multiplication
    t = gf_mul(gf_add(q.c1, t), x);       // second multiplication (reuses same multiplier)
    return gf_add(q.c0, t);               // final addition

}

static inline u128 gf_zero_or_inverse(u128 a) {
#pragma HLS INLINE off
    if (a == 0) return 0;

    // exponentiate to 2^128 - 2 using square-and-multiply over 128 bits
    // exp = (2^128 - 2) = 0xFF..FE
    u128 result = gf_one();
    u128 cur = a;
    // bits 127..1 are 1, bit0 is 0
    for (int i = 127; i >= 0; i--) {
    // #pragma HLS PIPELINE II=1
        result = gf_square(result);
        bool bit = (i != 0); // all ones except LSB
        if (bit) result = gf_mul(result, cur);
    }
    return result;
    
}


//已知二次多项式的值，求解系数
static inline QuadCoeffs interpolate_eq_deg2(RoundEvals2Scalar ev, u128 sum, u128 alpha) {
#pragma HLS INLINE off
    // Rust:
    // y0 = (sum - y1 * alpha) * (1 - alpha)^(-1)
    
    u128 one_minus_alpha = gf_add(gf_one(), alpha);
    u128 y0_num = gf_sub(sum, gf_mul(ev.y1, alpha));


    u128 y0 = gf_mul(y0_num, gf_zero_or_inverse(one_minus_alpha));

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

// eq(x,v) =====> f(a) = \prod_{x}  f(x) eq(x,a). 这里先准备好全部的权重 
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
#pragma HLS PIPELINE 
            u128 oldv = out[i];
            out[i]       = gf_mul(oldv, one_minus_r);
            out[i + cur] = gf_mul(oldv, r);
        }
        cur <<= 1;
    }
}

// Fold one multilinear in place along highest variable.

// v0 = table[i]; v1 = table[i + half];
// 
// table[i] = v0 + (v1 - v0) * r;    
// 折叠操作，或者说在对某个变量插值,二进制域 v1-v0 = v1+v0

static void fold_highest_var_inplace_scalar(const  u128  * __restrict table, u128 * __restrict table2, int len, u128 challenge) {
#pragma HLS INLINE off
    int half = len >> 1;
    for (int i = 0; i < half; i++) {
#pragma HLS PIPELINE II=3
#pragma HLS DEPENDENCE variable=table inter false
#pragma HLS DEPENDENCE variable=table2 inter false
        u128 v0 = table[i];
        u128 v1 = table[i + half];
        // v0 + (v1 - v0) * r ; in char2, - = +
        u128 temp1 = gf_add(v0,v1); //pipelined 
        u128 temp2 = gf_mul(temp1, challenge);
        table2[i] = gf_add(temp2, v0);

        // table[i] = gf_add(v0, gf_mul(gf_add(v1, v0), challenge));
    }
}

// Materialize the 64 selector columns b_i(x) from b_exponents.
// selector_cols[bit][row] in {0,1} embedded in GF(2^128)
// 把32768表变成   64个32768 column表 
static void build_selector_columns(
    const u64 b_exponents[N],
    u128 selector_cols[HEIGHT][N]
) {
#pragma HLS INLINE off
    for (int row = 0; row < N; row++) {
        u64 word = b_exponents[row];
        for (int bit = 0; bit < HEIGHT; bit++) {
// #pragma HLS PIPELINE II=4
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
    int m, //变量个数
    u128 sum,
    const u128 *selected, //table A
    const u128 *selector
) {
#pragma HLS INLINE off
#pragma HLS ALLOCATION function instances=gf_mul limit=4
#pragma HLS ALLOCATION function instances=ghash_mul limit=2
    // Need eq over first m-1 coordinates
    static u128 eq_tensor[1 << (N_VARS - 1)];
#pragma HLS BIND_STORAGE variable=eq_tensor type=ram_2p impl=uram

    build_eq_tensor_prefix(point, m - 1, eq_tensor);

    int half = 1 << (m - 1);
    RoundEvals2Scalar ev;
    ev.y1 = gf_zero();
    ev.yinf = gf_zero();

    for (int idx = 0; idx < half; idx++) {
#pragma HLS PIPELINE 
        u128 eqi = eq_tensor[idx];

        u128 s0 = selected[idx];
        u128 s1 = selected[idx + half];
        u128 b0 = selector[idx];
        u128 b1 = selector[idx + half];

        u128 s_inf = gf_add(s0, s1);
        u128 b_inf = gf_add(b0, b1);

        // ================Rust:======================//
        // y1   += eq_i * (b1 * (s1 - 1) + 1)
        // yinf += eq_i * b_inf * s_inf
        //============================================//
        // u128 term1 = gf_add(gf_mul(b1, gf_add(s1, gf_one())), gf_one());
        // ev.y1   = gf_add(ev.y1,   gf_mul(eqi, term1));
        // ev.yinf = gf_add(ev.yinf, gf_mul(gf_mul(eqi, b_inf), s_inf));
        u128 s1m1  = gf_add(s1, gf_one());
        u128 mul_a = gf_mul(b1, s1m1);
        u128 term1 = gf_add(mul_a, gf_one());

        u128 mul_b = gf_mul(eqi, term1);
        ev.y1 = gf_add(ev.y1, mul_b);

        u128 mul_c = gf_mul(eqi, b_inf);
        u128 mul_d = gf_mul(mul_c, s_inf);
        ev.yinf = gf_add(ev.yinf, mul_d);
    }

    u128 alpha = point[m - 1];
    return interpolate_eq_deg2(ev, sum, alpha); //1 mul
}



static QuadCoeffs selector_execute_one_claim_opt(
    const u128 point[N_VARS],
    int m, //变量个数
    u128 sum,
    const u128 *selected, //table A
    const u128 *selector
) {
#pragma HLS INLINE off
#pragma HLS ALLOCATION function instances=gf_mul limit=4
// #pragma HLS ALLOCATION function instances=ghash_mul limit=4
    // Need eq over first m-1 coordinates
    static u128 eq_tensor[1 << (N_VARS - 1)];
#pragma HLS BIND_STORAGE variable=eq_tensor type=ram_2p impl=uram

    // build_eq_tensor_prefix(point, m - 1, eq_tensor);
    int len = 1 << (m-1);

    for (int i = 0; i < len; i++) {
    #pragma HLS PIPELINE II=1
        eq_tensor[i] = 0;
    }
    eq_tensor[0] = gf_one();

    int cur = 1;
    for (int k = 0; k < (m-1); k++) {
        u128 r = point[k];
        u128 one_minus_r = gf_add(gf_one(), r);
        for (int i = cur - 1; i >= 0; i--) {
// #pragma HLS PIPELINE 
            u128 oldv = eq_tensor[i];
            eq_tensor[i]       = gf_mul(oldv, one_minus_r);
            eq_tensor[i + cur] = gf_mul(oldv, r);
        }
        cur <<= 1;
    }


    int half = 1 << (m - 1);
    RoundEvals2Scalar ev;
    ev.y1 = gf_zero();
    ev.yinf = gf_zero();

    for (int idx = 0; idx < half; idx++) {
// #pragma HLS PIPELINE 
        u128 eqi = eq_tensor[idx];

        u128 s0 = selected[idx];
        u128 s1 = selected[idx + half];
        u128 b0 = selector[idx];
        u128 b1 = selector[idx + half];

        u128 s_inf = gf_add(s0, s1);
        u128 b_inf = gf_add(b0, b1);

        // ================Rust:======================//
        // y1   += eq_i * (b1 * (s1 - 1) + 1)
        // yinf += eq_i * b_inf * s_inf
        //============================================//
        // u128 term1 = gf_add(gf_mul(b1, gf_add(s1, gf_one())), gf_one());
        // ev.y1   = gf_add(ev.y1,   gf_mul(eqi, term1));
        // ev.yinf = gf_add(ev.yinf, gf_mul(gf_mul(eqi, b_inf), s_inf));
        u128 s1m1  = gf_add(s1, gf_one());
        u128 mul_a = gf_mul(b1, s1m1);
        u128 term1 = gf_add(mul_a, gf_one());

        u128 mul_b = gf_mul(eqi, term1);
        ev.y1 = gf_add(ev.y1, mul_b);

        u128 mul_c = gf_mul(eqi, b_inf);
        u128 mul_d = gf_mul(mul_c, s_inf);
        ev.yinf = gf_add(ev.yinf, mul_d);
    }

    u128 alpha = point[m - 1];
    // return interpolate_eq_deg2(ev, sum, alpha); //1 mul
    u128 one_minus_alpha = gf_add(gf_one(), alpha);
    u128 y0_num = gf_sub(sum, gf_mul(ev.y1, alpha));



    // exponentiate to 2^128 - 2 using square-and-multiply over 128 bits
    // exp = (2^128 - 2) = 0xFF..FE
    u128 result = gf_one();
    u128 cur_res = one_minus_alpha;
    // bits 127..1 are 1, bit0 is 0
    for (int i = 127; i >= 0; i--) {
    // #pragma HLS PIPELINE II=1
        result = gf_mul(result,result);
        bool bit = (i != 0); // all ones except LSB
        if (bit) result = gf_mul(result, cur_res);
    }


    u128 y0 = gf_mul(y0_num, result);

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
    return interpolate_eq_deg2(ev, sum, alpha); // 1 mul
}

// ============================================================
// Top function
// ============================================================

extern "C" {
void phase3_core_array(
    const u128 twisted_points[HEIGHT][N_VARS],
    const u128 twisted_values[HEIGHT],
    const u128 selector_table_in[N],
    const u64  b_exponents[N],
    const u128 c_lo_root_in[N],
    const u128 c_hi_root_in[N],
    const u128 c_eval_point[N_VARS],
    const u128 c_root_eval_in,
    const u128 round_challenges[N_VARS],

    u128 phase3_eval_point_out[N_VARS],
    u128 b_exponent_evals_out[HEIGHT],
    u128 selector_eval_out[1],
    u128 c_lo_root_eval_out[1],
    u128 c_hi_root_eval_out[1]
) {
#pragma HLS INTERFACE ap_ctrl_hs port=return
#pragma HLS INTERFACE mode=m_axi port=twisted_points       offset=slave  depth=960
#pragma HLS INTERFACE mode=m_axi port=twisted_values       offset=slave  depth=64
#pragma HLS INTERFACE mode=m_axi port=selector_table_in    offset=slave  depth=32768
#pragma HLS INTERFACE mode=m_axi port=b_exponents          offset=slave  depth=32768
#pragma HLS INTERFACE mode=m_axi port=c_lo_root_in         offset=slave  depth=32768
#pragma HLS INTERFACE mode=m_axi port=c_hi_root_in         offset=slave  depth=32768
#pragma HLS INTERFACE mode=m_axi port=c_eval_point         offset=slave  depth=15
#pragma HLS INTERFACE mode=m_axi port=round_challenges     offset=slave  depth=15

#pragma HLS INTERFACE mode=m_axi port=phase3_eval_point_out offset=slave depth=15
#pragma HLS INTERFACE mode=m_axi port=b_exponent_evals_out  offset=slave depth=64
#pragma HLS INTERFACE mode=m_axi port=selector_eval_out     offset=slave  depth=1
#pragma HLS INTERFACE mode=m_axi port=c_lo_root_eval_out    offset=slave  depth=1
#pragma HLS INTERFACE mode=m_axi port=c_hi_root_eval_out    offset=slave  depth=1
#pragma HLS INTERFACE s_axilite port=return 

    // -----------------------------
    // Local mutable copies
    // -----------------------------
    static u128 selected_buf0[N];
    static u128 selected_buf1[N];
    static u128 clo_buf0[N];
    static u128 clo_buf1[N];
    static u128 chi_buf0[N];
    static u128 chi_buf1[N];
        static u128 selector_cols[HEIGHT][N]; //可以暂时不要这块大表格，影响表现
    #pragma HLS BIND_STORAGE variable=selected_buf0 type=ram_2p impl=uram
    #pragma HLS BIND_STORAGE variable=selected_buf1 type=ram_2p impl=uram
    #pragma HLS BIND_STORAGE variable=clo_buf0      type=ram_2p impl=uram
    #pragma HLS BIND_STORAGE variable=clo_buf1      type=ram_2p impl=uram
    #pragma HLS BIND_STORAGE variable=chi_buf0      type=ram_2p impl=uram
    #pragma HLS BIND_STORAGE variable=chi_buf1      type=ram_2p impl=uram
    #pragma HLS BIND_STORAGE variable=selector_cols type=ram_2p impl=uram

    u128 selector_claim_sums[HEIGHT];
    #pragma HLS ARRAY_PARTITION variable=selector_claim_sums complete

    #pragma HLS ALLOCATION function instances=gf_mul limit=3

    u128 c_root_sum = c_root_eval_in;

    // copy tables
    for (int i = 0; i < N; i++) {
        #pragma HLS PIPELINE II=3
            selected_buf0[i] = selector_table_in[i];
            clo_buf0[i]      = c_lo_root_in[i];
            chi_buf0[i]      = c_hi_root_in[i];
        }
    u128 *selected_src = selected_buf0;
    u128 *selected_dst = selected_buf1;
    u128 *clo_src      = clo_buf0;
    u128 *clo_dst      = clo_buf1;
    u128 *chi_src      = chi_buf0;
    u128 *chi_dst      = chi_buf1;
    // initialize selector claim sums from twisted claim values
    for (int i = 0; i < HEIGHT; i++) {
        #pragma HLS UNROLL
        selector_claim_sums[i] = twisted_values[i];
    }

    // materialize 64 selector bit-columns
    build_selector_columns(b_exponents, selector_cols);

    // -----------------------------
    // 15 rounds
    // -----------------------------
    int cur_len = N; // 2^15

    for (int round = 0; round < N_VARS; round++) {
        int m = N_VARS - round; // current variables remaining
        u128 challenge = round_challenges[round];

        // ----- selector prover execute/fold for 64 claims -----
        // for (int bit = 0; bit < HEIGHT; bit++) {
        //     // #pragma HLS UNROLL factor=4 //bit column都是独立的，可以并行操作 //用于验证 twisted的正确性,如果不验证的话，直接计算也没问题
        //     QuadCoeffs q = selector_execute_one_claim_opt(
        //         twisted_points[bit],
        //         m,
        //         selector_claim_sums[bit],
        //         selected_table,
        //         selector_cols[bit]
        //     );
        //     selector_claim_sums[bit] = poly2_eval(q, challenge);
        // }

        // fold selected table
        fold_highest_var_inplace_scalar(selected_src, selected_dst, cur_len, challenge);
        // fold all 64 selector columns
        for (int bit = 0; bit < HEIGHT; bit++) {
            fold_highest_var_inplace_scalar(selector_cols[bit],selector_cols[bit], cur_len, challenge);
        }

        // ----- c_root quadratic prover execute/fold -----
        {   // 打开这个用于生成croot, 不打开也行
            // QuadCoeffs q = quadratic_execute_product(
            //     c_eval_point,
            //     m,
            //     c_root_sum,
            //     c_lo_table,
            //     c_hi_table
            // );
            // c_root_sum = poly2_eval(q, challenge);

            fold_highest_var_inplace_scalar(clo_src,clo_dst, cur_len, challenge);
            fold_highest_var_inplace_scalar(chi_src,chi_dst, cur_len, challenge);
        }

        cur_len >>= 1;
        u128 *tmp;
        tmp = selected_src; selected_src = selected_dst; selected_dst = tmp;
        tmp = clo_src;      clo_src      = clo_dst;      clo_dst      = tmp;
        tmp = chi_src;      chi_src      = chi_dst;      chi_dst      = tmp;
    }

    // -----------------------------
    // Final outputs
    // -----------------------------
    // batch_prove reverses challenges at the end
    for (int i = 0; i < N_VARS; i++) {
#pragma HLS PIPELINE II=1
        phase3_eval_point_out[i] = round_challenges[N_VARS - 1 - i];
    }

    for (int bit = 0; bit < HEIGHT; bit++) {
#pragma HLS PIPELINE II=1
        b_exponent_evals_out[bit] = selector_cols[bit][0];
    }

    selector_eval_out[0]  = selected_buf1[0];
    c_lo_root_eval_out[0] = clo_buf1[0];
    c_hi_root_eval_out[0] = chi_buf1[0];
}
}