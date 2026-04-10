#include <ap_int.h>
#include <ap_axi_sdata.h>
#include <hls_stream.h>

#include <cctype>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <limits.h>

using u128 = ap_uint<128>;
typedef ap_axiu<128, 0, 0, 0> axis128_t;

static const int TEST_LEN = 32768;

extern "C" void gf_mul_benchmark_top(
    hls::stream<axis128_t> &b_leaves_in,
    hls::stream<axis128_t> &point_in,
    hls::stream<axis128_t> &b_leaves_evals_out
);

static const char* A_FILE =
    "/home/yzwu/Desktop/Binius_intmul_reduct/gf_mul/a_in.txt";

static const char* B_FILE =
    "/home/yzwu/Desktop/Binius_intmul_reduct/gf_mul/b_in.txt";

static const char* GOLDEN_FILE =
    "/home/yzwu/Desktop/Binius_intmul_reduct/gf_mul/c_out.txt";

static const char* DUT_OUT_FILE =
    "/home/yzwu/Desktop/Binius_intmul_reduct/gf_mul/c_out_dut.txt";

static void print_cwd() {
    char buf[PATH_MAX];
    if (getcwd(buf, sizeof(buf)) != nullptr) {
        std::cout << "[TB] current working directory = " << buf << "\n";
    }
}

static std::string trim(const std::string& s) {
    size_t l = 0;
    while (l < s.size() && std::isspace((unsigned char)s[l])) l++;
    size_t r = s.size();
    while (r > l && std::isspace((unsigned char)s[r - 1])) r--;
    return s.substr(l, r - l);
}

static bool starts_with_hex_index_line(const std::string& line) {
    if (line.empty()) return false;
    size_t i = 0;
    while (i < line.size() && std::isdigit((unsigned char)line[i])) i++;
    if (i == 0) return false;
    while (i < line.size() && std::isspace((unsigned char)line[i])) i++;
    return (i + 2 <= line.size() &&
            line[i] == '0' &&
            (line[i + 1] == 'x' || line[i + 1] == 'X'));
}

static bool parse_hex_u128(const std::string& hex_str, u128& value) {
    std::string s = hex_str;
    if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        s = s.substr(2);
    }

    if (s.empty()) return false;

    value = 0;
    for (char c : s) {
        ap_uint<4> nibble = 0;

        if (c >= '0' && c <= '9') {
            nibble = ap_uint<4>(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            nibble = ap_uint<4>(c - 'a' + 10);
        } else if (c >= 'A' && c <= 'F') {
            nibble = ap_uint<4>(c - 'A' + 10);
        } else {
            return false;
        }

        value <<= 4;
        value |= u128(nibble);
    }
    return true;
}

static bool parse_index_hex_u128_line(const std::string& line, int& idx, u128& value) {
    std::stringstream ss(line);
    std::string idx_str, hex_str;
    if (!(ss >> idx_str >> hex_str)) return false;

    try {
        idx = std::stoi(idx_str);
    } catch (...) {
        return false;
    }

    return parse_hex_u128(hex_str, value);
}

static bool load_u128_file_fixed_len(const std::string& path, u128* out, int len) {
    std::ifstream fin(path);
    if (!fin) {
        std::cerr << "ERROR: cannot open file: " << path << "\n";
        return false;
    }

    std::string line;
    int count = 0;

    while (std::getline(fin, line)) {
        line = trim(line);
        if (!starts_with_hex_index_line(line)) continue;

        int idx_dummy = -1;
        u128 val = 0;
        if (!parse_index_hex_u128_line(line, idx_dummy, val)) continue;

        out[count] = val;
        count++;
        if (count == len) break;
    }

    if (count < len) {
        std::cerr << "ERROR: file " << path
                  << " only contains " << count
                  << " values, expected " << len << "\n";
        return false;
    }

    return true;
}

static std::string u128_to_hex(u128 x) {
    uint64_t hi = (uint64_t)(x >> 64);
    uint64_t lo = (uint64_t)(x);
    std::ostringstream oss;
    oss << "0x"
        << std::hex << std::setfill('0')
        << std::setw(16) << hi
        << std::setw(16) << lo;
    return oss.str();
}

static bool dump_u128_array_to_txt(const std::string& path, const u128* arr, int len) {
    std::ofstream fout(path);
    if (!fout) {
        std::cerr << "ERROR: cannot open output file: " << path << "\n";
        return false;
    }

    fout << "index\thex_value\n";
    for (int i = 0; i < len; i++) {
        fout << i << "\t" << u128_to_hex(arr[i]) << "\n";
    }
    return true;
}

int main() {
    print_cwd();

    static u128 a_host[TEST_LEN];
    static u128 b_host[TEST_LEN];
    static u128 golden[TEST_LEN];
    static u128 dut_out[TEST_LEN];

    if (!load_u128_file_fixed_len(A_FILE, a_host, TEST_LEN)) return 1;
    if (!load_u128_file_fixed_len(B_FILE, b_host, TEST_LEN)) return 1;
    if (!load_u128_file_fixed_len(GOLDEN_FILE, golden, TEST_LEN)) return 1;

    hls::stream<axis128_t> a_in("a_in");
    hls::stream<axis128_t> b_in("b_in");
    hls::stream<axis128_t> c_out("c_out");

    // 直接写 A
    for (int i = 0; i < TEST_LEN; i++) {
        axis128_t tmp;
        tmp.data = a_host[i];
        a_in.write(tmp);
    }

    // 直接写 B
    for (int i = 0; i < TEST_LEN; i++) {
        axis128_t tmp;
        tmp.data = b_host[i];
        b_in.write(tmp);
    }

    gf_mul_benchmark_top(a_in, b_in, c_out);

    int out_count = 0;
    for (int i = 0; i < TEST_LEN; i++) {
        if (c_out.empty()) {
            std::cerr << "[TB] ERROR: output stream empty at i = " << i << "\n";
            break;
        }
        axis128_t tmp = c_out.read();
        dut_out[i] = (u128)tmp.data;
        out_count++;
    }

    if (!dump_u128_array_to_txt(DUT_OUT_FILE, dut_out, out_count)) return 2;

    if (out_count != TEST_LEN) {
        std::cerr << "[TB] FAIL: DUT produced " << out_count
                  << " outputs, expected " << TEST_LEN << "\n";
        std::cerr << "[TB] wrote partial DUT outputs to: " << DUT_OUT_FILE << "\n";
        return 1;
    }

    int err_cnt = 0;
    std::cout << "\n== compare with golden ==\n";
    for (int i = 0; i < TEST_LEN; i++) {
        if (dut_out[i] != golden[i]) {
            err_cnt++;
            std::cout << "Mismatch at index " << i << "\n";
            std::cout << "  A      = " << u128_to_hex(a_host[i]) << "\n";
            std::cout << "  B      = " << u128_to_hex(b_host[i]) << "\n";
            std::cout << "  DUT    = " << u128_to_hex(dut_out[i]) << "\n";
            std::cout << "  GOLDEN = " << u128_to_hex(golden[i]) << "\n";
        }
    }

    std::cout << "\n== dut out first 10 ==\n";
    for (int i = 0; i < 10; i++) {
        std::cout << i << "\t" << u128_to_hex(dut_out[i]) << "\n";
    }

    std::cout << "\n== golden first 10 ==\n";
    for (int i = 0; i < 10; i++) {
        std::cout << i << "\t" << u128_to_hex(golden[i]) << "\n";
    }

    std::cout << "\n[TB] wrote DUT outputs to:\n  " << DUT_OUT_FILE << "\n";

    if (err_cnt == 0) {
        std::cout << "[TB] PASS: all " << TEST_LEN << " outputs match golden.\n";
        return 0;
    } else {
        std::cout << "[TB] FAIL: " << err_cnt << " mismatches out of " << TEST_LEN << ".\n";
        return 1;
    }
}