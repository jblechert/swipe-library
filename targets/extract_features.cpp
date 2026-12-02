/**
 * extract_features - run honorable_sturgeon encoder on synthetic trajectories.
 *
 * Reads a binary trajectory file (from 04_gen_training_data.py) and writes
 * encoder features (log_emissions, coefficients, lambda) to a binary cache
 * for use by the Python DFSMN decoder training script.
 *
 * Input binary format (from 04_gen_training_data.py):
 *   uint32_t N
 *   For each sample:
 *     uint32_t word_len; char[word_len] word     (UTF-8)
 *     uint32_t let_len;  char[let_len] letters   (ASCII swipe letters)
 *     uint32_t T=64
 *     float[T] x;  float[T] y
 *
 * Output binary format (read by 05_train_decoder.py):
 *   uint32_t N
 *   uint32_t K_layout   (26 for QWERTZ)
 *   uint32_t T_enc      (32, encoder output length)
 *   uint32_t C          (64, coeff_dim)
 *   For each sample:
 *     uint32_t word_len; char[word_len] word
 *     float[T_enc * (K_layout+1)] log_emit   (sliced to K+1=27 from max_keys+1=65)
 *     float[T_enc * C]            coef
 *     float[T_enc]                lam
 *
 * Build: included in make host via CMakeLists.txt.
 * Usage:
 *   ./extract_features <encoder.pte> <input.bin> <output.bin> [--num-threads N]
 */

#include "swipe_decoder/encoder.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>

using namespace swipe_decoder;

// QWERTZ key positions (matches 04_gen_training_data.py KEY_POSITIONS)
// Sorted alphabetically by letter to match QWERTZ_LETTERS in Python
static void build_qwertz_layout(int max_keys,
                                  std::vector<float>& layout_keys_flat,   // [max_keys, 2]
                                  std::vector<char>& layout_mask_bytes)   // [max_keys], non-zero = active
{
    // All 26 letters with QWERTZ positions
    struct KeyPos { char ch; float cx, cy; };
    static const KeyPos qwertz[] = {
        // Row 0: qwertzuiop
        {'q', 0.05f, 1.f/6.f}, {'w', 0.15f, 1.f/6.f}, {'e', 0.25f, 1.f/6.f},
        {'r', 0.35f, 1.f/6.f}, {'t', 0.45f, 1.f/6.f}, {'z', 0.55f, 1.f/6.f},
        {'u', 0.65f, 1.f/6.f}, {'i', 0.75f, 1.f/6.f}, {'o', 0.85f, 1.f/6.f},
        {'p', 0.95f, 1.f/6.f},
        // Row 1: asdfghjkl
        {'a', 0.10f, 0.5f}, {'s', 0.20f, 0.5f}, {'d', 0.30f, 0.5f},
        {'f', 0.40f, 0.5f}, {'g', 0.50f, 0.5f}, {'h', 0.60f, 0.5f},
        {'j', 0.70f, 0.5f}, {'k', 0.80f, 0.5f}, {'l', 0.90f, 0.5f},
        // Row 2: yxcvbnm
        {'y', 0.20f, 5.f/6.f}, {'x', 0.30f, 5.f/6.f}, {'c', 0.40f, 5.f/6.f},
        {'v', 0.50f, 5.f/6.f}, {'b', 0.60f, 5.f/6.f}, {'n', 0.70f, 5.f/6.f},
        {'m', 0.80f, 5.f/6.f},
    };
    // Sort alphabetically to match Python QWERTZ_LETTERS = sorted(...)
    struct KeyPos sorted[26];
    std::copy(qwertz, qwertz + 26, sorted);
    std::sort(sorted, sorted + 26, [](const KeyPos& a, const KeyPos& b){ return a.ch < b.ch; });

    layout_keys_flat.assign(max_keys * 2, 0.0f);
    layout_mask_bytes.assign(max_keys, 0);

    for (int i = 0; i < 26; i++) {
        layout_keys_flat[i * 2 + 0] = sorted[i].cx;
        layout_keys_flat[i * 2 + 1] = sorted[i].cy;
        layout_mask_bytes[i] = 1;
    }
}

static void write_u32(std::ofstream& f, uint32_t v) {
    f.write(reinterpret_cast<const char*>(&v), 4);
}
static void write_floats(std::ofstream& f, const float* data, size_t n) {
    f.write(reinterpret_cast<const char*>(data), n * sizeof(float));
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr,
            "Usage: extract_features <encoder.pte> <input.bin> <output.bin> [--threads N]\n");
        return 1;
    }

    const char* encoder_path = argv[1];
    const char* input_path   = argv[2];
    const char* output_path  = argv[3];
    int num_threads = 1;
    for (int a = 4; a < argc - 1; a++) {
        if (strcmp(argv[a], "--threads") == 0) num_threads = atoi(argv[a+1]);
    }

    // Load encoder
    SwipeEncoder encoder;
    if (!encoder.load(encoder_path, num_threads)) {
        fprintf(stderr, "Failed to load encoder: %s\n", encoder_path);
        return 1;
    }

    const int T_in  = encoder.input_length();   // 64
    const int T_enc = encoder.output_length();  // 32
    const int Kmax  = encoder.max_keys();       // 64
    const int C     = encoder.coeff_dim();      // 64
    const int Kp1   = 27;                       // 26 QWERTZ letters + blank
    const int K_lay = 26;

    fprintf(stderr, "Encoder: T_in=%d T_enc=%d Kmax=%d C=%d\n", T_in, T_enc, Kmax, C);
    assert(T_in == 64 && T_enc == 32 && C == 64);

    // Build layout
    std::vector<float> layout_keys;
    std::vector<char>  layout_mask_bytes;
    build_qwertz_layout(Kmax, layout_keys, layout_mask_bytes);
    std::unique_ptr<bool[]> layout_mask(new bool[Kmax]);
    for (int i = 0; i < Kmax; i++) layout_mask[i] = (layout_mask_bytes[i] != 0);

    // Allocate encoder output buffers
    std::vector<float> log_emit_full((size_t)T_enc * (Kmax + 1));
    std::vector<float> coeff_buf((size_t)T_enc * C);
    std::vector<float> lambda_buf((size_t)T_enc);

    // Sliced emissions [T_enc, K_lay+1=27]
    std::vector<float> emit_sliced((size_t)T_enc * Kp1);

    // Open input
    std::ifstream fin(input_path, std::ios::binary);
    if (!fin) { fprintf(stderr, "Cannot open: %s\n", input_path); return 1; }

    uint32_t N; fin.read(reinterpret_cast<char*>(&N), 4);
    fprintf(stderr, "Processing %u samples...\n", N);

    // Open output
    std::ofstream fout(output_path, std::ios::binary);
    if (!fout) { fprintf(stderr, "Cannot open output: %s\n", output_path); return 1; }

    // Write header
    write_u32(fout, N);
    write_u32(fout, (uint32_t)K_lay);
    write_u32(fout, (uint32_t)T_enc);
    write_u32(fout, (uint32_t)C);

    // features input [1, 2, T_in] = [2, T_in] interleaved as [2*T_in]
    std::vector<float> features(2 * T_in);

    for (uint32_t i = 0; i < N; i++) {
        // Read word
        uint32_t wlen; fin.read(reinterpret_cast<char*>(&wlen), 4);
        std::string word(wlen, '\0');
        fin.read(&word[0], wlen);

        // Read letters (skip)
        uint32_t llen; fin.read(reinterpret_cast<char*>(&llen), 4);
        fin.seekg(llen, std::ios::cur);

        // Read trajectory
        uint32_t T_path; fin.read(reinterpret_cast<char*>(&T_path), 4);
        assert(T_path == 64);
        std::vector<float> xs(T_path), ys(T_path);
        fin.read(reinterpret_cast<char*>(xs.data()), T_path * 4);
        fin.read(reinterpret_cast<char*>(ys.data()), T_path * 4);

        // Build features tensor [2, T]: row 0 = x, row 1 = y
        for (int t = 0; t < (int)T_path; t++) {
            features[t]           = xs[t];          // x-channel
            features[T_in + t]    = ys[t];          // y-channel
        }

        // Run encoder
        bool ok = encoder.forward(
            features.data(),
            layout_keys.data(),
            layout_mask.get(),
            log_emit_full.data(),
            coeff_buf.data(),
            lambda_buf.data()
        );

        if (!ok) {
            fprintf(stderr, "Encoder forward failed at sample %u\n", i);
            // Write zeros
            std::fill(emit_sliced.begin(), emit_sliced.end(), 0.0f);
            std::fill(coeff_buf.begin(), coeff_buf.end(), 0.0f);
            std::fill(lambda_buf.begin(), lambda_buf.end(), 0.0f);
        } else {
            // Slice log_emit_full [T_enc, Kmax+1] to [T_enc, Kp1=27]
            // The first K_lay=26 positions are our QWERTZ letters (alphabetically sorted)
            // Position K_lay is unused padding, position Kmax is the blank token
            // We want positions [0..K_lay-1] (letters) + [Kmax] (blank) -> 27 values
            for (int t = 0; t < T_enc; t++) {
                const float* src = &log_emit_full[t * (Kmax + 1)];
                float* dst = &emit_sliced[t * Kp1];
                // First 26: letter emissions
                std::memcpy(dst, src, K_lay * sizeof(float));
                // Position 26: blank (from position Kmax=64)
                dst[K_lay] = src[Kmax];
            }
        }

        // Write output sample
        write_u32(fout, wlen);
        fout.write(word.c_str(), wlen);
        write_floats(fout, emit_sliced.data(),  (size_t)T_enc * Kp1);
        write_floats(fout, coeff_buf.data(),    (size_t)T_enc * C);
        write_floats(fout, lambda_buf.data(),   (size_t)T_enc);

        if ((i + 1) % 10000 == 0) {
            fprintf(stderr, "  %u/%u (%.1f%%)\n", i + 1, N, 100.0f * (i + 1) / N);
        }
    }

    fprintf(stderr, "Done. Wrote %u samples to %s\n", N, output_path);
    return 0;
}
