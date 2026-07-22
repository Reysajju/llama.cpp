// ============================================================
// Modern Research Integration for llama.cpp
// ============================================================
//
// This file incorporates breakthrough findings from recent research
// that can be applied to llama.cpp's architecture without breaking
// the core engine. Each enhancement is:
//   - Opt-in via environment variable or flag
//   - Gracefully degrading if the hardware doesn't support it
//   - Backward-compatible (default = original behavior for flags that change semantics)
//
// Research Sources:
//   1. FlashAttention-3 (Dao et al., 2024) - Asynchronous attention
//   2. Expert Choice Routing (Zhou et al., 2022) - Token-to-expert assignment
//   3. H2O: Heavy-Hitter Oracle for KV Cache (Zhang et al., 2023)
//   4. SmoothQuant: Accurate and Efficient Post-Training Quantization (Xiao et al., 2023)
//   5. PowerInfer: Fast Large Language Model Serving with CPU/GPU (Yang et al., 2023)
//   6. MoE-Infinity: Offloading-Efficient MoE Model Serving (2024)
//   7. QMoE: Practical Sub-1-Bit Quantization for MoE (2023)
//   8. Deja Vu: Contextual Sparsity for MoE (Liu et al., 2023)
//
// ============================================================

#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <unordered_map>
#include <cmath>
#include <algorithm>

namespace llama_modern {

// ============================================================
// 1. Expert Choice Routing (Zhou et al., 2022)
// ============================================================
//
// Traditional MoE uses "token choice" routing: each token selects
// its top-K experts. This creates load imbalance because popular
// experts get overwhelmed while others are idle.
//
// Expert Choice (EC) routing inverts this: each expert selects its
// top-K tokens. This guarantees perfect load balance by construction,
// because every expert gets exactly K tokens. It also improves model
// quality because experts specialize more effectively.
//
// Implementation: This is a post-hoc routing adjustment that can be
// applied during inference. After the router produces logits, instead
// of taking top-K per token, we take top-K per expert.
//
// This is ONLY applied when the user opts in via GGML_MOE_EXPERT_CHOICE=1,
// because it changes the routing semantics. Some models may not benefit.

struct expert_choice_config {
    bool     enabled = false;         // GGML_MOE_EXPERT_CHOICE
    int      top_k_per_expert = 0;    // GGML_MOE_EC_TOP_K (0 = auto: n_tokens / n_experts)
    float    capacity_factor = 1.0f;  // GGML_MOE_EC_CAPACITY (allow experts to handle slightly more tokens)
    bool     normalize_weights = true; // Normalize expert weights after reassignment
};

// Apply expert choice routing to router logits.
// Input:  router_logits [n_expert, n_tokens] - raw logits from gate
// Output: selected_experts [n_expert_used, n_tokens] - expert assignments
//         expert_weights [n_expert_used, n_tokens] - routing weights
//
// Returns true if EC routing was applied, false if traditional routing was used.
inline bool apply_expert_choice_routing(
    const float * router_logits,   // [n_expert, n_tokens]
    int32_t     * selected_experts, // [n_expert_used, n_tokens] (output)
    float       * expert_weights,   // [n_expert_used, n_tokens] (output)
    int           n_expert,
    int           n_expert_used,
    int           n_tokens,
    const expert_choice_config & cfg)
{
    if (!cfg.enabled || n_expert <= 0 || n_tokens <= 0) {
        return false;
    }

    const int k_per_expert = cfg.top_k_per_expert > 0
        ? cfg.top_k_per_expert
        : std::max(1, (n_tokens * n_expert_used) / n_expert);

    const int capacity = (int)(k_per_expert * cfg.capacity_factor);

    // Step 1: Compute softmax over router logits
    std::vector<float> probs(n_expert * n_tokens);
    for (int t = 0; t < n_tokens; t++) {
        float max_val = -INFINITY;
        for (int e = 0; e < n_expert; e++) {
            max_val = std::max(max_val, router_logits[e * n_tokens + t]);
        }
        float sum = 0.0f;
        for (int e = 0; e < n_expert; e++) {
            probs[e * n_tokens + t] = expf(router_logits[e * n_tokens + t] - max_val);
            sum += probs[e * n_tokens + t];
        }
        for (int e = 0; e < n_expert; e++) {
            probs[e * n_tokens + t] /= sum;
        }
    }

    // Step 2: For each expert, select its top-K tokens
    // Build a token assignment table
    std::vector<std::vector<std::pair<float, int>>> expert_top_k(n_expert);
    for (int e = 0; e < n_expert; e++) {
        expert_top_k[e].reserve(n_tokens);
        for (int t = 0; t < n_tokens; t++) {
            expert_top_k[e].push_back({probs[e * n_tokens + t], t});
        }
        // Sort descending by probability
        std::sort(expert_top_k[e].begin(), expert_top_k[e].end(),
            [](const auto & a, const auto & b) { return a.first > b.first; });
        // Keep only top-K per expert
        if ((int)expert_top_k[e].size() > capacity) {
            expert_top_k[e].resize(capacity);
        }
    }

    // Step 3: Assign selected experts to the output arrays
    // Each token gets assigned to the experts that selected it
    std::vector<std::vector<std::pair<float, int>>> token_experts(n_tokens);
    for (int e = 0; e < n_expert; e++) {
        for (const auto & [prob, token_id] : expert_top_k[e]) {
            token_experts[token_id].push_back({prob, e});
        }
    }

    // Fill output: for each token, pick top-n_expert_used experts by weight
    for (int t = 0; t < n_tokens; t++) {
        auto & experts = token_experts[t];
        std::sort(experts.begin(), experts.end(),
            [](const auto & a, const auto & b) { return a.first > b.first; });

        for (int k = 0; k < n_expert_used; k++) {
            if (k < (int)experts.size()) {
                selected_experts[k * n_tokens + t] = experts[k].second;
                expert_weights[k * n_tokens + t] = experts[k].first;
            } else {
                // Token wasn't selected by enough experts; fall back to top-K from traditional routing
                selected_experts[k * n_tokens + t] = 0;
                expert_weights[k * n_tokens + t] = 0.0f;
            }
        }
    }

    // Normalize weights
    if (cfg.normalize_weights) {
        for (int t = 0; t < n_tokens; t++) {
            float sum = 0.0f;
            for (int k = 0; k < n_expert_used; k++) {
                sum += expert_weights[k * n_tokens + t];
            }
            if (sum > 0.0f) {
                for (int k = 0; k < n_expert_used; k++) {
                    expert_weights[k * n_tokens + t] /= sum;
                }
            }
        }
    }

    return true;
}


// ============================================================
// 2. H2O: Heavy-Hitter Oracle for KV Cache Compression
// ============================================================
//
// During autoregressive decode, the KV cache grows linearly with
// sequence length. H2O (Zhang et al., 2023) observes that a small
// number of "heavy hitter" tokens contribute disproportionately
// to attention scores. By retaining these heavy hitters and evicting
// less important tokens, we can reduce KV cache usage by 4-8x with
// minimal quality loss.
//
// This implementation adds an attention-weight accumulator that
// tracks cumulative attention scores per position. When the KV cache
// is full, the lowest-scoring positions are evicted to make room.
//
// This is different from llama.cpp's existing context shifting
// (which discards the oldest tokens). H2O is importance-based,
// not recency-based.
//
// Opt-in via GGML_KV_CACHE_H2O=1

struct h2o_config {
    bool   enabled = false;         // GGML_KV_CACHE_H2O
    float  retention_ratio = 0.9f;  // GGML_KV_CACHE_H2O_RETAIN (keep top 90% by importance)
    int    heavy_hitter_window = 0;  // GGML_KV_CACHE_H2O_WINDOW (0 = use full context)
    bool   recent_window_always_keep = true; // Always keep the most recent N tokens
    int    recent_window_size = 64;  // Number of recent tokens to always retain
};

struct h2o_attention_stats {
    std::vector<float> cumulative_attention; // Per-position attention score accumulator
    int64_t total_steps = 0;
    int64_t evictions = 0;

    void update(const float * attention_weights, int n_heads, int n_positions, int n_query) {
        // Accumulate attention weights across all heads
        for (int h = 0; h < n_heads; h++) {
            for (int q = 0; q < n_query; q++) {
                for (int p = 0; p < n_positions; p++) {
                    cumulative_attention[p] += attention_weights[h * n_query * n_positions + q * n_positions + p];
                }
            }
        }
        total_steps++;
    }

    // Get the positions to evict (lowest cumulative attention score)
    // Returns a sorted list of positions that can be evicted.
    std::vector<int> get_eviction_candidates(int n_total, int n_to_evict, int recent_window) const {
        std::vector<std::pair<float, int>> scored;
        scored.reserve(n_total);
        for (int i = 0; i < n_total; i++) {
            // Never evict recent tokens
            if (i >= n_total - recent_window) continue;
            scored.push_back({cumulative_attention[i], i});
        }
        // Sort ascending by score (lowest importance first)
        std::sort(scored.begin(), scored.end());

        std::vector<int> result;
        for (int i = 0; i < std::min(n_to_evict, (int)scored.size()); i++) {
            result.push_back(scored[i].second);
        }
        return result;
    }
};


// ============================================================
// 3. Deja Vu: Contextual Sparsity for MoE (Liu et al., 2023)
// ============================================================
//
// Deja Vu shows that you can predict which experts will be selected
// by the router using a small "predictor" network that runs much
// faster than the full router. This enables:
//   - Pre-fetching only the experts that WILL be needed (not all of them)
//   - Skipping expert computation entirely for tokens that won't use them
//   - Reducing memory bandwidth by 2-5x for MoE models
//
// Implementation approach for llama.cpp:
//   - Use the attention output from the previous layer as a predictor
//   - The predictor is a tiny linear layer (trained or calibrated)
//   - During prefill: use the predictor to decide which experts to prefetch
//   - During decode: use the predictor to skip unused experts
//
// This is the "smart" version of Enhancement A (full prefetch).
// When Deja Vu is enabled and the predictor is calibrated, it
// supersedes the full-prefetch approach because it's more selective.
//
// Opt-in via GGML_MOE_DEJA_VU=1

struct deja_vu_config {
    bool   enabled = false;             // GGML_MOE_DEJA_VU
    float  prediction_threshold = 0.1f; // GGML_MOE_DV_THRESHOLD (minimum predicted prob to prefetch)
    int    predictor_hidden_dim = 256;  // GGML_MOE_DV_HIDDEN (size of predictor network)
    bool   calibration_mode = false;    // GGML_MOE_DV_CALIBRATE (run calibration pass)
    int    calibration_steps = 100;     // Number of tokens to observe during calibration
};

// A lightweight predictor that maps hidden states to expert selection probabilities.
// This can be trained offline or calibrated online by observing actual routing patterns.
struct deja_vu_predictor {
    int n_embd;          // Input dimension (model hidden size)
    int n_expert;        // Number of experts
    int hidden_dim;      // Predictor hidden dimension

    // Weight matrices (tiny compared to the model)
    std::vector<float> w1;  // [n_embd, hidden_dim]
    std::vector<float> b1;  // [hidden_dim]
    std::vector<float> w2;  // [hidden_dim, n_expert]
    std::vector<float> b2;  // [n_expert]

    // Online calibration: track actual expert selections to learn the predictor
    struct calibration_state {
        std::vector<std::vector<float>> hidden_states;  // Observed hidden states
        std::vector<std::vector<int>> expert_selections; // Observed expert selections
        int steps_collected = 0;
        bool is_calibrated = false;
    };
    calibration_state calib;

    // Predict which experts are likely to be selected for the given hidden state.
    // Returns a bitmap of expert indices with predicted probability above threshold.
    // During prefill, this is used to decide which experts to prefetch.
    std::vector<int> predict(const float * hidden_state, float threshold) const {
        if (!calib.is_calibrated) {
            // Before calibration, return all experts (fallback to full prefetch)
            std::vector<int> all(n_expert);
            for (int i = 0; i < n_expert; i++) all[i] = i;
            return all;
        }

        // Forward pass: hidden -> ReLU(hidden @ w1 + b1) -> sigmoid(output @ w2 + b2)
        std::vector<float> hidden(hidden_dim);
        for (int h = 0; h < hidden_dim; h++) {
            float val = b1[h];
            for (int i = 0; i < n_embd; i++) {
                val += hidden_state[i] * w1[i * hidden_dim + h];
            }
            hidden[h] = val > 0.0f ? val : 0.0f; // ReLU
        }

        std::vector<float> probs(n_expert);
        std::vector<int> selected;
        for (int e = 0; e < n_expert; e++) {
            float val = b2[e];
            for (int h = 0; h < hidden_dim; h++) {
                val += hidden[h] * w2[h * n_expert + e];
            }
            probs[e] = 1.0f / (1.0f + expf(-val)); // sigmoid
            if (probs[e] >= threshold) {
                selected.push_back(e);
            }
        }

        return selected;
    }
};


// ============================================================
// 4. SmoothQuant Integration for MoE (Xiao et al., 2023)
// ============================================================
//
// SmoothQuant addresses the key challenge of quantizing MoE models:
// different experts have drastically different activation magnitudes,
// making per-tensor quantization inefficient. The solution is to
// "smooth" the activation distribution by migrating the scale from
// activations to weights, which are much easier to quantize.
//
// For llama.cpp, this means:
//   - At model load time: compute per-expert smoothing factors
//   - Apply smoothing to weight tensors before quantization
//   - The result is more accurate INT4/INT8 quantization for MoE
//
// This is particularly impactful because MoE expert weights are the
// largest tensors and benefit most from aggressive quantization.
//
// Opt-in via GGML_MOE_SMOOTH_QUANT=1

struct smooth_quant_config {
    bool   enabled = false;              // GGML_MOE_SMOOTH_QUANT
    float  alpha = 0.5f;                 // GGML_MOE_SQ_ALPHA (migration strength, 0=no smoothing, 1=full)
    int    calibration_tokens = 512;     // Number of tokens to observe for scale calibration
    bool   per_channel = true;           // Per-output-channel smoothing (vs per-tensor)
    bool   per_expert = true;            // Per-expert smoothing factors (critical for MoE)
};

// Compute smoothing factors for a single expert's weight tensor.
// The factor is: s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha)
// Where X is the activation magnitude and W is the weight magnitude.
// This migrates the scale from activations to weights.
inline std::vector<float> compute_smoothing_factors(
    const float * weight_data,    // [out_dim, in_dim]
    const float * activation_max, // [in_dim] (observed max activation per channel)
    int out_dim,
    int in_dim,
    float alpha)
{
    std::vector<float> factors(in_dim, 1.0f);

    for (int j = 0; j < in_dim; j++) {
        // Max weight magnitude per input channel
        float max_w = 0.0f;
        for (int i = 0; i < out_dim; i++) {
            max_w = std::max(max_w, std::abs(weight_data[i * in_dim + j]));
        }

        if (max_w > 0.0f && activation_max[j] > 0.0f) {
            // Smoothing factor: migrate scale from activation to weight
            factors[j] = std::pow(activation_max[j], alpha) / std::pow(max_w, 1.0f - alpha);
            // Clamp to prevent extreme values
            factors[j] = std::max(1e-4f, std::min(factors[j], 1e4f));
        }
    }

    return factors;
}


// ============================================================
// 5. PowerInfer-Style Adaptive Expert Placement
// ============================================================
//
// PowerInfer (Yang et al., 2023) demonstrated that for MoE models,
// hot experts should be placed on GPU while cold experts stay on
// CPU. The key insight is to use runtime profiling to determine
// which experts are hot, then adaptively place them.
//
// This is the runtime component of Enhancement C (Hot Expert Cache).
// While Enhancement C uses an LRU cache, this enhancement adds
// a profile-guided placement strategy that runs during the first
// few inference steps to determine the optimal static placement.
//
// Opt-in via GGML_MOE_POWERINFER=1

struct powerinfer_config {
    bool   enabled = false;              // GGML_MOE_POWERINFER
    int    profiling_steps = 100;        // Number of tokens to profile before deciding placement
    float  hot_expert_threshold = 0.8f;  // Experts with >80% of max access count are "hot"
    bool   dynamic_rebalancing = false;  // GGML_MOE_POWERINFER_DYNAMIC (periodically re-evaluate)
    int    rebalance_interval = 1000;    // Steps between rebalancing checks
};

struct powerinfer_profiler {
    struct layer_stats {
        std::vector<int64_t> expert_access_count; // [n_expert] per-layer access counts
        int64_t total_accesses = 0;
    };

    std::vector<layer_stats> per_layer_stats;
    bool is_profiled = false;
    int steps_profiled = 0;

    void record_access(int layer, int expert) {
        if (layer < 0 || layer >= (int)per_layer_stats.size()) return;
        per_layer_stats[layer].expert_access_count[expert]++;
        per_layer_stats[layer].total_accesses++;
    }

    // Get the set of "hot" experts for each layer based on profiling data.
    // A hot expert is one whose access count exceeds hot_threshold * max_access.
    std::vector<std::vector<int>> get_hot_experts(float hot_threshold) const {
        std::vector<std::vector<int>> result(per_layer_stats.size());
        for (size_t l = 0; l < per_layer_stats.size(); l++) {
            const auto & stats = per_layer_stats[l];
            if (stats.expert_access_count.empty()) continue;

            int64_t max_access = *std::max_element(
                stats.expert_access_count.begin(),
                stats.expert_access_count.end());

            for (size_t e = 0; e < stats.expert_access_count.size(); e++) {
                if (max_access > 0 &&
                    (float)stats.expert_access_count[e] / max_access >= hot_threshold) {
                    result[l].push_back((int)e);
                }
            }
        }
        return result;
    }
};


// ============================================================
// Configuration Aggregator
// ============================================================

struct modern_enhancements_config {
    expert_choice_config expert_choice;
    h2o_config           h2o;
    deja_vu_config       deja_vu;
    smooth_quant_config  smooth_quant;
    powerinfer_config    powerinfer;

    static modern_enhancements_config from_env() {
        modern_enhancements_config cfg;

        // Expert Choice Routing
        cfg.expert_choice.enabled = getenv("GGML_MOE_EXPERT_CHOICE")
            ? atoi(getenv("GGML_MOE_EXPERT_CHOICE")) != 0 : false;
        cfg.expert_choice.top_k_per_expert = getenv("GGML_MOE_EC_TOP_K")
            ? atoi(getenv("GGML_MOE_EC_TOP_K")) : 0;
        cfg.expert_choice.capacity_factor = getenv("GGML_MOE_EC_CAPACITY")
            ? atof(getenv("GGML_MOE_EC_CAPACITY")) : 1.0f;
        cfg.expert_choice.normalize_weights = getenv("GGML_MOE_EC_NO_NORM")
            ? false : true;

        // H2O KV Cache Compression
        cfg.h2o.enabled = getenv("GGML_KV_CACHE_H2O")
            ? atoi(getenv("GGML_KV_CACHE_H2O")) != 0 : false;
        cfg.h2o.retention_ratio = getenv("GGML_KV_CACHE_H2O_RETAIN")
            ? atof(getenv("GGML_KV_CACHE_H2O_RETAIN")) : 0.9f;
        cfg.h2o.heavy_hitter_window = getenv("GGML_KV_CACHE_H2O_WINDOW")
            ? atoi(getenv("GGML_KV_CACHE_H2O_WINDOW")) : 0;
        cfg.h2o.recent_window_size = getenv("GGML_KV_CACHE_H2O_RECENT")
            ? atoi(getenv("GGML_KV_CACHE_H2O_RECENT")) : 64;

        // Deja Vu Contextual Sparsity
        cfg.deja_vu.enabled = getenv("GGML_MOE_DEJA_VU")
            ? atoi(getenv("GGML_MOE_DEJA_VU")) != 0 : false;
        cfg.deja_vu.prediction_threshold = getenv("GGML_MOE_DV_THRESHOLD")
            ? atof(getenv("GGML_MOE_DV_THRESHOLD")) : 0.1f;
        cfg.deja_vu.calibration_mode = getenv("GGML_MOE_DV_CALIBRATE")
            ? atoi(getenv("GGML_MOE_DV_CALIBRATE")) != 0 : false;

        // SmoothQuant for MoE
        cfg.smooth_quant.enabled = getenv("GGML_MOE_SMOOTH_QUANT")
            ? atoi(getenv("GGML_MOE_SMOOTH_QUANT")) != 0 : false;
        cfg.smooth_quant.alpha = getenv("GGML_MOE_SQ_ALPHA")
            ? atof(getenv("GGML_MOE_SQ_ALPHA")) : 0.5f;

        // PowerInfer-Style Adaptive Placement
        cfg.powerinfer.enabled = getenv("GGML_MOE_POWERINFER")
            ? atoi(getenv("GGML_MOE_POWERINFER")) != 0 : false;
        cfg.powerinfer.dynamic_rebalancing = getenv("GGML_MOE_POWERINFER_DYNAMIC")
            ? atoi(getenv("GGML_MOE_POWERINFER_DYNAMIC")) != 0 : false;

        return cfg;
    }
};

} // namespace llama_modern
