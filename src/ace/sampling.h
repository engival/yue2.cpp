// sampling.h: request local sampling of the three stages of the language model
//
// A stage restricts the vocabulary to the tokens it may emit, penalizes the
// ids of a sliding window of its own tokens by their frequency, applies the
// temperature, keeps exactly the top-k tokens (ties by lowest id), then the
// nucleus of the full distribution. The surviving candidates carry the scores
// the final softmax runs on, so a caller only has to normalize them and draw.
//
// The recipe is the one of acemusic/backend/pytorch/lm_transformers.py of
// ACE-Music/ACE-Music-V1-Flash (Apache-2.0, see ACE-Music-V1-Flash.LICENSE).
#pragma once

#include "bpe.h"
#include "philox.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

// Which stage the logits come from
enum LMStage {
    LM_STAGE_PLAN,   // metadata of the song, any token
    LM_STAGE_ABC,    // symbolic score, ordinary text vocabulary
    LM_STAGE_MUSIC,  // music codes, 25 per second
};

struct LMSampling {
    float temperature;
    int   top_k;
    float top_p;
    float penalty;
    int   window;  // tokens of the stage the penalty counts, 0 for none
};

// Release defaults per stage (acemusic/options.py), indexed by LMStage
static const LMSampling LM_SAMPLING_DEFAULTS[] = {
    { 1.0f, 30,  0.9f,  1.0f,   0   },
    { 0.7f, 30,  0.9f,  1.005f, 100 },
    { 1.0f, 100, 0.95f, 1.2f,   50  },
};
static const float LM_MIN_TEMPERATURE = 1e-5f;

// The bounds the release enforces on an overridden recipe
static bool lm_sampling_valid(const LMSampling & s, const char * stage) {
    bool ok = s.temperature >= 0.05f && s.temperature <= 2.0f && s.top_k >= 1 && s.top_k <= 1000 && s.top_p >= 0.01f &&
              s.top_p <= 1.0f && s.penalty >= 1.0f && s.penalty <= 2.0f && s.window >= 0 && s.window <= 100;
    if (!ok) {
        fprintf(stderr, "[Sampling] FATAL: %s recipe outside the release bounds\n", stage);
    }
    return ok;
}

// The token ids the stages are defined by
struct LMTokens {
    int vocab;
    int eos;         // <|endoftext|>, the first id past the ordinary text
    int im_start;    // <|im_start|>
    int im_end;      // <|im_end|>
    int think_end;   // </think>
    int first_code;  // <|00000|>
    int n_codes;
};

// Read them from the tokenizer of the language model
static bool lm_tokens_load(const BPETokenizer * tok, LMTokens * t) {
    auto id = [&](const char * text) {
        auto it = tok->vocab.find(text);
        return it == tok->vocab.end() ? -1 : it->second;
    };
    t->vocab      = tok->n_vocab;
    t->eos        = id("<|endoftext|>");
    t->im_start   = id("<|im_start|>");
    t->im_end     = id("<|im_end|>");
    t->think_end  = id("</think>");
    t->first_code = id("<|00000|>");
    t->n_codes    = t->vocab - t->first_code;
    if (t->eos < 0 || t->im_start < 0 || t->im_end < 0 || t->think_end < 0 || t->first_code < 0) {
        fprintf(stderr, "[Sampling] FATAL: the tokenizer lacks a stage token\n");
        return false;
    }
    return true;
}

struct LMCandidate {
    int   id;
    float score;
};

// Whether a stage may emit an id: any token but a music code for the plan, ordinary
// text for the score, a music code or an end token for the music
static bool lm_stage_allows(const LMTokens & t, LMStage stage, int id) {
    if (stage == LM_STAGE_PLAN) {
        return id < t.first_code;
    }
    if (stage == LM_STAGE_ABC) {
        return id < t.eos;
    }
    return id >= t.first_code || id == t.eos || id == t.im_end;
}

// LM head rows [row0, row0 + rows) a stage samples from. Logits of a stage are
// indexed from row0.
static void lm_stage_rows(const LMTokens & t, LMStage stage, int * row0, int * rows) {
    *row0 = stage == LM_STAGE_MUSIC ? (t.eos < t.im_end ? t.eos : t.im_end) : 0;
    *rows = (stage == LM_STAGE_ABC ? t.eos : (stage == LM_STAGE_PLAN ? t.first_code : t.vocab)) - *row0;
}

// Candidates that survive the stage mask, top-k and the nucleus, in descending
// score order. logits holds the LM head rows of the stage, indexed from row0.
// history: the tokens the stage has generated.
static void lm_distribution(const float *              logits,
                            const LMTokens &           t,
                            LMStage                    stage,
                            const LMSampling &         s,
                            const std::vector<int> &   history,
                            std::vector<LMCandidate> & out) {
    int row0, rows;
    lm_stage_rows(t, stage, &row0, &rows);

    // The candidate of id sits at index id - row0 until the truncations below
    out.resize((size_t) rows);
    for (int i = 0; i < rows; i++) {
        out[(size_t) i] = { row0 + i, lm_stage_allows(t, stage, row0 + i) ? logits[i] : -INFINITY };
    }

    // The ids of the penalty window scale by their frequency in it, negatives
    // multiplied and positives divided. An id is scored at its first occurrence
    // in the window.
    if (s.window > 0 && s.penalty != 1.0f) {
        size_t first = history.size() > (size_t) s.window ? history.size() - (size_t) s.window : 0;
        for (size_t i = first; i < history.size(); i++) {
            int  id   = history[i];
            bool seen = false;
            for (size_t j = first; j < i && !seen; j++) {
                seen = history[j] == id;
            }
            if (seen) {
                continue;
            }
            int freq = 0;
            for (size_t j = i; j < history.size(); j++) {
                freq += history[j] == id;
            }
            float   alpha = (float) pow((double) s.penalty, (double) freq);
            float & score = out[(size_t) (id - row0)].score;
            score         = score < 0.0f ? score * alpha : score / alpha;
        }
    }

    // temperature, then the mass of the whole stage distribution
    const float temperature = s.temperature > LM_MIN_TEMPERATURE ? s.temperature : LM_MIN_TEMPERATURE;
    size_t      kept        = 0;
    for (size_t i = 0; i < out.size(); i++) {
        if (out[i].score > -INFINITY) {
            out[kept++] = { out[i].id, out[i].score / temperature };
        }
    }
    out.resize(kept);
    float top = out[0].score;
    for (size_t i = 1; i < out.size(); i++) {
        top = out[i].score > top ? out[i].score : top;
    }
    double sum = 0;
    for (size_t i = 0; i < out.size(); i++) {
        sum += exp((double) (out[i].score - top));
    }

    // top-k keeps exactly k candidates, the lowest ids among equal scores
    size_t k = (size_t) s.top_k < out.size() ? (size_t) s.top_k : out.size();
    std::partial_sort(out.begin(), out.begin() + (long) k, out.end(), [](const LMCandidate & a, const LMCandidate & b) {
        return a.score > b.score || (a.score == b.score && a.id < b.id);
    });
    out.resize(k);

    // Nucleus over the mass of the whole distribution: a candidate stays while the mass
    // before it is below top_p, the best one always stays
    if (s.top_p < 1.0f) {
        double before = 0;
        for (size_t i = 0; i < out.size(); i++) {
            if (i > 0 && before >= (double) s.top_p) {
                out.resize(i);
                break;
            }
            before += exp((double) (out[i].score - top)) / sum;
        }
    }
}

// cuRAND float conversion of one Philox word, on (0, 1]
static float lm_curand_uniform(uint32_t x) {
    return (float) x * CURAND_2POW32_INV + (CURAND_2POW32_INV * 0.5f);
}

// One token draw, conformant with torch.multinomial(p, 1) at equal seed.
// Without replacement torch takes argmax(p / Exp(1)), and every vocabulary
// entry draws its exponential from its own Philox subsequence, so only the
// nucleus is drawn. The draw index is the generator offset of the stage,
// which advances by one counter per token.
static int lm_draw(const std::vector<LMCandidate> & candidates, int64_t seed, int64_t draw_index) {
    float  top = candidates[0].score;
    double sum = 0;
    for (size_t i = 0; i < candidates.size(); i++) {
        sum += exp((double) (candidates[i].score - top));
    }

    uint32_t seed_lo = (uint32_t) seed;
    uint32_t seed_hi = (uint32_t) ((uint64_t) seed >> 32);
    int      best    = candidates[0].id;
    float    ratio   = -1.0f;
    for (size_t i = 0; i < candidates.size(); i++) {
        Philox4 ctr = {
            (uint32_t) draw_index,
            (uint32_t) ((uint64_t) draw_index >> 32),
            (uint32_t) candidates[i].id,
            0,
        };
        Philox4 r = philox4x32_10(ctr, seed_lo, seed_hi);
        float   p = (float) (exp((double) (candidates[i].score - top)) / sum);
        float   e = -logf(lm_curand_uniform(r.x));
        float   c = p / e;
        if (c > ratio) {
            ratio = c;
            best  = candidates[i].id;
        }
    }
    return best;
}

// Dense probability vector the draw runs on, zero outside the nucleus
static void lm_probabilities(const std::vector<LMCandidate> & candidates, int vocab_size, std::vector<float> & probs) {
    probs.assign((size_t) vocab_size, 0.0f);
    if (candidates.empty()) {
        return;
    }
    float  top = candidates[0].score;
    double sum = 0;
    for (size_t i = 0; i < candidates.size(); i++) {
        sum += exp((double) (candidates[i].score - top));
    }
    for (size_t i = 0; i < candidates.size(); i++) {
        probs[(size_t) candidates[i].id] = (float) (exp((double) (candidates[i].score - top)) / sum);
    }
}
