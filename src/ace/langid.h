// langid.h: the language of a text, among those the DiT was trained with
//
// The classifier of langid.py with the model of py3langid 0.3.0, restricted
// at conversion to the training languages: a byte automaton recognizes the
// n-grams of the model as it walks the UTF-8 text, and a naive Bayes over
// their counts scores every language. The tables live in the GGUF of the DiT
// and are read in place from its mapping.
//
// langid.py: Copyright (c) 2011 Marco Lui, BSD 2-Clause.
// py3langid: Copyright (c) 2021 Adrien Barbaresi, BSD 3-Clause.
#pragma once

#include "gguf-weights.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

static const int LANGID_BYTES = 256;  // transitions of one state of the automaton

struct LangID {
    const uint16_t *         next;          // [states, 256] state after a byte
    const int32_t *          output_start;  // [states + 1] range of a state in output
    const int16_t *          output;        // features a state emits
    const float *            weight;        // [features, languages] log likelihood of a feature
    const float *            prior;         // [languages] log prior
    int                      n_features;
    std::vector<std::string> languages;
};

// Point the tables into a mapped GGUF, which has to outlive them
static bool langid_load(LangID * m, const GGUFModel & gf) {
    m->next         = (const uint16_t *) gf_get_data(gf, "langid.next");
    m->output_start = (const int32_t *) gf_get_data(gf, "langid.output_start");
    m->output       = (const int16_t *) gf_get_data(gf, "langid.output");
    m->weight       = (const float *) gf_get_data(gf, "langid.weight");
    m->prior        = (const float *) gf_get_data(gf, "langid.prior");
    int64_t key     = gguf_find_key(gf.gguf, "langid.languages");
    if (!m->next || !m->output_start || !m->output || !m->weight || !m->prior || key < 0) {
        fprintf(stderr, "[LangID] FATAL: the GGUF holds no language identification model\n");
        return false;
    }
    m->n_features = (int) ggml_get_tensor(gf.meta, "langid.weight")->ne[1];
    m->languages.clear();
    for (size_t i = 0; i < gguf_get_arr_n(gf.gguf, key); i++) {
        m->languages.push_back(gguf_get_arr_str(gf.gguf, key, i));
    }
    return true;
}

// The most likely language of a UTF-8 text
static const std::string & langid_classify(const LangID & m, const std::string & text) {
    // the counts wrap as the 16 bit feature vector of the reference does
    std::vector<uint16_t> counts((size_t) m.n_features, 0);
    int                   state = 0;
    for (unsigned char byte : text) {
        state = m.next[state * LANGID_BYTES + byte];
        for (int i = m.output_start[state]; i < m.output_start[state + 1]; i++) {
            counts[m.output[i]]++;
        }
    }
    const size_t        L = m.languages.size();
    std::vector<double> scores(m.prior, m.prior + L);
    for (int f = 0; f < m.n_features; f++) {
        for (size_t l = 0; counts[f] && l < L; l++) {
            scores[l] += (double) counts[f] * m.weight[(size_t) f * L + l];
        }
    }
    // the reference scores in float32, and the first of two equal languages wins
    size_t best = 0;
    for (size_t l = 1; l < L; l++) {
        best = (float) scores[l] > (float) scores[best] ? l : best;
    }
    return m.languages[best];
}
