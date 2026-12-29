// The lyric and score cursors: which lyric word the AR is singing (attention head
// L14.H10) and which note of the score it is on (L10.H3), per semantic frame, with
// flash attention left on. The eval callback copies a head's post-RoPE K for every
// position and its post-RoPE Q for the rows wanted out of the graph; the head's
// attention row is then softmax(q.K / sqrt(d)) over the slot, recomputed on the CPU.
// A third head (L12.H13) tells which word each note of the score was written for
// (score_map.hpp).
// Two users: the trace of every finished song (cursor_trace.npy, one replay of its
// tokens) and the --live-cursor display (the lyric head, step by step).
// README.md "Lyric and score cursors", src/STATUS_CURSOR.md.
#pragma once

#include "llama.h"
#include "ggml.h"

#include <string>
#include <vector>

// The request's lyrics as sung lines and words. Lines and words are counted
// the way a line-level aligner counts them: a line is non-empty, not a
// [Section] tag, and has at least one word; a word is a run of letters, digits
// and apostrophes with a letter left once a trailing contraction is dropped.
// Letters are ASCII's and every UTF-8 character that is not punctuation; a
// typographic apostrophe is one too. Word indices are global over the song.
struct LyricWords
{
	std::string              lyrics;
	std::vector<std::string> lines;       // the line's text, stripped
	std::vector<int>         line_word0;  // per line: its first word
	std::vector<int>         word_line;   // per word: its line
	std::vector<int>         word_begin;  // per word: byte range in lines[word_line]
	std::vector<int>         word_end;
	std::vector<std::string> words;
	std::vector<int>         byte_word;   // per byte of `lyrics`: its word, -1 elsewhere
	std::vector<int>         byte_line;   // per byte of `lyrics`: its line, -1 elsewhere
};

LyricWords lyric_words(const std::string & lyrics);

// "Chorus" of a "[Chorus]" line, empty for any other line.
std::string lyric_tag(const std::string & line);

// The notes and rests of a score, in the order written.
struct ScoreNotes
{
	std::vector<int>         begin;       // per note: byte range in the score, length and tie included
	std::vector<int>         end;
	std::vector<std::string> voice;       // per note: its V: name
	std::vector<int>         byte_note;   // per byte of the score: its note, -1 elsewhere
};

ScoreNotes score_notes(const std::string & score);

// One frame's readout of the lyric head, for the live display.
struct CursorRead
{
	bool  ok    = false;   // false: no readout this step (no lyric span, no Q)
	int   frame = -1;      // the semantic code the query sat on
	int   word  = -1;      // the word most attended to; -1: past the last word
	int   line  = -1;      // that word's line
	float mass  = 0;       // attention mass on the lyrics
};

// cursor_trace.npy: one row per semantic frame. The indices are -1 where there is
// nothing to point at: no words in the lyrics, no score.
enum CursorColumn
{
	CT_WORD,         // the lyric head's word, and that word's line
	CT_LINE,
	CT_LYRIC_MASS,   // its attention mass on the lyrics: ~0.5-1 while a word is sung
	CT_LYRIC_PEAK,   // the largest single lyric token's weight
	CT_LYRIC_TOKEN,  // that token, counted from the first lyric token
	CT_NOTE,         // the score head's note or rest
	CT_SCORE_MASS,   // its attention mass on the score
	CT_SCORE_PEAK,
	CT_SCORE_TOKEN,  // counted from the first score token
	CURSOR_COLUMNS
};

class LyricCursor
{
public:
	// `live`: the display reads the lyric head at every step, so every decode on
	// the context has to be armed.
	LyricCursor(const llama_model * model, const llama_vocab * vocab, bool live);

	// For llama_context_params.cb_eval, with `this` as cb_eval_user_data.
	static bool eval_cb(ggml_tensor * t, bool ask, void * user);
	bool        live() const
	{
		return live_;
	}

	// The live display: every llama_decode is bracketed by arm / disarm.
	// `multi_stream`: the context has more than one KV stream, so libllama
	// splits the batch with split_equal and the ubatch rows come grouped by
	// sequence. `want_q`: also copy the query rows (a semantic step).
	void       arm(const llama_batch & b, bool multi_stream, bool want_q);
	void       disarm();
	// The lyric head's attention for the query at batch row `row` of the last armed
	// decode, over everything slot `slot` holds up to and including `pos`.
	CursorRead read(int row, int slot, int pos, int frame, const LyricWords & w);

	// A replay chunk, one sequence: every head is read and the graph stops after
	// the deepest one (the logits and the later layers' KV are not computed, so the
	// slot is good for nothing but clearing). After disarm(), read_trace appends a
	// CURSOR_COLUMNS row for every token of the chunk from position `first` on.
	void       arm_replay(const llama_batch & b);
	void       read_trace(int first, const LyricWords & w, std::vector<float> & rows);
	// Score notes x words, from the last replay: how much each of `notes`, when it was
	// written, looked at the lyrics after a word's first token, up to and including the
	// next word's first. For score_words (score_map.hpp).
	std::vector<float>       looked(const std::vector<int> & notes, const LyricWords & w) const;
	// What the last replay's indices refer to: byte offsets of the score's tokens
	// in the score text, and its notes.
	const std::string &      score() const
	{
		return score_;
	}
	const ScoreNotes &       notes() const
	{
		return notes_;
	}
	const std::vector<int> & score_token_byte() const
	{
		return score_token_byte_;
	}

	// Why the capture gave up: it saw a decode it could not map. Empty = it did
	// not. A live read says it once; without the display the next replay starts afresh.
	const std::string &      broken() const
	{
		return broken_why_;
	}
	// One line on what the live reads cost.
	void                     report() const;

private:
	enum { LYRIC, SCORE, NEXT_WORD, N_HEADS };
	struct Head
	{
		int                layer   = 0;
		int                head    = 0;
		int                kv_head = 0;
		std::string        q_name;
		std::string        k_name;
		size_t             k_rows  = 0;         // copied this decode
		size_t             q_rows  = 0;
		ggml_tensor *      q_node  = nullptr;   // this graph's Q RoPE node, seen before K
		bool               q_first = true;      // false: K came first once, Q is asked for too
		std::vector<float> q;                   // head_dim floats per batch row
	};
	struct Slot
	{
		std::vector<float>       k[N_HEADS];    // per head, head_dim floats per position
		std::vector<float>       q;       // the same of NEXT_WORD's queries, in a replay
		std::vector<llama_token> tok;
		// The spans as last found, valid until a write lands at or before `end`.
		const LyricWords *       for_words = nullptr;
		bool                     spans_ok  = false;
		int                      end    = 0;
		int                      lyr_a  = 0;     // [lyr_a, lyr_b): the lyrics, in slot positions
		int                      lyr_b  = 0;
		int                      abc_a  = 0;     // the score
		int                      abc_b  = 0;
		std::vector<int>         tok_word;       // per lyric token: its word, or the next one
		std::vector<int>         word_tok;       // per word: its first token, in one with other words the next word's
	};
	struct Focus
	{
		int   tok  = -1;   // the most attended token of a span, from its start
		float mass = 0;
		float peak = 0;
	};

	void  arm_heads(const llama_batch & b, bool multi_stream, bool want_q, int n_heads);
	void  on_k(Head & h, int which, ggml_tensor * t);
	void  on_q(Head & h, ggml_tensor * t);
	void  fail(const char * why);
	void  find_spans(Slot & s, const LyricWords & w);
	double weigh(const float * q, const std::vector<float> & k, int pos, std::vector<double> & weight) const;
	Focus attend(const Slot & s, int which, int row, int pos, int a, int b,
	             std::vector<double> & weight) const;

	const llama_vocab * vocab_ = nullptr;
	int                 n_head_kv_ = 8;
	int                 n_head_    = 16;
	int                 head_dim_  = 128;
	bool                live_      = false;
	Head                heads_[N_HEADS];

	std::vector<Slot>   slots_;
	bool                armed_   = false;
	int                 n_armed_ = 0;         // heads read by the armed decode
	bool                want_q_  = false;
	bool                stop_    = false;     // a replay: end the graph after the last head
	std::vector<int>    order_;               // ubatch row -> batch row, in compute order
	std::vector<int>    b_slot_;
	std::vector<int>    b_pos_;
	std::vector<llama_token> b_tok_;
	std::vector<float>  tmp_;
	std::vector<double> weight_;
	std::string         broken_why_;
	bool                told_    = false;
	std::string         score_;
	ScoreNotes          notes_;
	std::vector<int>    score_token_byte_;
	long long           n_reads_   = 0;
	long long           n_decodes_ = 0;
	double              t_copy_    = 0;
	double              t_read_    = 0;
};

// The console view of the cursor, one consumer of CursorRead.
enum CursorMode
{
	CURSOR_OFF   = 0,
	CURSOR_TTY   = 1,   // one status line on stderr, redrawn in place
	CURSOR_PLAIN = 2,   // a stderr line per word change, for logs
};

// "--live-cursor[=tty|plain]" -> mode; returns false when `arg` is not that flag.
bool parse_live_cursor_arg(const std::string & arg, int & mode);

// `mode`, or CURSOR_OFF (and a note) for a status line with no terminal to draw it on:
// asked before the capture is set up, so that nothing is read for nothing.
int cursor_view_mode(int mode);

class CursorView
{
public:
	explicit CursorView(int mode);
	void show(const CursorRead & r, const LyricWords & w, const std::string & tag);
	void clear();   // wipe the status line before anything else prints

private:
	int         mode_  = CURSOR_OFF;
	bool        drawn_ = false;
	double      t_last_ = 0;
	int         last_word_ = -2;
	bool        last_sung_ = false;   // as last printed (plain)
	bool        sung_      = false;   // the hysteresis state
	int         width_ = 100;
};
