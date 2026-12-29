// The lyric and score cursors. lyric_cursor.hpp has the what; this file the how.

#include "lyric_cursor.hpp"

#include "ggml-backend.h"

#include "common/util.hpp"

#ifdef _WIN32
#include <io.h>
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace
{

// The heads, in libllama's layer numbering (0-based). The lyric head locks on to a
// word ~0.2 s ahead of the voice; the score head reads ~0.25 s ahead of the sound. The
// third is for the score itself: at a note it looks at the lyric token to come next.
const int HEAD_AT[3][2] = { { 14, 10 }, { 10, 3 }, { 12, 13 } };

// The protocol's ids, as stage_ar.cpp has them.
const int EOD       = 151643;
const int ABC_START = 151847;
const int ABC_END   = 151848;

// Codec frames per second of song.
const double FRAME_RATE = 25.0;

// The head's lyric mass is 0.5-1 on sung frames and 0.05-0.2 through a rest
// (between lines, in a solo). The view calls it sung above SUNG_ENTER and keeps
// calling it that down to SUNG_LEAVE, so a word on the edge does not flicker.
const float SUNG_ENTER = 0.4f;
const float SUNG_LEAVE = 0.25f;

// The tty line is redrawn at most this often.
const double REDRAW_SECONDS = 0.1;

// U+2019, the apostrophe of typeset lyrics.
const char * const APOSTROPHE = "\xe2\x80\x99";

std::string strip(const std::string & s)
{
	size_t a = 0;
	size_t b = s.size();
	while (a < b && isspace((unsigned char) s[a]))
	{
		a++;
	}
	while (b > a && isspace((unsigned char) s[b - 1]))
	{
		b--;
	}
	return s.substr(a, b - a);
}

// Bytes of the word character at s[i], 0 when there is none: an ASCII letter, digit or
// apostrophe, a typographic apostrophe, or any other UTF-8 character outside the
// punctuation and symbol blocks (U+0080-BF, U+2000-2FFF, U+3000-303F, emoji).
size_t word_char(const std::string & s, size_t i)
{
	const unsigned char c = (unsigned char) s[i];
	if (c < 0x80)
	{
		return isalnum(c) || c == '\'' ? 1 : 0;
	}
	const size_t        n = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2;
	const unsigned char d = i + 1 < s.size() ? (unsigned char) s[i + 1] : 0;
	if (s.compare(i, 3, APOSTROPHE) == 0)
	{
		return 3;
	}
	if (c < 0xC3 || i + n > s.size() || c == 0xE2 || (c == 0xE3 && d == 0x80) ||
	    (c == 0xF0 && d == 0x9F))
	{
		return 0;
	}
	return n;
}

// A word counts when a letter is left once it is lower-cased, its digits and a
// trailing contraction dropped and the apostrophes removed (no syllables otherwise).
bool sung_word(const std::string & w)
{
	std::string s;
	for (size_t i = 0; i < w.size(); i++)
	{
		if (w.compare(i, 3, APOSTROPHE) == 0)
		{
			s += '\'';
			i += 2;
		} else if (!isdigit((unsigned char) w[i])) {
			s += (unsigned char) w[i] < 0x80 ? (char) tolower((unsigned char) w[i]) : w[i];
		}
	}
	static const char * tails[] = { "'s", "'d", "'ll", "'ve", "'re", "'m", "'t" };
	for (const char * t : tails)
	{
		const size_t n = strlen(t);
		if (s.size() >= n && s.compare(s.size() - n, n, t) == 0)
		{
			s.resize(s.size() - n);
			break;
		}
	}
	s.erase(std::remove(s.begin(), s.end(), '\''), s.end());
	return !s.empty();
}

bool is_tag_line(const std::string & s)
{
	return s.size() >= 3 && s.front() == '[' && s.back() == ']' &&
	       s.find(']') == s.size() - 1 && s.find('[', 1) == std::string::npos;
}

std::string token_bytes(const llama_vocab * vocab, llama_token t)
{
	char      buf[256];
	const int n = llama_token_to_piece(vocab, t, buf, (int32_t) sizeof(buf), 0, false);
	return n > 0 ? std::string(buf, (size_t) n) : std::string();
}

} // namespace

std::string lyric_tag(const std::string & line)
{
	const std::string s = strip(line);
	return is_tag_line(s) ? s.substr(1, s.size() - 2) : std::string();
}

LyricWords lyric_words(const std::string & lyrics)
{
	LyricWords w;
	w.lyrics = lyrics;
	w.byte_word.assign(lyrics.size(), -1);
	w.byte_line.assign(lyrics.size(), -1);
	size_t pos = 0;
	while (pos <= lyrics.size())
	{
		size_t eol = lyrics.find('\n', pos);
		if (eol == std::string::npos)
		{
			eol = lyrics.size();
		}
		const std::string raw = lyrics.substr(pos, eol - pos);
		const std::string s   = strip(raw);
		if (!s.empty() && !is_tag_line(s))
		{
			const size_t lead = raw.find(s);
			std::vector<int> wb, we;
			for (size_t i = 0; i < s.size();)
			{
				size_t j = i;
				for (size_t n = 0; j < s.size() && (n = word_char(s, j)) > 0;)
				{
					j += n;
				}
				if (j == i)
				{
					i++;
					continue;
				}
				if (sung_word(s.substr(i, j - i)))
				{
					wb.push_back((int) i);
					we.push_back((int) j);
				}
				i = j;
			}
			if (!wb.empty())
			{
				const int line = (int) w.lines.size();
				w.lines.push_back(s);
				w.line_word0.push_back((int) w.words.size());
				for (size_t k = 0; k < wb.size(); k++)
				{
					const int word = (int) w.words.size();
					w.words.push_back(s.substr((size_t) wb[k], (size_t) (we[k] - wb[k])));
					w.word_line.push_back(line);
					w.word_begin.push_back(wb[k]);
					w.word_end.push_back(we[k]);
					for (int b = wb[k]; b < we[k]; b++)
					{
						w.byte_word[pos + lead + (size_t) b] = word;
					}
				}
				for (size_t b = 0; b < raw.size(); b++)
				{
					w.byte_line[pos + b] = line;
				}
			}
		}
		pos = eol + 1;
	}
	return w;
}

// The body of an ABC score as yue2 writes it: V: lines switch voices, a note is
// accidentals, a letter, octave marks, a length and a tie; z / x / Z / X are rests.
// Chord symbols, decorations, inline fields and comments are not notes.
ScoreNotes score_notes(const std::string & score)
{
	ScoreNotes n;
	n.byte_note.assign(score.size(), -1);
	std::string voice;
	size_t      eol = 0;
	for (size_t bol = 0; bol < score.size(); bol = eol + 1)
	{
		eol = std::min(score.find('\n', bol), score.size());
		if (bol + 1 < eol && isalpha((unsigned char) score[bol]) && score[bol + 1] == ':')
		{
			if (score[bol] == 'V')
			{
				voice = strip(score.substr(bol + 2, eol - bol - 2));
				voice = voice.substr(0, voice.find_first_of(" \t"));
			}
			continue;
		}
		for (size_t i = bol; i < eol && score[i] != '%';)
		{
			const char c     = score[i];
			const bool field = c == '[' && i + 2 < eol && isalpha((unsigned char) score[i + 1]) &&
			                   score[i + 2] == ':';
			if (c == '"' || c == '!' || field)
			{
				const size_t close = score.find(field ? ']' : c, i + 1);
				i = close < eol ? close + 1 : i + 1;
				continue;
			}
			size_t e = i;
			while (e < eol && strchr("^_=", score[e]) != nullptr)
			{
				e++;
			}
			if (e == eol || strchr("abcdefgABCDEFGzxZX", score[e]) == nullptr)
			{
				i++;
				continue;
			}
			e++;
			while (e < eol && strchr(",'0123456789/", score[e]) != nullptr)
			{
				e++;
			}
			e += e < eol && score[e] == '-';
			for (size_t b = i; b < e; b++)
			{
				n.byte_note[b] = (int) n.begin.size();
			}
			n.begin.push_back((int) i);
			n.end.push_back((int) e);
			n.voice.push_back(voice);
			i = e;
		}
	}
	return n;
}

// ------------------------------------------------------------ the capture ---

LyricCursor::LyricCursor(const llama_model * model, const llama_vocab * vocab, bool live)
	: vocab_(vocab), live_(live)
{
	n_head_    = llama_model_n_head(model);
	n_head_kv_ = llama_model_n_head_kv(model);
	head_dim_  = llama_model_n_embd(model) / n_head_;
	for (int w = 0; w < N_HEADS; w++)
	{
		Head & h = heads_[w];
		h.layer  = HEAD_AT[w][0];
		h.head   = HEAD_AT[w][1];
		// GQA: query head h reads kv head h / (n_head / n_head_kv).
		h.kv_head = h.head / (n_head_ / n_head_kv_);
		h.q_name  = "Qcur-" + std::to_string(h.layer);
		h.k_name  = "Kcur-" + std::to_string(h.layer);
		if (head_dim_ % 8 != 0 || h.layer >= llama_model_n_layer(model) || h.head >= n_head_)
		{
			die("lyric cursor: no head L%d.H%d in a model of %d layers x %d heads of %d", h.layer,
			    h.head, llama_model_n_layer(model), n_head_, head_dim_);
		}
	}
}

bool LyricCursor::eval_cb(ggml_tensor * t, bool ask, void * user)
{
	LyricCursor * c = (LyricCursor *) user;
	// The post-RoPE Q and K of the layer: the graph names both projections and
	// their normed copies the same way, only the RoPE node is the one wanted.
	if (t->op != GGML_OP_ROPE || (!c->armed_ && !c->live_))
	{
		return false;
	}
	int  which = -1;
	bool isk   = false;
	for (int w = 0; w < (c->armed_ ? c->n_armed_ : 1); w++)
	{
		if (c->heads_[w].k_name == t->name || c->heads_[w].q_name == t->name)
		{
			which = w;
			isk   = c->heads_[w].k_name == t->name;
		}
	}
	if (which < 0)
	{
		return false;
	}
	Head & h = c->heads_[which];
	// Each node asked for costs the scheduler a split and a sync. libllama
	// expands Q before K, and Q's RoPE output lives until the attention reads
	// it, so the K node alone is asked for and Q is read beside it. Q is only
	// asked for on its own if the graph ever has it the other way round.
	if (ask)
	{
		if (!c->armed_)
		{
			c->fail("a decode ran that the cursor was not told about");
			return false;
		}
		if (!isk)
		{
			h.q_node = t;
			return c->want_q_ && !h.q_first;
		}
		if (c->want_q_ && h.q_node == nullptr)
		{
			h.q_first = false;
		}
		return true;
	}
	const double t0 = now_seconds();
	if (c->broken_why_.empty())
	{
		if (isk)
		{
			c->on_k(h, which, t);
		}
		if (!isk || (c->want_q_ && h.q_node != nullptr))
		{
			c->on_q(h, isk ? h.q_node : t);
		}
	}
	h.q_node = nullptr;
	c->t_copy_ += c->stop_ ? 0 : now_seconds() - t0;
	// A replay needs nothing past its last head: returning false ends the graph.
	const size_t rows = h.k_rows;
	bool         done = c->stop_;
	for (int w = 0; w < c->n_armed_; w++)
	{
		done = done && c->heads_[w].k_rows == rows && c->heads_[w].q_rows == rows;
	}
	return !done;
}

void LyricCursor::fail(const char * why)
{
	if (broken_why_.empty())
	{
		broken_why_ = why;
	}
}

void LyricCursor::arm(const llama_batch & b, bool multi_stream, bool want_q)
{
	stop_ = false;
	arm_heads(b, multi_stream, want_q, 1);
}

void LyricCursor::arm_replay(const llama_batch & b)
{
	stop_ = true;
	if (b.pos[0] == 0 && !live_)
	{
		broken_why_.clear();
	}
	arm_heads(b, false, true, N_HEADS);
}

// split_simple keeps the batch order; split_equal(sequential) takes, pass by
// pass, a run of consecutive sequence ids in batch order and lays its tokens out
// sequence by sequence (llama-batch.cpp). Only the two batch shapes yue2 submits
// are mapped: one sequence (a feed), or one token per sequence (a lockstep step).
void LyricCursor::arm_heads(const llama_batch & b, bool multi_stream, bool want_q, int n_heads)
{
	armed_   = true;
	n_armed_ = n_heads;
	want_q_  = want_q;
	n_decodes_ += !stop_;
	const int n = b.n_tokens;
	for (int w = 0; w < n_heads; w++)
	{
		heads_[w].k_rows = 0;
		heads_[w].q_rows = 0;
		heads_[w].q_node = nullptr;
		if (want_q)
		{
			heads_[w].q.assign((size_t) n * head_dim_, 0.0f);
		}
	}
	b_slot_.resize((size_t) n);
	b_pos_.resize((size_t) n);
	b_tok_.resize((size_t) n);
	bool one_seq = true;
	for (int i = 0; i < n; i++)
	{
		b_slot_[(size_t) i] = b.seq_id[i][0];
		b_pos_[(size_t) i]  = b.pos[i];
		b_tok_[(size_t) i]  = b.token[i];
		one_seq = one_seq && b.seq_id[i][0] == b.seq_id[0][0];
	}
	order_.clear();
	if (!multi_stream || one_seq)
	{
		for (int i = 0; i < n; i++)
		{
			order_.push_back(i);
		}
		return;
	}
	std::vector<char> used((size_t) n, 0);
	std::vector<char> seen;
	for (int i = 0; i < n; i++)
	{
		const size_t s = (size_t) b_slot_[(size_t) i];
		if (s >= seen.size())
		{
			seen.resize(s + 1, 0);
		}
		if (seen[s])
		{
			fail("a lockstep batch carried two tokens of one sequence");
			return;
		}
		seen[s] = 1;
	}
	while (order_.size() < (size_t) n)
	{
		int last = -1;
		for (int i = 0; i < n; i++)
		{
			if (used[(size_t) i] || (last >= 0 && b_slot_[(size_t) i] != last + 1))
			{
				continue;
			}
			used[(size_t) i] = 1;
			order_.push_back(i);
			last = b_slot_[(size_t) i];
		}
	}
}

void LyricCursor::disarm()
{
	for (int w = 0; w < n_armed_ && armed_; w++)
	{
		if (heads_[w].k_rows != order_.size() || (want_q_ && heads_[w].q_rows != order_.size()))
		{
			fail("the rows the graph computed do not match the batch");
		}
	}
	armed_ = false;
}

void LyricCursor::on_k(Head & h, int which, ggml_tensor * t)
{
	if (t->type != GGML_TYPE_F32 || t->ne[0] != head_dim_ || t->ne[1] != n_head_kv_ || !ggml_is_contiguous(t))
	{
		fail("the K tensor is not the F32 [head_dim, n_head_kv, n_tokens] it should be");
		return;
	}
	const size_t n = (size_t) t->ne[2];
	if (h.k_rows + n > order_.size())
	{
		fail("the graph computed more K rows than the batch has");
		return;
	}
	tmp_.resize(n * n_head_kv_ * head_dim_);
	ggml_backend_tensor_get(t, tmp_.data(), 0, tmp_.size() * sizeof(float));
	for (size_t r = 0; r < n; r++)
	{
		const size_t bi  = (size_t) order_[h.k_rows + r];
		const size_t sl  = (size_t) b_slot_[bi];
		const size_t pos = (size_t) b_pos_[bi];
		if (sl >= slots_.size())
		{
			slots_.resize(sl + 1);
		}
		Slot & s = slots_[sl];
		// A slot refilled from the start holds nothing of its last song.
		if (pos == 0)
		{
			s.tok.clear();
		}
		if (s.tok.size() <= pos)
		{
			s.tok.resize(pos + 1, -1);
		}
		if (s.k[which].size() < (pos + 1) * head_dim_)
		{
			s.k[which].resize((pos + 1) * head_dim_);
		}
		s.tok[pos] = b_tok_[bi];
		memcpy(s.k[which].data() + pos * head_dim_,
		       tmp_.data() + (r * n_head_kv_ + h.kv_head) * head_dim_, head_dim_ * sizeof(float));
		// A slot refilled under its spans (a new job, a cut, a cleared prefix)
		// finds them again; the semantic tail never does.
		s.spans_ok = s.spans_ok && pos > (size_t) s.end;
	}
	h.k_rows += n;
}

void LyricCursor::on_q(Head & h, ggml_tensor * t)
{
	if (t->type != GGML_TYPE_F32 || t->ne[0] != head_dim_ || t->ne[1] != n_head_ || !ggml_is_contiguous(t))
	{
		fail("the Q tensor is not the F32 [head_dim, n_head, n_tokens] it should be");
		return;
	}
	const size_t n = (size_t) t->ne[2];
	if (h.q_rows + n > order_.size())
	{
		fail("the graph computed more Q rows than the batch has");
		return;
	}
	tmp_.resize(n * n_head_ * head_dim_);
	ggml_backend_tensor_get(t, tmp_.data(), 0, tmp_.size() * sizeof(float));
	for (size_t r = 0; r < n; r++)
	{
		memcpy(h.q.data() + (size_t) order_[h.q_rows + r] * head_dim_,
		       tmp_.data() + (r * n_head_ + h.head) * head_dim_, head_dim_ * sizeof(float));
	}
	if (&h == &heads_[NEXT_WORD])
	{
		// The score may be spread over several chunks, so its queries are kept.
		std::vector<float> & kept = slots_[(size_t) b_slot_[0]].q;
		const size_t         at   = (size_t) b_pos_[h.q_rows] * head_dim_;
		kept.resize(std::max(kept.size(), at + n * head_dim_));
		memcpy(kept.data() + at, h.q.data() + h.q_rows * head_dim_, n * head_dim_ * sizeof(float));
	}
	h.q_rows += n;
}

// The slot's prompt text is every token after EOD up to the first special one;
// the lyrics sit in it right after "\n[Lyrics]\n". The score is what lies
// between ABC_START and ABC_END.
void LyricCursor::find_spans(Slot & s, const LyricWords & w)
{
	s.for_words = &w;
	s.spans_ok  = true;
	s.lyr_a = s.lyr_b = s.abc_a = s.abc_b = 0;
	s.tok_word.clear();
	s.word_tok.assign(w.words.size(), -1);

	std::string         text;
	std::vector<size_t> offs;
	size_t              p = 1;
	for (; p < s.tok.size() && s.tok[p] >= 0 && s.tok[p] < EOD; p++)
	{
		offs.push_back(text.size());
		text += token_bytes(vocab_, s.tok[p]);
	}
	offs.push_back(text.size());
	const std::string key = "\n[Lyrics]\n";
	const size_t      k   = text.find(key);
	if (k != std::string::npos && !w.words.empty() &&
	    text.compare(k + key.size(), w.lyrics.size(), w.lyrics) == 0)
	{
		const size_t lb0 = k + key.size();
		const size_t lb1 = lb0 + w.lyrics.size();
		for (size_t i = 0; i + 1 < offs.size(); i++)
		{
			if (offs[i + 1] <= lb0 || offs[i] >= lb1)
			{
				continue;
			}
			if (s.lyr_b == 0)
			{
				s.lyr_a = (int) i + 1;
			}
			s.lyr_b = (int) i + 2;
			int word = -1;
			for (size_t b = std::max(offs[i], lb0) - lb0; b < std::min(offs[i + 1], lb1) - lb0; b++)
			{
				word = word < 0 ? w.byte_word[b] : word;
			}
			if (word >= 0 && s.word_tok[(size_t) word] < 0)
			{
				s.word_tok[(size_t) word] = (int) s.tok_word.size();
			}
			s.tok_word.push_back(word);
		}
		// A newline or punctuation token counts as the word after it.
		for (size_t i = s.tok_word.size() - 1; i-- > 0;)
		{
			s.tok_word[i] = s.tok_word[i] < 0 ? s.tok_word[i + 1] : s.tok_word[i];
		}
		int next = (int) s.tok_word.size() - 1;
		for (size_t i = s.word_tok.size(); i-- > 0;)
		{
			next = s.word_tok[i] = s.word_tok[i] < 0 ? next : s.word_tok[i];
		}
	}
	for (; p < s.tok.size(); p++)
	{
		if (s.tok[p] == ABC_START && s.abc_a == 0)
		{
			s.abc_a = (int) p + 1;
		} else if (s.tok[p] == ABC_END && s.abc_a > 0) {
			s.abc_b = (int) p;
			break;
		}
	}
	if (s.abc_b == 0)
	{
		s.abc_a = 0;
	}
	s.end = std::max(s.lyr_b, s.abc_b);
}

// softmax(q.k / sqrt(d)) over positions 0..pos, the head's real row, into `weight`; it is
// still to be divided by the sum, which is returned.
double LyricCursor::weigh(const float * q, const std::vector<float> & keys, int pos, std::vector<double> & weight) const
{
	const double scale = 1.0 / sqrt((double) head_dim_);
	double       mx    = -1e300;
	double       z     = 0;
	weight.resize((size_t) pos + 1);
	for (int j = 0; j <= pos; j++)
	{
		// Eight independent sums, so the compiler can vectorize without -ffast-math.
		const float * k      = keys.data() + (size_t) j * head_dim_;
		float         acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
		for (int d = 0; d < head_dim_; d += 8)
		{
			for (int e = 0; e < 8; e++)
			{
				acc[e] += q[d + e] * k[d + e];
			}
		}
		weight[(size_t) j] = ((acc[0] + acc[4]) + (acc[1] + acc[5]) + (acc[2] + acc[6]) + (acc[3] + acc[7])) * scale;
		mx = std::max(mx, weight[(size_t) j]);
	}
	for (int j = 0; j <= pos; j++)
	{
		weight[(size_t) j] = std::exp(weight[(size_t) j] - mx);
		z += weight[(size_t) j];
	}
	return z;
}

// What of the head's row falls on [a, b). `weight` is scratch.
LyricCursor::Focus LyricCursor::attend(const Slot & s, int which, int row, int pos, int a, int b,
	std::vector<double> & weight) const
{
	Focus        f;
	const double z    = weigh(heads_[which].q.data() + (size_t) row * head_dim_, s.k[which], pos, weight);
	double       mass = 0;
	double       peak = 0;
	for (int j = a; j < std::min(b, pos + 1); j++)
	{
		const double x = weight[(size_t) j];
		mass += x;
		if (f.tok < 0 || x > peak)
		{
			peak  = x;
			f.tok = j - a;
		}
	}
	f.mass = (float) (mass / z);
	f.peak = (float) (peak / z);
	return f;
}

CursorRead LyricCursor::read(int row, int slot, int pos, int frame, const LyricWords & w)
{
	CursorRead out;
	out.frame = frame;
	if (!broken_why_.empty())
	{
		if (!told_)
		{
			fprintf(stderr, "\nwarning: live cursor off: %s\n", broken_why_.c_str());
			told_ = true;
		}
		return out;
	}
	if ((size_t) slot >= slots_.size() || row < 0 || (size_t) (row + 1) * head_dim_ > heads_[LYRIC].q.size() ||
	    slots_[(size_t) slot].tok.size() <= (size_t) pos)
	{
		return out;
	}
	Slot & s = slots_[(size_t) slot];
	if (!s.spans_ok || s.for_words != &w)
	{
		find_spans(s, w);
	}
	if (s.lyr_b <= s.lyr_a || pos < s.end)
	{
		return out;
	}
	const double t0 = now_seconds();
	const Focus  f  = attend(s, LYRIC, row, pos, s.lyr_a, s.lyr_b, weight_);
	out.ok   = true;
	out.mass = f.mass;
	out.word = s.tok_word[(size_t) f.tok];
	out.line = out.word < 0 ? -1 : w.word_line[(size_t) out.word];
	n_reads_++;
	t_read_ += now_seconds() - t0;
	return out;
}

void LyricCursor::read_trace(int first, const LyricWords & w, std::vector<float> & rows)
{
	const int n    = (int) b_pos_.size();
	const int row0 = std::max(0, first - b_pos_[0]);
	if (!broken_why_.empty() || row0 >= n)
	{
		return;
	}
	Slot & s = slots_[(size_t) b_slot_[0]];
	if (!s.spans_ok || s.for_words != &w)
	{
		find_spans(s, w);
		score_.clear();
		score_token_byte_.clear();
		for (int p = s.abc_a; p < s.abc_b; p++)
		{
			score_token_byte_.push_back((int) score_.size());
			score_ += token_bytes(vocab_, s.tok[(size_t) p]);
		}
		notes_ = score_notes(score_);
	}
	const size_t base = rows.size();
	rows.resize(base + (size_t) (n - row0) * CURSOR_COLUMNS);

	// Every row reads the whole song before it: worth a few threads.
	const int                n_threads = std::max(1, std::min(8, (int) std::thread::hardware_concurrency() / 2));
	std::vector<std::thread> pool;
	for (int k = 0; k < n_threads; k++)
	{
		pool.emplace_back([&, k]()
		{
			std::vector<double> weight;
			for (int i = row0 + k; i < n; i += n_threads)
			{
				float * r = rows.data() + base + (size_t) (i - row0) * CURSOR_COLUMNS;
				r[CT_WORD] = r[CT_LINE] = r[CT_LYRIC_TOKEN] = r[CT_NOTE] = r[CT_SCORE_TOKEN] = -1;
				r[CT_LYRIC_MASS] = r[CT_LYRIC_PEAK] = r[CT_SCORE_MASS] = r[CT_SCORE_PEAK] = 0;
				if (s.lyr_b > s.lyr_a)
				{
					const Focus f    = attend(s, LYRIC, i, b_pos_[(size_t) i], s.lyr_a, s.lyr_b, weight);
					const int   word = s.tok_word[(size_t) f.tok];
					r[CT_WORD]        = (float) word;
					r[CT_LINE]        = word < 0 ? -1.0f : (float) w.word_line[(size_t) word];
					r[CT_LYRIC_MASS]  = f.mass;
					r[CT_LYRIC_PEAK]  = f.peak;
					r[CT_LYRIC_TOKEN] = (float) f.tok;
				}
				if (s.abc_b > s.abc_a)
				{
					const Focus f = attend(s, SCORE, i, b_pos_[(size_t) i], s.abc_a, s.abc_b, weight);
					// A token without a note in it (a bar line, a chord symbol) counts
					// as the note after it, like the lyrics' punctuation.
					size_t b = (size_t) score_token_byte_[(size_t) f.tok];
					while (b < score_.size() && notes_.byte_note[b] < 0)
					{
						b++;
					}
					r[CT_NOTE]        = b < score_.size() ? (float) notes_.byte_note[b] : -1.0f;
					r[CT_SCORE_MASS]  = f.mass;
					r[CT_SCORE_PEAK]  = f.peak;
					r[CT_SCORE_TOKEN] = (float) f.tok;
				}
			}
		});
	}
	for (std::thread & t : pool)
	{
		t.join();
	}
}

std::vector<float> LyricCursor::looked(const std::vector<int> & notes, const LyricWords & w) const
{
	const size_t        W = w.words.size();
	const Slot &        s = slots_[(size_t) b_slot_[0]];
	std::vector<float>  out(notes.size() * W, 0.0f);
	std::vector<double> weight;
	for (size_t k = 0; k < notes.size() && s.lyr_b > s.lyr_a; k++)
	{
		const auto after = std::upper_bound(score_token_byte_.begin(), score_token_byte_.end(), notes_.begin[(size_t) notes[k]]);
		const int  pos   = s.abc_a + (int) (after - score_token_byte_.begin()) - 1;
		const double z   = weigh(s.q.data() + (size_t) pos * head_dim_, s.k[NEXT_WORD], pos, weight);
		for (size_t i = 0; i < W; i++)
		{
			const int next = i + 1 < W ? s.word_tok[i + 1] : (int) s.tok_word.size() - 1;
			double    sum  = 0;
			for (int t = s.word_tok[i] + 1; t <= next; t++)
			{
				sum += weight[(size_t) (s.lyr_a + t)];
			}
			out[k * W + i] = (float) (sum / z);
		}
	}
	return out;
}

void LyricCursor::report() const
{
	printf("live cursor: %lld readouts, %.3f ms copying Q/K out per decode, %.3f ms per readout%s\n",
	       n_reads_, n_decodes_ > 0 ? 1000 * t_copy_ / n_decodes_ : 0,
	       n_reads_ > 0 ? 1000 * t_read_ / n_reads_ : 0,
	       broken_why_.empty() ? "" : (" — OFF: " + broken_why_).c_str());
}

// ------------------------------------------------------------ the display ---

bool parse_live_cursor_arg(const std::string & arg, int & mode)
{
	if (arg == "--live-cursor" || arg == "--live-cursor=tty")
	{
		mode = CURSOR_TTY;
	} else if (arg == "--live-cursor=plain") {
		mode = CURSOR_PLAIN;
	} else if (arg.rfind("--live-cursor=", 0) == 0) {
		die("%s: the live cursor is tty or plain", arg.c_str());
	} else {
		return false;
	}
	return true;
}

int cursor_view_mode(int mode)
{
#ifdef _WIN32
	const bool tty = _isatty(_fileno(stderr)) != 0;
#else
	const bool tty = isatty(fileno(stderr)) != 0;
#endif
	if (mode == CURSOR_TTY && !tty)
	{
		fprintf(stderr, "live cursor: stderr is not a terminal, nothing is drawn "
		        "(--live-cursor=plain logs it)\n");
		return CURSOR_OFF;
	}
	return mode;
}

CursorView::CursorView(int mode) : mode_(mode)
{
#ifndef _WIN32
	winsize ws;
	if (ioctl(fileno(stderr), TIOCGWINSZ, &ws) == 0 && ws.ws_col > 20)
	{
		width_ = ws.ws_col;
	}
#endif
}

void CursorView::clear()
{
	if (drawn_)
	{
		fputs("\r\033[K", stderr);
		fflush(stderr);
		drawn_ = false;
	}
}

void CursorView::show(const CursorRead & r, const LyricWords & w, const std::string & tag)
{
	if (mode_ != CURSOR_TTY && mode_ != CURSOR_PLAIN)
	{
		return;
	}
	if (!r.ok)
	{
		return;
	}
	const bool   sung = r.mass >= (sung_ ? SUNG_LEAVE : SUNG_ENTER);
	sung_ = sung;
	const double t    = r.frame / FRAME_RATE;
	const int    mm   = (int) (t / 60);
	const double ss   = t - 60 * mm;
	if (mode_ == CURSOR_PLAIN)
	{
		if (r.word == last_word_ && sung == last_sung_)
		{
			return;
		}
		last_word_ = r.word;
		last_sung_ = sung;
		if (!sung || r.word < 0)
		{
			fprintf(stderr, "%scursor %d:%05.2f rest  mass %.2f\n", tag.c_str(), mm, ss, r.mass);
			return;
		}
		const std::string & line = w.lines[(size_t) r.line];
		const int           a    = w.word_begin[(size_t) r.word];
		const int           e    = w.word_end[(size_t) r.word];
		fprintf(stderr, "%scursor %d:%05.2f w%d l%d mass %.2f  %s[%s]%s\n", tag.c_str(), mm, ss,
		        r.word, r.line, r.mass, line.substr(0, (size_t) a).c_str(),
		        line.substr((size_t) a, (size_t) (e - a)).c_str(), line.substr((size_t) e).c_str());
		return;
	}

	const double now = now_seconds();
	if (now - t_last_ < REDRAW_SECONDS)
	{
		return;
	}
	t_last_ = now;
	char head[64];
	snprintf(head, sizeof(head), "%s%s %d:%04.1f  ", tag.c_str(), sung ? "\xe2\x99\xaa" : " ", mm, ss);
	std::string out = "\r\033[K";
	out += head;
	if (r.word < 0)
	{
		out += "\033[2m(end of the lyrics)\033[0m";
	} else {
		// The line, cut to the terminal around the word: columns are counted as
		// UTF-8 lead bytes, close enough for lyrics.
		const std::string & line  = w.lines[(size_t) r.line];
		const int           a     = w.word_begin[(size_t) r.word];
		const int           e     = w.word_end[(size_t) r.word];
		const int           room  = std::max(20, width_ - (int) strlen(head) - 2);
		int                 from  = 0;
		int                 to    = (int) line.size();
		auto cols = [&](int x, int y)
		{
			int c = 0;
			for (int i = x; i < y; i++)
			{
				c += ((unsigned char) line[(size_t) i] & 0xC0) != 0x80;
			}
			return c;
		};
		while (cols(from, to) > room && to > e)
		{
			to--;
		}
		while (cols(from, to) > room && from < a)
		{
			from++;
		}
		while (from > 0 && ((unsigned char) line[(size_t) from] & 0xC0) == 0x80)
		{
			from--;
		}
		while (to < (int) line.size() && ((unsigned char) line[(size_t) to] & 0xC0) == 0x80)
		{
			to++;
		}
		// Sung: the line plain and the word reversed. Resting: all of it dim,
		// the word the head is parked on underlined.
		const char * base = sung ? "" : "\033[2m";
		const char * mark = sung ? "\033[1;7m" : "\033[2;4m";
		out += base;
		out += line.substr((size_t) from, (size_t) (a - from));
		out += "\033[0m";
		out += mark;
		out += line.substr((size_t) a, (size_t) (e - a));
		out += "\033[0m";
		out += base;
		out += line.substr((size_t) e, (size_t) (to - e));
		out += "\033[0m";
	}
	fflush(stdout);
	fputs(out.c_str(), stderr);
	fflush(stderr);
	drawn_ = true;
}
