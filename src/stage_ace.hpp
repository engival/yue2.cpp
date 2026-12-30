// `yue2 ace-score`: ACE Music's language model writes a request's plan and score
// on its own (SPEC_ACE.md, milestone 1). src/STATUS_ACE.md.
#pragma once

#include "common/lora.hpp"

#include <cstdint>
#include <string>
#include <vector>

struct AceScoreParams
{
	std::string model;               // -m; "" = ACE_MODEL_FILE beside the binary
	std::vector<lora::Spec> lora;    // --ace-lora
	std::string request_path;
	std::string artifacts;
	std::string device   = "vulkan";
	int         gpu      = 0;
	bool        has_seed = false;
	uint64_t    seed     = 0;
};

// ACE's GGUF: the one the command line names, else ACE_MODEL_FILE beside the binary.
std::string ace_model_path(const std::string & given);

AceScoreParams parse_ace_score_args(const char * argv0, int argc, char ** argv);
int run_ace_score(const AceScoreParams & p);
