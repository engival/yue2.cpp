cmake_minimum_required(VERSION 3.16)
project(yue2.cpp LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
	set(CMAKE_BUILD_TYPE Release)
endif()

option(GGML_VULKAN "Build the ggml Vulkan backend" ON)

# ggml comes from llama.cpp/ggml — one copy in the process, shared by both targets.
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON   OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES  OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS     OFF CACHE BOOL "" FORCE)
add_subdirectory(llama.cpp)

# -Wall/-Wextra from llama.cpp are directory-scoped, so ask for them here too.
if(MSVC)
	set(YUE2_WARN_FLAGS /W4)
else()
	set(YUE2_WARN_FLAGS -Wall -Wextra -Wshadow)
endif()

# libFLAC 1.5 (system) writes the 24-bit output `yue2 song --out X.flac` produces.
find_package(PkgConfig REQUIRED)
pkg_check_modules(FLAC REQUIRED IMPORTED_TARGET flac)

# libopusenc is optional: with it, an output named X.opus is encoded as Ogg Opus;
# without it, the stages refuse such a name while parsing their arguments.
option(YUE2_OPUS "Opus output via libopusenc when it is installed" ON)
if(YUE2_OPUS)
	pkg_check_modules(OPUSENC IMPORTED_TARGET libopusenc)
endif()
if(YUE2_OPUS AND OPUSENC_FOUND)
	message(STATUS "yue2: Opus output enabled (libopusenc ${OPUSENC_VERSION})")
else()
	message(STATUS "yue2: Opus output disabled (no libopusenc; FLAC and WAV only)")
endif()

# Everything that compiles src/stage_vae.cpp needs the writer and its flag.
function(yue2_add_opus target)
	if(YUE2_OPUS AND OPUSENC_FOUND)
		target_compile_definitions(${target} PRIVATE YUE2_HAVE_OPUS)
		target_link_libraries(${target} PRIVATE PkgConfig::OPUSENC)
	endif()
endfunction()

# Each stage is one translation unit with its own Model/Builder/Graph behind an
# anonymous namespace, so the per-stage binaries and `yue2` can share the source.
add_executable(yue2-vae src/yue2-vae.cpp src/stage_vae.cpp)
target_include_directories(yue2-vae PRIVATE src)
target_link_libraries(yue2-vae PRIVATE ggml PkgConfig::FLAC)
target_compile_options(yue2-vae PRIVATE ${YUE2_WARN_FLAGS})
yue2_add_opus(yue2-vae)

# Everything that compiles src/stage_ar.cpp also needs the EAGLE-3 draft head's
# runtime (SPEC_DRAFT.md), whose API is in llama.cpp's staging header
# src/llama-ext.h rather than include/llama.h. That header is experimental, so
# the switch lets a llama.cpp bump that breaks it never block a build: OFF
# compiles the inline stubs of src/draft_eagle3.hpp and `--draft` is refused.
option(YUE2_EAGLE3 "EAGLE-3 speculative decoding (--draft); uses llama.cpp's experimental llama-ext.h" ON)
message(STATUS "yue2: EAGLE-3 speculative decoding (--draft) ${YUE2_EAGLE3}")
function(yue2_add_draft target)
	# The live lyric cursor (--live-cursor) goes wherever src/stage_ar.cpp does.
	target_sources(${target} PRIVATE src/lyric_cursor.cpp src/score_map.cpp)
	if(YUE2_EAGLE3)
		target_sources(${target} PRIVATE src/draft_eagle3.cpp)
		target_include_directories(${target} SYSTEM PRIVATE llama.cpp/src)
		target_compile_definitions(${target} PRIVATE YUE2_HAVE_EAGLE3)
	endif()
endfunction()

# ACE Music's language model as a second writer (SPEC_ACE.md): acemusic.cpp's
# headers, vendored in src/ace/ and read as system headers, since they are kept as
# upstream has them. OFF compiles the stubs of src/ace_writer.hpp.
option(YUE2_ACE "ACE Music's language model as a score writer (yue2 ace-score, \"writers\")" ON)
message(STATUS "yue2: ACE Music score writer ${YUE2_ACE}")
if(YUE2_ACE)
	find_package(Threads REQUIRED)
	add_library(yue2-yyjson STATIC src/ace/yyjson/yyjson.c)
	target_include_directories(yue2-yyjson SYSTEM INTERFACE src/ace/yyjson)
	if(MSVC)
		target_compile_options(yue2-yyjson PRIVATE /W0)
	else()
		target_compile_options(yue2-yyjson PRIVATE -w)
	endif()
endif()
function(yue2_add_ace target)
	if(YUE2_ACE)
		target_sources(${target} PRIVATE src/ace_writer.cpp)
		target_include_directories(${target} SYSTEM PRIVATE src/ace)
		target_compile_definitions(${target} PRIVATE YUE2_HAVE_ACE)
		target_link_libraries(${target} PRIVATE yue2-yyjson Threads::Threads vendor::nlohmann)
	endif()
endfunction()

# vendor::hash gives us llama.cpp's SHA-256 (hash_sha256_hex) and vendor::nlohmann
# the JSON header — both are built unconditionally by llama.cpp/vendor.
add_executable(yue2-ar src/yue2-ar.cpp src/stage_ar.cpp)
target_include_directories(yue2-ar PRIVATE src)
target_link_libraries(yue2-ar PRIVATE llama ggml vendor::hash vendor::nlohmann)
target_compile_options(yue2-ar PRIVATE ${YUE2_WARN_FLAGS})
yue2_add_draft(yue2-ar)
yue2_add_ace(yue2-ar)

# Stage 3: the NAR flow-matching half, raw ggml only (SPEC_NAR.md section 4.1).
# vendor::nlohmann is for nothing but the safetensors header of --nar-lora.
add_executable(yue2-nar src/yue2-nar.cpp src/stage_nar.cpp)
target_include_directories(yue2-nar PRIVATE src)
target_link_libraries(yue2-nar PRIVATE ggml vendor::nlohmann)
target_compile_options(yue2-nar PRIVATE ${YUE2_WARN_FLAGS})

# Stage 4: one binary for the whole song (SPEC_SINGLE.md). `yue2 song` runs the
# AR and NAR in this process and the VAE as a child of it, because ggml-vulkan's
# F32-exactness switch is read once per device init (SPEC_SINGLE.md section 2.2).
# `yue2 --version`: the tag or commit this tree was configured from (a source
# tarball without .git says "unknown"). Re-run cmake to refresh it.
execute_process(COMMAND git describe --tags --always --dirty
	WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
	OUTPUT_VARIABLE YUE2_VERSION OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT YUE2_VERSION)
	set(YUE2_VERSION unknown)
endif()
message(STATUS "yue2: version ${YUE2_VERSION}")

add_executable(yue2 src/yue2.cpp src/stage_song.cpp src/stage_ace.cpp
	src/stage_ar.cpp src/stage_nar.cpp src/stage_vae.cpp src/convert.cpp)
target_include_directories(yue2 PRIVATE src)
target_link_libraries(yue2 PRIVATE llama ggml vendor::hash vendor::nlohmann PkgConfig::FLAC)
target_compile_options(yue2 PRIVATE ${YUE2_WARN_FLAGS})
target_compile_definitions(yue2 PRIVATE YUE2_VERSION="${YUE2_VERSION}")
yue2_add_opus(yue2)
yue2_add_draft(yue2)
yue2_add_ace(yue2)

# `yue2 convert` (SPEC_CONVERT.md) reproduces numpy's float rounding bit for
# bit, so no multiply may be fused into an add behind its back. Plain if()
# rather than $<CXX_COMPILER_FRONTEND_VARIANT:...>, which needs CMake 3.30.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
	set(YUE2_NO_FP_CONTRACT /clang:-ffp-contract=off)   # clang-cl
elseif(MSVC)
	set(YUE2_NO_FP_CONTRACT /fp:strict)
else()
	set(YUE2_NO_FP_CONTRACT -ffp-contract=off)          # GCC, Clang, AppleClang
endif()
set_source_files_properties(src/convert.cpp PROPERTIES COMPILE_OPTIONS ${YUE2_NO_FP_CONTRACT})

# Stage 6: the sparse sampler's differential test (SPEC_SAMPLER.md §4.2). It
# includes src/stage_ar.cpp to reach both samplers in its anonymous namespace,
# so it tests the shipping code rather than a copy. Tests only — off by default,
# never installed: cmake -B build_sampler -DYUE2_BUILD_TESTS=ON
option(YUE2_BUILD_TESTS "Build the tests-only targets (yue2-sampler-diff, yue2-bars, ...)" OFF)
if(YUE2_BUILD_TESTS)
	add_executable(yue2-sampler-diff tests/sampler_diff.cpp)
	target_include_directories(yue2-sampler-diff PRIVATE src)
	target_link_libraries(yue2-sampler-diff PRIVATE llama ggml vendor::hash vendor::nlohmann)
	target_compile_options(yue2-sampler-diff PRIVATE ${YUE2_WARN_FLAGS})
	yue2_add_draft(yue2-sampler-diff)

	# Stage 7: the score template's bar counter and parser (SPEC_TEMPLATE.md §4),
	# included the same way and for the same reason.
	add_executable(yue2-bars tests/bars.cpp)
	target_include_directories(yue2-bars PRIVATE src)
	target_link_libraries(yue2-bars PRIVATE llama ggml vendor::hash vendor::nlohmann)
	target_compile_options(yue2-bars PRIVATE ${YUE2_WARN_FLAGS})
	yue2_add_draft(yue2-bars)

	# Stage 7 (guidance): the weight curves, the branch lifecycle rule and every
	# request error of SPEC_GUIDANCE.md §2.3/§2.4 — no model, no device.
	add_executable(yue2-guidance tests/guidance.cpp)
	target_include_directories(yue2-guidance PRIVATE src)
	target_link_libraries(yue2-guidance PRIVATE llama ggml vendor::hash vendor::nlohmann)
	target_compile_options(yue2-guidance PRIVATE ${YUE2_WARN_FLAGS})
	yue2_add_draft(yue2-guidance)

	# The cursors' word and note counting (src/lyric_cursor.hpp) and the way from attention
	# to a word per note (src/score_map.hpp) - no model.
	add_executable(yue2-cursor-words tests/cursor_words.cpp src/lyric_cursor.cpp src/score_map.cpp)
	target_include_directories(yue2-cursor-words PRIVATE src)
	target_link_libraries(yue2-cursor-words PRIVATE llama ggml)
	target_compile_options(yue2-cursor-words PRIVATE ${YUE2_WARN_FLAGS})

	# Stage 9 (handover): the offset measurement of SPEC_HANDOVER.md §4, the
	# forced history of §5 and every request error of §2 — synthetic streams
	# and a score in a string, so no model and no device either.
	add_executable(yue2-handover tests/handover.cpp)
	target_include_directories(yue2-handover PRIVATE src)
	target_link_libraries(yue2-handover PRIVATE llama ggml vendor::hash vendor::nlohmann)
	target_compile_options(yue2-handover PRIVATE ${YUE2_WARN_FLAGS})
	yue2_add_draft(yue2-handover)

	# yue2 convert: the numpy float32 exp port against a hash of numpy's own
	# outputs (tests/numpy_exp_ref.py) - CPU only, no model.
	add_executable(yue2-numpy-exp tests/numpy_exp.cpp)
	target_include_directories(yue2-numpy-exp PRIVATE src)
	target_link_libraries(yue2-numpy-exp PRIVATE ggml vendor::hash vendor::nlohmann)
	target_compile_options(yue2-numpy-exp PRIVATE ${YUE2_WARN_FLAGS})
	set_source_files_properties(tests/numpy_exp.cpp PROPERTIES COMPILE_OPTIONS ${YUE2_NO_FP_CONTRACT})

	# ACE's writer: pausing, appending, saving and going back. Needs the model and
	# a device, so smoke-test.sh does not run it.
	if(YUE2_ACE)
		add_executable(yue2-ace-writer tests/ace_writer.cpp)
		target_include_directories(yue2-ace-writer PRIVATE src)
		target_link_libraries(yue2-ace-writer PRIVATE ggml)
		target_compile_options(yue2-ace-writer PRIVATE ${YUE2_WARN_FLAGS})
		yue2_add_ace(yue2-ace-writer)
	endif()

	# Stage 12 (draft): the speculative accept/residual math of SPEC_DRAFT.md §4.2
	# — chi-square of the emitted tokens against p over sparse random pairs. A
	# header-only unit, so this one includes nothing but src/draft_accept.hpp.
	add_executable(yue2-draft-accept tests/draft_accept.cpp)
	target_include_directories(yue2-draft-accept PRIVATE src)
	target_compile_options(yue2-draft-accept PRIVATE ${YUE2_WARN_FLAGS})
endif()
