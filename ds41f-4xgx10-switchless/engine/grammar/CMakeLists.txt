# Grammar-constrained decoding, the host side (docs/structured-output.md): xgrammar (Apache-2.0, pinned) behind
# grammar.h, its unit and reference tests, and the CPU mock engine. Host C++ only, so it also builds alone, without
# CUDA: cmake -S engine/grammar -B build-grammar && cmake --build build-grammar -j && ctest --test-dir build-grammar
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.24)
  project(dsgb10_grammar LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
  endif()
  set(DSGB10_RANKS "4" CACHE STRING "Tensor parallel rank count (4 or 8)")
  add_compile_definitions(DSGB10_RANKS=${DSGB10_RANKS})
  include_directories(${CMAKE_CURRENT_SOURCE_DIR}/..)
  enable_testing()
  set(DSGB10_GRAMMAR_ALONE ON)
endif()

# xgrammar v0.2.8, by commit. Offline builds: -DDSGB10_XGRAMMAR_DIR=<a checkout of that commit with the
# 3rdparty/dlpack submodule>.
set(DSGB10_XGRAMMAR_COMMIT 97787376faee5ed8466cfad57c99855e4ce2f6aa)
set(DSGB10_XGRAMMAR_DIR "" CACHE PATH "xgrammar sources at the pinned commit (empty: fetched)")
if(DSGB10_XGRAMMAR_DIR)
  set(xg ${DSGB10_XGRAMMAR_DIR})
else()
  include(FetchContent)
  FetchContent_Declare(xgrammar_src
    GIT_REPOSITORY https://github.com/mlc-ai/xgrammar.git
    GIT_TAG ${DSGB10_XGRAMMAR_COMMIT}
    GIT_SUBMODULES 3rdparty/dlpack
    SOURCE_SUBDIR none)  # the sources only: its own CMake wants Python bindings and -Werror
  FetchContent_MakeAvailable(xgrammar_src)
  set(xg ${xgrammar_src_SOURCE_DIR})
endif()
if(NOT EXISTS ${xg}/cpp/grammar_matcher.cc OR NOT EXISTS ${xg}/3rdparty/dlpack/include/dlpack/dlpack.h)
  message(FATAL_ERROR "xgrammar sources (with 3rdparty/dlpack) not found in '${xg}'")
endif()
# One fix to the pinned sources (noted in NOTICE). A JSON string with minLength / maxLength is generated from a
# character class that leaves out the control characters U+0000..U+001F, so such a string may hold a raw tab and the
# reply is then not JSON (present in v0.2.8 and v0.2.9; the unbounded string's class has the range). The configure
# fails if the line is no longer there, so a new pin cannot lose the fix silently.
file(READ ${xg}/cpp/json_schema_converter.cc xg_conv)
set(xg_bad "builder_.AddCharacterClass({{'\"', '\"'}, {'\\\\', '\\\\'}, {'\\r', '\\r'}, {'\\n', '\\n'}}, true);")
set(xg_good "builder_.AddCharacterClass({{0, 0x1f}, {'\"', '\"'}, {'\\\\', '\\\\'}, {'\\r', '\\r'}, {'\\n', '\\n'}}, true);")
string(FIND "${xg_conv}" "${xg_good}" xg_has_good)
string(FIND "${xg_conv}" "${xg_bad}" xg_has_bad)
if(xg_has_good EQUAL -1)
  if(xg_has_bad EQUAL -1)
    message(FATAL_ERROR "xgrammar: the bounded-string character class to fix was not found in json_schema_converter.cc")
  endif()
  string(REPLACE "${xg_bad}" "${xg_good}" xg_conv "${xg_conv}")
  file(WRITE ${xg}/cpp/json_schema_converter.cc "${xg_conv}")
  message(STATUS "xgrammar: fixed the bounded-string character class (control characters)")
endif()
file(GLOB_RECURSE xg_src CONFIGURE_DEPENDS ${xg}/cpp/*.cc)
list(FILTER xg_src EXCLUDE REGEX "/cpp/tvm_ffi/.*\\.cc$")
add_library(dsgb10_xgrammar STATIC ${xg_src})
target_include_directories(dsgb10_xgrammar SYSTEM PUBLIC ${xg}/include ${xg}/3rdparty/picojson ${xg}/3rdparty/dlpack/include)
target_compile_definitions(dsgb10_xgrammar PUBLIC XGRAMMAR_ENABLE_CPPTRACE=0)
target_compile_options(dsgb10_xgrammar PRIVATE -O3 -w)
set_target_properties(dsgb10_xgrammar PROPERTIES CXX_STANDARD 17 POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)
add_library(dsgb10_grammar STATIC grammar.cpp)
target_link_libraries(dsgb10_grammar PRIVATE dsgb10_xgrammar PUBLIC Threads::Threads)

# Host tests. The matcher tests need the checkpoint's tokenizer.json: DSGB10_TOKENIZER=<path> (or the first
# argument); without it they are skipped (exit 77).
add_executable(grammar_tests tests/grammar_tests.cpp)
target_link_libraries(grammar_tests dsgb10_grammar)
add_test(NAME grammar_tests COMMAND grammar_tests)
set_tests_properties(grammar_tests PROPERTIES SKIP_RETURN_CODE 77)
# The CPU reference of the masked sampler and of masked certification, and the fuzz of
# masked certification = masked exact. No tokenizer, no GPU.
add_executable(sampler_ref_tests tests/sampler_ref_tests.cpp)
add_test(NAME sampler_ref_tests COMMAND sampler_ref_tests)
# The CPU mock engine: rank 0's protocol with a real matcher and the reference sampler over synthetic logits
# (end-to-end HTTP tests of dsfront without GPUs: tools/grammar/e2e_mock.py).
add_executable(dsgb10_grammar_mock tools/mock_engine.cpp)
target_link_libraries(dsgb10_grammar_mock dsgb10_grammar)
