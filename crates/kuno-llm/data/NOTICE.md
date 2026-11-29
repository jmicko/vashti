# Bundled data

`qwen4exp-expert-profile.bin`, `qwen4exp-draft-vocab.bin` and `qwen4exp-draft-vocab-en.bin` come from Strata
(https://github.com/Niko1221/Strata, tag v0.1.41, commit fb58e0dbc8399662c0e47c76578c6e878b14f6cf,
`data/expert-profile.bin`, `data/draft_vocab.bin` and `data/draft_vocab_en.bin`), under its MIT license:

MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

The profile ranks (block, expert) pairs by routing frequency over Strata's public traces (no
request data of ours). The draft vocabulary lists the token ids the draft head scores.

`glm5next-expert-profile.bin` is ours: the same format, counts of GLM 5.3 Flash's routed choices
while it answered a fixed corpus of 16 synthetic prompts (stories, code, maths, translation,
summaries; `glm_greedy` with PROMPTS_FILE and KUNO_LLM_PROFILE_OUT), no request data.
