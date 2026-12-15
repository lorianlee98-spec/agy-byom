# internal/protocol · L2

Parent: [AGENTS.md](../../AGENTS.md)

- `gemini.go`: Gemini wire types and thought-signature encoding.
- `anthropic.go`: Anthropic wire types, request signals and agent classification.
- `signals_test.go`: Request-size, subagent and compaction detection cases.
- `translate_req.go`: Gemini to Anthropic translation and shared schema conversion.
- `translate_resp.go`: Anthropic response and event-stream translation.
- `translate_test.go`: Anthropic conversions and shared request contracts.
- `efforts_test.go`: Reasoning levels across provider dialects.
- `kiro.go`: Kiro conversation mapping and event decoding.
- `kiro_test.go`: Kiro conversation, media and stream cases.
- `openai.go`: Chat Completions conversion and stream assembly.
- `openai_test.go`: Chat Completions request and response scenarios.
- `openai_fix_test.go`: Compatibility flags, signatures and tool history.
- `responses.go`: Responses request dialects, history encoding and replay.
- `responses_tools.go`: Defines the tool batch boundary for Responses and trimming. Matches results by call ID or unique name.
- `responses_output.go`: Converts Responses JSON and SSE to Gemini replies.
- `responses_handoff.go`: Identifies completed dispatches awaiting a later host turn.
- `responses_handoff_test.go`: Checks dispatch, failure, reply and steering boundaries.
- `responses_test.go`: Batch integrity, stream endings, replay and usage checks.
- `responses_codex_test.go`: Codex-specific schemas, instructions and SSE.
- `replay_cache.go`: Bounded in-memory provider reasoning and call replay.
- `replay_cache_test.go`: Replay scope, expiration, size bounds and copying.
- `sanitize.go`: Repairs unmatched Anthropic tool calls and results.
- `sanitize_test.go`: Orphan, duplicate and nested result cases.
- `tool_args.go`: Session scope and schema-aware tool argument normalization.
- `tool_args_test.go`: Argument shapes and session isolation cases.
- `trim.go`: Fits Gemini turns and complete tool batches to the input budget.
- `trim_test.go`: Turn integrity and media accounting under trimming.

[PROTOCOL]: 变更时更新此头部，然后检查Agents.md
