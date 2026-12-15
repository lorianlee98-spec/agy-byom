// [INPUT]: Responses JSON and SSE, Gemini tool schemas and the replay cache.
// [OUTPUT]: Gemini replies, ordered call batches and disjoint usage counters.
// [POS]: Shares terminal validation and tool identity across streaming and unary delivery.
// [PROTOCOL]: 变更时更新此头部，然后检查Agents.md
package protocol

import (
	"bufio"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"io"
	"strings"
)

// ResponsesUnaryToGemini converts a completed Responses object to Gemini.
// Optional trailing arguments: a *ReplayCache and/or a *ToolResponseContext.
func ResponsesUnaryToGemini(resp *ResponsesObject, modelLabel string, officialOpenAI bool, extras ...any) (*GeminiResponse, UsageSnapshot, error) {
	usage := extractResponsesUsage(resp)
	parts, finish, err := extractResponsesCompletedParts(resp, officialOpenAI, true, extras...)
	if err != nil {
		return nil, usage, err
	}
	return &GeminiResponse{
		ResponseID:   resp.ID,
		ModelVersion: modelLabel,
		Candidates: []GeminiCandidate{{
			Index:        0,
			FinishReason: finish,
			Content:      &GeminiContent{Role: "model", Parts: parts},
		}},
		UsageMetadata: toGeminiUsage(usage),
	}, usage, nil
}

// StreamResponsesToGemini reads a Responses SSE stream. Optional trailing
// arguments mirror ResponsesUnaryToGemini.
func StreamResponsesToGemini(src io.Reader, modelLabel string, officialOpenAI bool, emitChunk func(*GeminiResponse) error, extras ...any) (UsageSnapshot, error) {
	var usage UsageSnapshot
	var completed *ResponsesObject
	var finishReason = "STOP"
	sawTextDelta := false
	sawValidEvent := false
	sawTool := false
	var lastMalformed string

	scanner := bufio.NewScanner(src)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)

	for completed == nil && scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "" || payload == "[DONE]" {
			if payload == "[DONE]" {
				break
			}
			continue
		}

		var ev ResponsesStreamEvent
		if err := json.Unmarshal([]byte(payload), &ev); err != nil {
			// Skip a malformed line, but remember it: if the entire stream
			// carries no valid event we must fail instead of emitting STOP.
			lastMalformed = payload
			continue
		}

		sawTool = sawTool || ev.announcesToolCall()
		// Only events we actually handle count as valid; unknown types
		// (e.g. response.in_progress) alone must not mask an empty stream.
		switch ev.Type {
		case "response.created",
			"response.output_text.delta", "response.refusal.delta",
			"response.reasoning_summary_text.delta", "response.reasoning_text.delta",
			"response.completed", "response.incomplete",
			"response.failed", "error":
			sawValidEvent = true
		}

		switch ev.Type {
		case "response.created":
			if ev.Response != nil && ev.Response.ID != "" {
				usage.ResponseID = ev.Response.ID
			}
		case "response.output_text.delta", "response.refusal.delta":
			if ev.Delta != "" {
				sawTextDelta = true
				if err := emitChunk(&GeminiResponse{
					ResponseID:   usage.ResponseID,
					ModelVersion: modelLabel,
					Candidates: []GeminiCandidate{{
						Index:   0,
						Content: &GeminiContent{Role: "model", Parts: []GeminiPart{{Text: ev.Delta}}},
					}},
				}); err != nil {
					return usage, err
				}
			}
		case "response.reasoning_summary_text.delta", "response.reasoning_text.delta":
			if ev.Delta != "" {
				if err := emitChunk(&GeminiResponse{
					ResponseID:   usage.ResponseID,
					ModelVersion: modelLabel,
					Candidates: []GeminiCandidate{{
						Index:   0,
						Content: &GeminiContent{Role: "model", Parts: []GeminiPart{{Text: ev.Delta, Thought: true}}},
					}},
				}); err != nil {
					return usage, err
				}
			}
		case "response.completed", "response.incomplete":
			if ev.Response != nil {
				completed = ev.terminalResponse()
				usage = extractResponsesUsage(completed)
				toolParts, fr, err := extractResponsesCompletedParts(completed, officialOpenAI, !sawTextDelta, extras...)
				if err != nil {
					return usage, err
				}
				finishReason = fr
				if len(toolParts) > 0 {
					if err := emitChunk(&GeminiResponse{
						ResponseID:   usage.ResponseID,
						ModelVersion: modelLabel,
						Candidates: []GeminiCandidate{{
							Index:   0,
							Content: &GeminiContent{Role: "model", Parts: toolParts},
						}},
					}); err != nil {
						return usage, err
					}
				}
			}
		case "response.failed", "error":
			msg := "upstream responses stream error"
			if ev.Response != nil && ev.Response.Error != nil && ev.Response.Error.Message != "" {
				msg = ev.Response.Error.Message
			} else if ev.Error != nil && ev.Error.Message != "" {
				msg = ev.Error.Message
			}
			return usage, fmt.Errorf("%s", msg)
		}
	}

	if err := scanner.Err(); err != nil {
		return usage, err
	}
	if !sawValidEvent {
		// The stream ended without a single valid event (empty body, only
		// comments/keepalives, [DONE] alone, or only malformed JSON).
		// Emitting a STOP here would report an empty truncated answer as a
		// successful completion; fail so the proxy can record the failure
		// and fall back, mirroring StreamOpenAIToGemini.
		if lastMalformed != "" {
			return usage, fmt.Errorf("upstream responses stream contained no valid events (last malformed payload: %s)", truncate(lastMalformed, 200))
		}
		return usage, fmt.Errorf("upstream responses stream ended without any valid events")
	}
	if completed == nil && sawTool {
		return usage, fmt.Errorf("Responses stream ended before tool batch completion")
	}

	if err := emitChunk(&GeminiResponse{
		ResponseID:   usage.ResponseID,
		ModelVersion: modelLabel,
		Candidates: []GeminiCandidate{{
			Index:        0,
			FinishReason: finishReason,
			Content:      &GeminiContent{Role: "model", Parts: []GeminiPart{}},
		}},
		UsageMetadata: toGeminiUsage(usage),
	}); err != nil {
		return usage, err
	}
	return usage, nil
}

// CollectResponsesSSE drains the subscription stream for unary callers. It prefers
// the response.completed/incomplete payload; when the stream only produced
// text deltas it synthesizes a completed message from them.
func CollectResponsesSSE(src io.Reader) (*ResponsesObject, error) {
	var responseID, model string
	var completed *ResponsesObject
	var textBuf, refusalBuf strings.Builder
	sawTool := false
	var usage *ResponsesUsage

	scanner := bufio.NewScanner(src)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for completed == nil && scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "" || payload == "[DONE]" {
			if payload == "[DONE]" {
				break
			}
			continue
		}
		var ev ResponsesStreamEvent
		if err := json.Unmarshal([]byte(payload), &ev); err != nil {
			continue
		}
		sawTool = sawTool || ev.announcesToolCall()
		switch ev.Type {
		case "response.created", "response.in_progress":
			if ev.Response != nil {
				if ev.Response.ID != "" {
					responseID = ev.Response.ID
				}
				if ev.Response.Model != "" {
					model = ev.Response.Model
				}
			}
		case "response.output_text.delta":
			textBuf.WriteString(ev.Delta)
		case "response.refusal.delta":
			refusalBuf.WriteString(ev.Delta)
		case "response.completed", "response.incomplete":
			if ev.Response != nil {
				completed = ev.terminalResponse()
			}
		case "response.failed", "error":
			msg := "upstream Codex stream error"
			if ev.Response != nil && ev.Response.Error != nil && ev.Response.Error.Message != "" {
				msg = ev.Response.Error.Message
			} else if ev.Error != nil && ev.Error.Message != "" {
				msg = ev.Error.Message
			}
			return nil, fmt.Errorf("%s", msg)
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	if completed != nil {
		return completed, nil
	}
	if sawTool || (textBuf.Len() == 0 && refusalBuf.Len() == 0) {
		return nil, fmt.Errorf("upstream Responses stream ended without response.completed")
	}
	part := ResponsesOutputPart{Type: "output_text", Text: textBuf.String()}
	if refusalBuf.Len() > 0 {
		part = ResponsesOutputPart{Type: "refusal", Refusal: refusalBuf.String()}
	}
	itemRaw, err := json.Marshal(ResponsesOutputItem{
		Type:    "message",
		Role:    "assistant",
		Content: []ResponsesOutputPart{part},
	})
	if err != nil {
		return nil, err
	}
	return &ResponsesObject{
		ID:     responseID,
		Model:  model,
		Status: "completed",
		Output: []json.RawMessage{itemRaw},
		Usage:  usage,
	}, nil
}

func extractResponsesUsage(resp *ResponsesObject) UsageSnapshot {
	var u UsageSnapshot
	if resp == nil {
		return u
	}
	u.ResponseID = resp.ID
	u.StopReason = resp.Status
	if resp.Usage != nil {
		u.InputTokens = max(0, resp.Usage.InputTokens)
		u.OutputTokens = resp.Usage.OutputTokens
		if details := resp.Usage.InputTokensDetails; details != nil {
			// Reads and writes are disjoint. Bound each by the remaining input.
			u.CacheReadTokens = min(max(0, details.CachedTokens), u.InputTokens)
			u.InputTokens -= u.CacheReadTokens
			u.CacheCreationToken = min(max(0, details.CacheWriteTokens), u.InputTokens)
			u.InputTokens -= u.CacheCreationToken
		}
		if resp.Usage.OutputTokensDetails != nil {
			u.ThoughtTokens = resp.Usage.OutputTokensDetails.ReasoningTokens
		}
	}
	return u
}

func canReplayResponsesPrefix(prefix []json.RawMessage) bool {
	for _, raw := range prefix {
		var item ResponsesOutputItem
		if err := json.Unmarshal(raw, &item); err != nil {
			return false
		}
		if item.Type == "reasoning" && strings.TrimSpace(item.EncryptedContent) == "" {
			return false
		}
	}
	return true
}

// extractResponsesCompletedParts is the single funnel for all completed
// Responses output (unary, streaming, and collected Codex streams). Optional
// trailing arguments: a *ReplayCache and/or a *ToolResponseContext; tool
// arguments are normalized BEFORE the replay cache stores them so replayed
// history always matches the arguments delivered to the client.
func extractResponsesCompletedParts(resp *ResponsesObject, officialOpenAI bool, includeText bool, extras ...any) ([]GeminiPart, string, error) {
	cache := DefaultReplayCache
	if c := replayCacheFromExtras(extras); c != nil {
		cache = c
	}
	toolCtx := firstToolResponseContext(toolContextsFromExtras(extras))
	if resp == nil {
		return nil, "STOP", nil
	}
	finish := "STOP"
	switch resp.Status {
	case "completed", "":
	case "incomplete":
		reason := ""
		if resp.IncompleteDetails != nil {
			reason = resp.IncompleteDetails.Reason
		}
		switch reason {
		case "max_output_tokens":
			finish = "MAX_TOKENS"
		case "content_filter":
			finish = "SAFETY"
		default:
			return nil, "STOP", fmt.Errorf("responses incomplete: %s", reason)
		}
	case "failed":
		msg := "responses request failed"
		if resp.Error != nil && resp.Error.Message != "" {
			msg = resp.Error.Message
		}
		return nil, "STOP", fmt.Errorf("%s", msg)
	}

	var parts []GeminiPart
	var prefix []json.RawMessage

	items, err := decodeResponsesOutput(resp)
	if err != nil {
		return nil, "", err
	}
	for i, item := range items {
		raw := resp.Output[i]
		switch item.Type {
		case "reasoning":
			if includeText {
				for _, s := range item.Summary {
					if s.Text != "" {
						parts = append(parts, GeminiPart{Text: s.Text, Thought: true})
					}
				}
			}
			if officialOpenAI || item.EncryptedContent != "" {
				prefix = append(prefix, raw)
			}
		case "message":
			if includeText {
				for _, c := range item.Content {
					if c.Text != "" {
						parts = append(parts, GeminiPart{Text: c.Text})
					} else if c.Refusal != "" {
						parts = append(parts, GeminiPart{Text: c.Refusal})
					}
				}
			}
			prefix = append(prefix, raw)
		case "function_call":
			if resp.Status == "incomplete" {
				continue
			}
			args := NormalizeOutgoingToolCall(item.Name, item.args, toolCtx)
			callID := item.CallID
			if officialOpenAI && len(prefix) > 0 && canReplayResponsesPrefix(prefix) {
				callRaw := raw
				if item.synthetic {
					var record map[string]json.RawMessage
					if err := json.Unmarshal(raw, &record); err != nil {
						return nil, "", err
					}
					record["call_id"], _ = json.Marshal(callID)
					callRaw, err = json.Marshal(record)
					if err != nil {
						return nil, "", err
					}
				}
				cache.storeResponses(callID, item.Name, args, callRaw, prefix)
			}
			sig := PlaceholderThoughtSignature
			prefix = nil
			parts = append(parts, GeminiPart{
				ThoughtSignature: sig,
				FunctionCall: &GeminiFunctionCall{
					ID:   callID,
					Name: item.Name,
					Args: args,
				},
			})
		}
	}

	return parts, finish, nil
}

func (ev ResponsesStreamEvent) terminalResponse() *ResponsesObject {
	if ev.Type == "response.incomplete" {
		ev.Response.Status = "incomplete"
	}
	return ev.Response
}

type decodedResponseItem struct {
	ResponsesOutputItem
	args      map[string]any
	synthetic bool
}

// Validate the entire batch before publishing a call or caching a replay.
// The output index is independent of text deltas already delivered to AGY.
func decodeResponsesOutput(resp *ResponsesObject) ([]decodedResponseItem, error) {
	items := make([]decodedResponseItem, len(resp.Output))
	seen := make(map[string]bool)
	for i, raw := range resp.Output {
		item := &items[i]
		if err := json.Unmarshal(raw, &item.ResponsesOutputItem); err != nil {
			return nil, fmt.Errorf("invalid Responses output item %d: %w", i, err)
		}
		if item.Type != "function_call" || resp.Status == "incomplete" {
			continue
		}
		if item.Status != "" && item.Status != "completed" {
			return nil, fmt.Errorf("unfinished Responses tool call at index %d", i)
		}
		if strings.TrimSpace(item.Name) == "" || json.Unmarshal([]byte(item.Arguments), &item.args) != nil || item.args == nil {
			return nil, fmt.Errorf("invalid Responses function name or arguments at index %d", i)
		}
		item.CallID = strings.TrimSpace(item.CallID)
		if item.CallID == "" {
			item.synthetic = true
			if strings.TrimSpace(resp.ID) == "" {
				item.CallID = "call_" + rand.Text()
			} else {
				item.CallID = deterministicToolID(0, i, i, resp.ID+"\x00"+item.Name)
			}
		}
		if seen[item.CallID] {
			return nil, fmt.Errorf("duplicate Responses tool call ID at index %d", i)
		}
		seen[item.CallID] = true
	}
	return items, nil
}

func (ev ResponsesStreamEvent) announcesToolCall() bool {
	switch ev.Type {
	case "response.output_item.added", "response.output_item.done":
		return ev.Item != nil && ev.Item.Type == "function_call"
	case "response.function_call_arguments.delta", "response.function_call_arguments.done":
		return true
	}
	return false
}
