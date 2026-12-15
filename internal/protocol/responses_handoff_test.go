// [INPUT]: Synthetic Antigravity dispatch acknowledgements and follow-up messages.
// [OUTPUT]: Checks which SIWC turns receive an ephemeral handoff instruction.
// [POS]: Exercises GeminiToResponses at the ChatGPT input boundary.
// [PROTOCOL]: 变更时更新此头部，然后检查Agents.md
package protocol

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"agy-byom/internal/config"
)

func TestResponsesReplayedDispatchWithProgress(t *testing.T) {
	cache := NewReplayCache(0, 0, 0)
	turn, _, err := ResponsesUnaryToGemini(&ResponsesObject{Status: "completed", Output: []json.RawMessage{
		json.RawMessage(`{"type":"reasoning","encrypted_content":"prefix"}`),
		json.RawMessage(`{"type":"function_call","name":"update_focus","call_id":"progress","arguments":"{}"}`),
		json.RawMessage(`{"type":"function_call","name":"invoke_subagent","call_id":"agent","arguments":"{}"}`),
	}}, "gpt-6.3-astra", true, cache)
	if err != nil {
		t.Fatal(err)
	}
	req := &GeminiRequest{
		SystemInstruction: &GeminiContent{Parts: []GeminiPart{{Text: "You are Antigravity. <messaging>Reactive wakeup</messaging>"}}},
		Tools:             []GeminiTool{{FunctionDeclarations: []GeminiFunctionDeclaration{{Name: "invoke_subagent"}, {Name: "update_focus"}}}},
		Contents: []GeminiContent{
			*turn.Candidates[0].Content,
			{Role: "user", Parts: []GeminiPart{
				{FunctionResponse: &GeminiFunctionResponse{Name: "invoke_subagent", ID: "agent", Response: map[string]any{"output": "Created the following subagent:\n{\"conversationId\":\"worker\"}"}}},
				{FunctionResponse: &GeminiFunctionResponse{Name: "update_focus", ID: "progress", Response: map[string]any{"output": "OK"}}},
			}},
		},
	}
	opts := ResponsesOptions{Subscription: true, TranslateOptions: TranslateOptions{Model: config.ModelConfig{ID: "gpt-6.3-astra", SupportsTools: true}, ReplayCache: cache}}
	out, err := GeminiToResponses(req, opts)
	if err != nil {
		t.Fatal(err)
	}
	last, ok := out.Input[len(out.Input)-1].(ResponsesInputMessage)
	if !ok || last.Role != "developer" {
		t.Fatalf("missing handoff after replayed progress batch: %#v", out.Input)
	}
	req.ToolConfig = &GeminiToolConfig{FunctionCallingConfig: &GeminiFunctionCallingConfig{Mode: "ANY", AllowedFunctionNames: []string{"update_focus"}}}
	forced, err := GeminiToResponses(req, opts)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(out.Input[:len(out.Input)-1], forced.Input) {
		t.Fatalf("forced call must not get a waiting instruction: %#v", forced.Input)
	}
}

func TestUnansweredToolDoesNotReactivateAnEarlierDispatch(t *testing.T) {
	invoke := GeminiPart{FunctionCall: &GeminiFunctionCall{Name: "invoke_subagent", ID: "job"}}
	read := GeminiPart{FunctionCall: &GeminiFunctionCall{Name: "read_file", ID: "file"}}
	ack := GeminiContent{Role: "user", Parts: []GeminiPart{{FunctionResponse: &GeminiFunctionResponse{Name: "invoke_subagent", ID: "job", Response: map[string]any{"output": "Created the following subagent:\n{\"conversationId\":\"worker\"}"}}}}}
	for _, contents := range [][]GeminiContent{
		{{Role: "model", Parts: []GeminiPart{invoke, read}}, ack},
		{{Role: "model", Parts: []GeminiPart{invoke}}, ack, {Role: "model", Parts: []GeminiPart{read}}},
	} {
		req := &GeminiRequest{SystemInstruction: &GeminiContent{Parts: []GeminiPart{{Text: "You are Antigravity. <messaging>Reactive wakeup</messaging>"}}},
			Tools: []GeminiTool{{FunctionDeclarations: []GeminiFunctionDeclaration{{Name: "invoke_subagent"}, {Name: "read_file"}}}}, Contents: contents}
		out, err := GeminiToResponses(req, ResponsesOptions{Subscription: true, TranslateOptions: TranslateOptions{Model: config.ModelConfig{ID: "gpt-6.3-astra", SupportsTools: true}}})
		if err != nil {
			t.Fatal(err)
		}
		if _, ok := out.Input[len(out.Input)-1].(ResponsesFunctionOutputItem); !ok {
			t.Errorf("interrupted history got a stale waiting instruction: %#v", out.Input)
		}
	}
}

func TestResponsesAgentHandoff(t *testing.T) {
	const host = "You are Antigravity.\n<messaging>Messages arrive at the start of each invocation.</messaging>"
	const created = "Created the following subagent:\n{\"conversationId\":\"worker\"}"
	const sent = `Message sent to "worker".`
	const result = "[Message] sender=worker content=finished"
	const steer = "<USER_REQUEST>Do not wait. Change tasks.</USER_REQUEST>"
	text := func(s string) GeminiContent { return GeminiContent{Role: "user", Parts: []GeminiPart{{Text: s}}} }
	for _, tc := range []struct {
		name, system, tool, output, followup string
		yield                                bool
	}{
		{"created", host, "invoke_subagent", created, "", true},
		{"sent", host, "send_message", sent, "", true},
		{"failed dispatch", host, "invoke_subagent", "failed", "", false},
		{"quoted ack in error", host, "invoke_subagent", "failed before: " + created, "", false},
		{"timed ack", host, "send_message", "Created At: 2026-12-12T05:24:00Z\nCompleted At: 2026-12-12T05:24:01Z\n" + sent, "", true},
		{"reply received", host, "invoke_subagent", created, result, false},
		{"steered", host, "send_message", sent, steer, false},
		{"unrelated tool", host, "read_file", created, "", false},
		{"other client", "Other client", "invoke_subagent", created, "", false},
		{"child reports back", host + "<subagent_reminder>child</subagent_reminder>", "send_message", sent, "", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := &GeminiRequest{
				SystemInstruction: &GeminiContent{Parts: []GeminiPart{{Text: tc.system}}},
				Tools:             []GeminiTool{{FunctionDeclarations: []GeminiFunctionDeclaration{{Name: tc.tool, Description: "original"}}}},
				Contents: []GeminiContent{
					text("check the marker"),
					{Role: "model", Parts: []GeminiPart{{FunctionCall: &GeminiFunctionCall{Name: tc.tool, ID: "job"}}}},
					{Role: "user", Parts: []GeminiPart{{FunctionResponse: &GeminiFunctionResponse{Name: tc.tool, ID: "job", Response: map[string]any{"output": tc.output}}}}},
				},
			}
			if tc.followup != "" {
				req.Contents = append(req.Contents, text(tc.followup))
			}
			out, err := GeminiToResponses(req, ResponsesOptions{Subscription: true, TranslateOptions: TranslateOptions{Model: config.ModelConfig{ID: "gpt-6.3-astra", SupportsTools: true}}})
			if err != nil {
				t.Fatal(err)
			}
			want := []any{
				ResponsesInputMessage{Role: "developer", Content: tc.system},
				ResponsesInputMessage{Role: "user", Content: "check the marker"},
				ResponsesFunctionCallItem{Type: "function_call", CallID: "job", Name: tc.tool, Arguments: "{}"},
				ResponsesFunctionOutputItem{Type: "function_call_output", CallID: "job", Output: tc.output},
			}
			if tc.followup != "" {
				want = append(want, ResponsesInputMessage{Role: "user", Content: tc.followup})
			}
			if tc.yield {
				last, ok := out.Input[len(out.Input)-1].(ResponsesInputMessage)
				cue, _ := last.Content.(string)
				if !ok || last.Role != "developer" || !strings.Contains(cue, "end this turn") || strings.Contains(cue, tc.output) {
					t.Fatalf("missing turn boundary after dispatch: %#v", out.Input)
				}
				want = append(want, last)
			}
			if !reflect.DeepEqual(out.Input, want) || out.Tools[0].Description != "original" {
				t.Fatalf("changed prefix, tool output or later message: %#v", out)
			}
		})
	}
}
