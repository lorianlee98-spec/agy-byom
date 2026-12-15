// [INPUT]: Gemini turns, provider capabilities and cached Responses call prefixes.
// [OUTPUT]: Responses wire types and GeminiToResponses request translation.
// [POS]: Maps instructions, history, replay and agent handoff for Responses providers.
// [PROTOCOL]: 变更时更新此头部，然后检查Agents.md
package protocol

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

const responsesSignaturePrefix = "agy-openai-reasoning-v1:"

// ResponsesRequest models an OpenAI Responses API (/v1/responses) request.
type ResponsesRequest struct {
	Model             string              `json:"model"`
	Instructions      string              `json:"instructions,omitempty"`
	Input             []any               `json:"input"`
	Tools             []ResponsesTool     `json:"tools,omitempty"`
	ToolChoice        any                 `json:"tool_choice,omitempty"`
	ParallelToolCalls *bool               `json:"parallel_tool_calls,omitempty"`
	Reasoning         *ResponsesReasoning `json:"reasoning,omitempty"`
	Include           []string            `json:"include,omitempty"`
	Store             *bool               `json:"store,omitempty"`
	Stream            bool                `json:"stream"`
	MaxOutputTokens   int                 `json:"max_output_tokens,omitempty"`
	Temperature       *float64            `json:"temperature,omitempty"`
	TopP              *float64            `json:"top_p,omitempty"`
	PromptCacheKey    string              `json:"prompt_cache_key,omitempty"`
}

type ResponsesReasoning struct {
	Effort  string `json:"effort,omitempty"`
	Summary string `json:"summary,omitempty"`
}

type ResponsesTool struct {
	Type        string         `json:"type"` // "function"
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	Parameters  map[string]any `json:"parameters,omitempty"`
	Strict      *bool          `json:"strict,omitempty"`
}

type ResponsesInputMessage struct {
	Type    string `json:"type,omitempty"` // "message" (required by the Codex backend)
	Role    string `json:"role"`
	Content any    `json:"content"`
}

type ResponsesInputPart struct {
	Type     string `json:"type"` // "input_text", "input_image", "output_text"
	Text     string `json:"text,omitempty"`
	ImageURL string `json:"image_url,omitempty"`
	Detail   string `json:"detail,omitempty"`
}

type ResponsesFunctionCallItem struct {
	Type      string `json:"type"` // "function_call"
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type ResponsesFunctionOutputItem struct {
	Type   string `json:"type"` // "function_call_output"
	CallID string `json:"call_id"`
	Output string `json:"output"`
}

type ResponsesObject struct {
	ID                string                   `json:"id"`
	Model             string                   `json:"model"`
	Status            string                   `json:"status"`
	IncompleteDetails *ResponsesIncompleteInfo `json:"incomplete_details,omitempty"`
	Error             *ResponsesErrorInfo      `json:"error,omitempty"`
	Output            []json.RawMessage        `json:"output"`
	Usage             *ResponsesUsage          `json:"usage,omitempty"`
}

type ResponsesIncompleteInfo struct {
	Reason string `json:"reason"`
}

type ResponsesErrorInfo struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

type ResponsesOutputItem struct {
	Status           string                `json:"status,omitempty"`
	Type             string                `json:"type"` // "message", "reasoning", "function_call"
	ID               string                `json:"id,omitempty"`
	Role             string                `json:"role,omitempty"`
	CallID           string                `json:"call_id,omitempty"`
	Name             string                `json:"name,omitempty"`
	Arguments        string                `json:"arguments,omitempty"`
	EncryptedContent string                `json:"encrypted_content,omitempty"`
	Content          []ResponsesOutputPart `json:"content,omitempty"`
	Summary          []ResponsesOutputPart `json:"summary,omitempty"`
}

type ResponsesOutputPart struct {
	Type    string `json:"type"` // "output_text", "refusal", "summary_text", "reasoning_text"
	Text    string `json:"text,omitempty"`
	Refusal string `json:"refusal,omitempty"`
}

type ResponsesUsage struct {
	InputTokens         int                          `json:"input_tokens"`
	OutputTokens        int                          `json:"output_tokens"`
	TotalTokens         int                          `json:"total_tokens"`
	InputTokensDetails  *ResponsesInputTokensDetail  `json:"input_tokens_details,omitempty"`
	OutputTokensDetails *ResponsesOutputTokensDetail `json:"output_tokens_details,omitempty"`
}

type ResponsesInputTokensDetail struct {
	CachedTokens     int `json:"cached_tokens"`
	CacheWriteTokens int `json:"cache_write_tokens,omitempty"`
}

type ResponsesOutputTokensDetail struct {
	ReasoningTokens int `json:"reasoning_tokens"`
}

type ResponsesStreamEvent struct {
	Item *struct {
		Type string `json:"type"`
	} `json:"item,omitempty"`
	Type     string              `json:"type"`
	Delta    string              `json:"delta,omitempty"`
	Response *ResponsesObject    `json:"response,omitempty"`
	Error    *ResponsesErrorInfo `json:"error,omitempty"`
}

type ResponsesOptions struct {
	TranslateOptions
	OfficialOpenAI   bool // Enables prompt_cache_key and reasoning.encrypted_content
	Subscription     bool // ChatGPT subscription (siwc): leading developer message, no max_output_tokens
	CodexBackend     bool // ChatGPT Codex backend: stream-only, typed message items, strict schema validation
	ClampToSupported bool // Clamp non-direct fallback efforts to the model's declared capabilities
}

type responsesReplaySig struct {
	Call   json.RawMessage   `json:"call"`
	Prefix []json.RawMessage `json:"prefix,omitempty"`
}

var gptGeneration = regexp.MustCompile(`^gpt-([1-9][0-9]*)(?:\.(0|[1-9][0-9]*))?(?:-[a-z0-9]+)*$`)

// Starting with GPT-6.2, instructions follow input outside the cacheable prefix.
// Keep pre-release 6.2 aliases on their original dialect.
func usesDeveloperPrefix(model string) bool {
	v := gptGeneration.FindStringSubmatch(model)
	if v == nil {
		return false
	}
	major, err := strconv.Atoi(v[1])
	if err != nil {
		return false
	}
	if major != 6 {
		return major > 6
	}
	minor, err := strconv.Atoi(v[2])
	if err != nil {
		return false
	}
	return minor > 2 || (minor == 2 && !strings.HasSuffix(model, "-preview"))
}

// GeminiToResponses translates a Gemini GenerateContentRequest into an OpenAI
// Responses API (/v1/responses) request.
func GeminiToResponses(req *GeminiRequest, opts ResponsesOptions) (*ResponsesRequest, error) {
	if req == nil {
		return nil, fmt.Errorf("empty gemini request")
	}
	cache := opts.ReplayCache
	if cache == nil {
		cache = DefaultReplayCache
	}

	storeFalse := false
	out := &ResponsesRequest{
		Model:  opts.Model.ID,
		Store:  &storeFalse,
		Stream: opts.Stream,
	}
	if opts.Subscription || opts.CodexBackend {
		// Both ChatGPT HTTP dialects require stream=true even for unary callers.
		out.Stream = true
	} else {
		out.MaxOutputTokens = resolveMaxOutputTokens(req, opts.TranslateOptions)
	}

	var input []any
	var developerPrefix string

	// 1. Keep the IDE instruction before model-specific guidance.
	var systemTexts []string
	if sys := req.EffectiveSystem(); sys != nil {
		for _, p := range sys.Parts {
			if strings.TrimSpace(p.Text) != "" {
				systemTexts = append(systemTexts, p.Text)
			}
		}
	}
	if prompt := strings.TrimSpace(opts.Model.SystemPrompt); prompt != "" {
		systemTexts = append(systemTexts, prompt)
	}
	if len(systemTexts) > 0 {
		joined := strings.Join(systemTexts, "\n\n")
		switch {
		case opts.CodexBackend && opts.PromptCache && !opts.SkipCache && usesDeveloperPrefix(opts.Model.ID):
			developerPrefix = joined
		case opts.CodexBackend:
			out.Instructions = joined
		case opts.Subscription:
			// ChatGPT subscription caches leading developer messages cleanly
			input = append(input, ResponsesInputMessage{Role: "developer", Content: joined})
		default:
			out.Instructions = joined
		}
	}
	if opts.CodexBackend && strings.TrimSpace(out.Instructions) == "" {
		out.Instructions = "You are a helpful coding assistant."
	}

	// 2. Tools & tool_choice
	toolChoiceNone := false
	var desiredToolChoice any
	if req.ToolConfig != nil && req.ToolConfig.FunctionCallingConfig != nil {
		switch strings.ToUpper(strings.TrimSpace(req.ToolConfig.FunctionCallingConfig.Mode)) {
		case "NONE":
			toolChoiceNone = true
			desiredToolChoice = "none"
		case "ANY":
			allowed := req.ToolConfig.FunctionCallingConfig.AllowedFunctionNames
			if len(allowed) == 1 {
				desiredToolChoice = map[string]any{"type": "function", "name": allowed[0]}
			} else {
				desiredToolChoice = "required"
			}
		case "AUTO":
			desiredToolChoice = "auto"
		}
	}

	if opts.Model.SupportsTools && !toolChoiceNone {
		strictFalse := false
		for _, t := range req.Tools {
			for _, fn := range t.FunctionDeclarations {
				if strings.TrimSpace(fn.Name) == "" {
					continue
				}
				schema := normalizeJSONSchema(fn.EffectiveParameters())
				if schema == nil {
					schema = map[string]any{"type": "object", "properties": map[string]any{}}
				}
				if opts.CodexBackend {
					stripUnicodePropertyPatterns(schema)
				}
				out.Tools = append(out.Tools, ResponsesTool{
					Type:        "function",
					Name:        fn.Name,
					Description: fn.Description,
					Parameters:  schema,
					Strict:      &strictFalse,
				})
			}
		}
	}
	if len(out.Tools) > 0 {
		if desiredToolChoice != nil {
			out.ToolChoice = desiredToolChoice
		}
		if !opts.CodexBackend {
			parallel := opts.Subscription
			out.ParallelToolCalls = &parallel
		}
	}

	// 3. Conversation contents -> Responses input items
	originalCallIDs := map[string]string{}
	callSeq := 0
	resultEnd := 0
	var handoff bool

	for msgIdx, c := range req.Contents {
		role := normalizeRole(c.Role)
		if opts.CodexBackend && role == "system" {
			role = "developer"
		}
		var textParts []string
		var multiParts []ResponsesInputPart
		var toolTextParts []string
		var toolMultiParts []ResponsesInputPart
		var calls []responseCallRef
		hasResult := false
		hasMedia := false
		toolHasMedia := false
		var appendPartTo func(GeminiPart, int, string, func(string), func(ResponsesInputPart))
		appendPartTo = func(p GeminiPart, depth int, textRole string, addText func(string), addImage func(ResponsesInputPart)) {
			switch {
			case p.Thought:
				return
			case p.FunctionResponse != nil:
				if len(p.FunctionResponse.Response) > 0 {
					addText(serializeToolResponse(p.FunctionResponse.Response))
				}
				if depth < 4 {
					for _, nested := range p.FunctionResponse.Parts {
						appendPartTo(nested, depth+1, textRole, addText, addImage)
					}
				}
			case p.InlineData != nil && isMimePrefix(p.InlineData.MimeType, "image/") && opts.Model.SupportsMedia("image"):
				addImage(ResponsesInputPart{Type: "input_image", ImageURL: fmt.Sprintf("data:%s;base64,%s", p.InlineData.MimeType, p.InlineData.Data), Detail: "auto"})
			case p.InlineData != nil:
				addText(fmt.Sprintf("[Attached inline media (%s) — not supported by selected model or transport]", p.InlineData.MimeType))
			case p.FileData != nil && strings.TrimSpace(p.FileData.FileURI) == "":
				return
			case p.FileData != nil && isMimePrefix(p.FileData.MimeType, "image/") && opts.Model.SupportsMedia("image") && strings.TrimSpace(p.FileData.FileURI) != "":
				addImage(ResponsesInputPart{Type: "input_image", ImageURL: p.FileData.FileURI, Detail: "auto"})
			case p.FileData != nil:
				addText(fmt.Sprintf("[Attached file (%s) — not supported by selected model or transport]", p.FileData.MimeType))
			case p.Text != "":
				addText(p.Text)
			}
		}
		addMainPart := func(p GeminiPart, depth int) {
			appendPartTo(p, depth, role, func(text string) {
				textParts = append(textParts, text)
				multiParts = append(multiParts, ResponsesInputPart{Type: inputPartTypeForRole(role), Text: text})
			}, func(part ResponsesInputPart) {
				hasMedia = true
				multiParts = append(multiParts, part)
			})
		}
		addToolPart := func(p GeminiPart) {
			appendPartTo(p, 1, "user", func(text string) {
				toolTextParts = append(toolTextParts, text)
				toolMultiParts = append(toolMultiParts, ResponsesInputPart{Type: "input_text", Text: text})
			}, func(part ResponsesInputPart) {
				toolHasMedia = true
				toolMultiParts = append(toolMultiParts, part)
			})
		}

		flushMsg := func(msgRole string, texts []string, parts []ResponsesInputPart, media bool) {
			if media && len(parts) > 0 {
				msg := ResponsesInputMessage{
					Role:    msgRole,
					Content: parts,
				}
				if opts.CodexBackend {
					msg.Type = "message"
				}
				input = append(input, msg)
			} else if len(texts) > 0 {
				msg := ResponsesInputMessage{Role: msgRole}
				if opts.CodexBackend {
					msg.Type = "message"
					codexParts := make([]ResponsesInputPart, 0, len(texts))
					for _, t := range texts {
						codexParts = append(codexParts, ResponsesInputPart{Type: inputPartTypeForRole(msgRole), Text: t})
					}
					msg.Content = codexParts
				} else {
					msg.Content = strings.Join(texts, "\n")
				}
				input = append(input, msg)
			}
		}
		flushBufferedMessage := func() {
			flushMsg(role, textParts, multiParts, hasMedia)
			textParts = nil
			multiParts = nil
			hasMedia = false
		}

		for partIdx, p := range c.Parts {
			switch {
			case p.Thought:
				continue

			case p.FunctionCall != nil:
				callSeq++
				cid := strings.TrimSpace(p.FunctionCall.ID)
				if cid == "" {
					cid = deterministicToolID(msgIdx, partIdx, callSeq, p.FunctionCall.Name)
				}
				calls = append(calls, responseCallRef{id: cid, name: p.FunctionCall.Name})

				replay, replayOK := decodeResponsesReplaySig(p.ThoughtSignature)
				if !replayOK {
					replay, replayOK = cache.lookupResponses(p.FunctionCall.ID, p.FunctionCall.Name, p.FunctionCall.Args)
				}
				if replayOK {
					// If the replayed prefix already carries the assistant message item,
					// discard the buffered duplicate text instead of emitting it twice.
					if responsesPrefixHasMessage(replay.Prefix) {
						textParts = nil
						multiParts = nil
						hasMedia = false
					} else {
						flushBufferedMessage()
					}
					for _, pref := range replay.Prefix {
						var rawMap map[string]any
						if json.Unmarshal(pref, &rawMap) == nil {
							input = append(input, rawMap)
						}
					}
					var callMap map[string]any
					if json.Unmarshal(replay.Call, &callMap) == nil {
						if origCID, _ := callMap["call_id"].(string); origCID != "" {
							originalCallIDs[cid] = origCID
						}
						input = append(input, callMap)
						continue
					}
				}
				flushBufferedMessage()

				argBytes, _ := json.Marshal(p.FunctionCall.Args)
				if len(argBytes) == 0 || string(argBytes) == "null" {
					argBytes = []byte("{}")
				}
				input = append(input, ResponsesFunctionCallItem{
					Type:      "function_call",
					CallID:    cid,
					Name:      p.FunctionCall.Name,
					Arguments: string(argBytes),
				})

			case p.FunctionResponse != nil:
				hasResult = true
				for _, nested := range p.FunctionResponse.Parts {
					if role == "user" {
						addMainPart(nested, 1)
					} else {
						addToolPart(nested)
					}
				}

			default:
				addMainPart(p, 0)
			}
		}

		flushBufferedMessage()
		// Emit a batch at its call turn. Late explicit replies outside that
		// window keep their position, without inheriting the batch's IDs.
		if len(calls) > 0 || (hasResult && msgIdx >= resultEnd) {
			resultEnd = msgIdx + 1
			if len(calls) > 0 {
				resultEnd = toolResultEnd(req.Contents, resultEnd)
			}
			ordered, err := orderedResponsesResults(calls, req.Contents[msgIdx:resultEnd])
			if err != nil {
				return nil, err
			}
			if resultEnd == len(req.Contents) && opts.Subscription && len(out.Tools) > 0 &&
				(out.ToolChoice == nil || out.ToolChoice == "auto") && gptGeneration.MatchString(out.Model) {
				handoff = needsAgentHandoff(req, calls, ordered)
			}
			for _, r := range ordered {
				if orig, ok := originalCallIDs[r.ID]; ok {
					r.ID = orig
				}
				input = append(input, ResponsesFunctionOutputItem{Type: "function_call_output", CallID: r.ID, Output: serializeToolResponse(r.Response)})
			}
		}
		flushMsg("user", toolTextParts, toolMultiParts, toolHasMedia)
	}

	input = sanitizeResponsesInput(input)
	if opts.CodexBackend {
		input = sanitizeCodexReplayItems(input)
	}
	if len(input) == 0 {
		fallback := ResponsesInputMessage{Role: "user", Content: "Hello"}
		if opts.CodexBackend {
			fallback.Type = "message"
			fallback.Content = []ResponsesInputPart{{Type: "input_text", Text: "Hello"}}
		}
		input = append(input, fallback)
	}
	if developerPrefix != "" && developerPrefix != out.Instructions {
		prefix := ResponsesInputMessage{Type: "message", Role: "developer", Content: []ResponsesInputPart{
			{Type: "input_text", Text: developerPrefix},
		}}
		input = append([]any{prefix}, input...)
	}
	if _, endsInResult := input[len(input)-1].(ResponsesFunctionOutputItem); handoff && endsInResult {
		input = append(input, ResponsesInputMessage{Role: "developer", Content: agentHandoff})
	}
	out.Input = input

	if !opts.Subscription && !opts.CodexBackend && req.GenerationConfig != nil {
		out.Temperature = req.GenerationConfig.Temperature
		out.TopP = req.GenerationConfig.TopP
	}

	if opts.Model.Reasoning && !thinkingOff(opts.Model.Thinking.Mode) {
		effort := strings.ToLower(strings.TrimSpace(opts.EffortOverride))
		if effort == "" && req.GenerationConfig != nil && req.GenerationConfig.ThinkingConfig != nil {
			effort = strings.ToLower(strings.TrimSpace(req.GenerationConfig.ThinkingConfig.ThinkingLevel))
		}
		if effort == "" {
			effort = strings.ToLower(strings.TrimSpace(opts.Model.Thinking.DefaultLevel))
		}
		if effort != "" && !strings.EqualFold(effort, "off") {
			if opts.CodexBackend {
				effort = clampEffort(effort, codexSupportedEfforts(opts.Model.Thinking.Efforts))
			} else if opts.OfficialOpenAI {
				effort = clampEffort(effort, officialOpenAIResponsesEfforts(opts.Model.Thinking.Efforts))
			} else if opts.ClampToSupported {
				effort = clampEffort(effort, responsesSupportedEfforts(opts.Model.Thinking.Efforts))
			}
			out.Reasoning = &ResponsesReasoning{Effort: mapResponsesEffort(effort)}
			if opts.CodexBackend && out.Reasoning.Effort != "none" {
				out.Reasoning.Summary = "auto"
			}
		}
	}

	if opts.OfficialOpenAI || opts.Subscription || opts.CodexBackend {
		if len(out.Tools) > 0 || out.Reasoning != nil {
			out.Include = []string{"reasoning.encrypted_content"}
		}
		if opts.PromptCache && !opts.SkipCache && opts.PromptCacheKey != "" {
			out.PromptCacheKey = opts.PromptCacheKey
		}
	}

	return out, nil
}

func inputPartTypeForRole(role string) string {
	if role == "assistant" {
		return "output_text"
	}
	return "input_text"
}

// sanitizeCodexReplayItems drops item_reference items and strips
// server-generated item IDs (rs_/fc_/resp_/msg_…) from replayed reasoning and
// function_call items: the Codex backend rejects foreign server IDs with 400.
// call_id values are client-visible pairing keys and are preserved.
func sanitizeCodexReplayItems(items []any) []any {
	out := make([]any, 0, len(items))
	for _, it := range items {
		if msg, ok := it.(ResponsesInputMessage); ok {
			if s, ok := msg.Content.(string); ok {
				msg.Type = "message"
				msg.Content = []ResponsesInputPart{{Type: inputPartTypeForRole(msg.Role), Text: s}}
			}
			out = append(out, msg)
			continue
		}
		m, ok := it.(map[string]any)
		if !ok {
			out = append(out, it)
			continue
		}
		if t, _ := m["type"].(string); t == "item_reference" {
			continue
		}
		if id, _ := m["id"].(string); isCodexServerItemID(id) {
			delete(m, "id")
		}
		out = append(out, m)
	}
	return out
}

func isCodexServerItemID(id string) bool {
	for _, prefix := range []string{"rs_", "fc_", "resp_", "msg_"} {
		if strings.HasPrefix(id, prefix) {
			return true
		}
	}
	return false
}

// stripUnicodePropertyPatterns removes JSON Schema "pattern" values that use
// Unicode property escapes (\p{…} / \P{…}): the Codex backend's regex
// validator rejects them with HTTP 400.
func stripUnicodePropertyPatterns(schema map[string]any) {
	if schema == nil {
		return
	}
	if p, ok := schema["pattern"].(string); ok && (strings.Contains(p, `\p{`) || strings.Contains(p, `\P{`)) {
		delete(schema, "pattern")
	}
	for _, v := range schema {
		switch child := v.(type) {
		case map[string]any:
			stripUnicodePropertyPatterns(child)
		case []any:
			for _, item := range child {
				if cm, ok := item.(map[string]any); ok {
					stripUnicodePropertyPatterns(cm)
				}
			}
		}
	}
}

func responsesPrefixHasMessage(prefix []json.RawMessage) bool {
	for _, raw := range prefix {
		var item struct {
			Type string `json:"type"`
		}
		if json.Unmarshal(raw, &item) == nil && item.Type == "message" {
			return true
		}
	}
	return false
}

// sanitizeResponsesInput strips orphaned function_call items (without a matching
// function_call_output) and orphaned function_call_output items (without a
// preceding function_call), and demotes duplicate function_call_output items
// for the same call_id to user text so cancelled or truncated turns never trigger HTTP 400.
func sanitizeResponsesInput(items []any) []any {
	extractCallMeta := func(item any) (typ, callID, output string) {
		switch v := item.(type) {
		case ResponsesFunctionCallItem:
			return "function_call", v.CallID, ""
		case ResponsesFunctionOutputItem:
			return "function_call_output", v.CallID, v.Output
		case map[string]any:
			t, _ := v["type"].(string)
			c, _ := v["call_id"].(string)
			var outStr string
			if s, ok := v["output"].(string); ok {
				outStr = s
			} else if v["output"] != nil {
				raw, _ := json.Marshal(v["output"])
				outStr = string(raw)
			}
			return t, c, outStr
		}
		return "", "", ""
	}
	hasOutput := make(map[string]bool)
	hasCall := make(map[string]bool)
	for _, it := range items {
		t, cid, _ := extractCallMeta(it)
		if t == "function_call" && cid != "" {
			hasCall[cid] = true
		} else if t == "function_call_output" && cid != "" {
			hasOutput[cid] = true
		}
	}
	seenOutput := make(map[string]bool)
	out := make([]any, 0, len(items))
	for _, it := range items {
		t, cid, output := extractCallMeta(it)
		if t == "function_call" && !hasOutput[cid] {
			continue
		}
		if t == "function_call_output" {
			if !hasCall[cid] {
				continue
			}
			if seenOutput[cid] {
				out = append(out, ResponsesInputMessage{
					Role:    "user",
					Content: "[Earlier tool result]\n" + truncate(output, 8000),
				})
				continue
			}
			seenOutput[cid] = true
		}
		out = append(out, it)
	}
	return out
}

func filterSupportedEfforts(configured []string, allowed map[string]bool, fallback []string) []string {
	out := make([]string, 0, len(configured))
	seen := make(map[string]bool, len(configured))
	for _, effort := range configured {
		name := strings.ToLower(strings.TrimSpace(effort))
		if allowed[name] && !seen[name] {
			out = append(out, name)
			seen[name] = true
		}
	}
	if len(out) == 0 {
		return fallback
	}
	return out
}

// codexSupportedEfforts narrows the configured effort list to values accepted
// by the ChatGPT Codex backend. It rejects minimal and ultra, then clamps them
// onto the nearest supported effort.
func codexSupportedEfforts(configured []string) []string {
	return filterSupportedEfforts(configured, map[string]bool{
		"low": true, "medium": true, "high": true, "xhigh": true, "max": true,
	}, []string{"low", "medium", "high", "xhigh"})
}

// officialOpenAIResponsesEfforts narrows configured efforts to the values
// accepted by api.openai.com/v1/responses, rejecting max and ultra.
func officialOpenAIResponsesEfforts(configured []string) []string {
	return filterSupportedEfforts(configured, map[string]bool{
		"none": true, "minimal": true, "low": true, "medium": true, "high": true, "xhigh": true,
	}, []string{"none", "minimal", "low", "medium", "high", "xhigh"})
}

func responsesSupportedEfforts(configured []string) []string {
	return filterSupportedEfforts(configured, map[string]bool{
		"none": true, "minimal": true, "low": true, "medium": true, "high": true,
		"xhigh": true, "max": true, "ultra": true,
	}, []string{"none", "minimal", "low", "medium", "high", "xhigh"})
}

func mapResponsesEffort(effort string) string {
	switch strings.ToLower(strings.TrimSpace(effort)) {
	case "none":
		return "none"
	case "minimal":
		return "minimal"
	case "low":
		return "low"
	case "medium":
		return "medium"
	case "xhigh":
		return "xhigh"
	case "max", "ultra":
		return strings.ToLower(strings.TrimSpace(effort))
	default:
		return "high"
	}
}

func encodeResponsesReplaySig(callRaw json.RawMessage, prefix []json.RawMessage) string {
	for _, p := range prefix {
		var item ResponsesOutputItem
		if json.Unmarshal(p, &item) == nil && item.Type == "reasoning" && item.EncryptedContent == "" {
			return PlaceholderThoughtSignature
		}
	}
	b, err := json.Marshal(responsesReplaySig{Call: callRaw, Prefix: prefix})
	if err != nil {
		return PlaceholderThoughtSignature
	}
	return base64.StdEncoding.EncodeToString(append([]byte(responsesSignaturePrefix), b...))
}

func decodeResponsesReplaySig(sig string) (*responsesReplaySig, bool) {
	if IsPlaceholderThoughtSignature(sig) {
		return nil, false
	}
	raw, err := base64.StdEncoding.DecodeString(sig)
	if err != nil {
		return nil, false
	}
	s := string(raw)
	if !strings.HasPrefix(s, responsesSignaturePrefix) {
		return nil, false
	}
	var out responsesReplaySig
	if err := json.Unmarshal([]byte(strings.TrimPrefix(s, responsesSignaturePrefix)), &out); err != nil {
		return nil, false
	}
	if len(out.Call) == 0 {
		return nil, false
	}
	return &out, true
}
