// [INPUT]: Gemini turns and the call IDs issued in one turn.
// [OUTPUT]: The exclusive result boundary and results in call order.
// [POS]: Shares the tool batch boundary between Responses translation and context trimming.
// [PROTOCOL]: 变更时更新此头部，然后检查Agents.md
package protocol

import (
	"fmt"
	"strings"
)

type responseCallRef struct{ id, name string }

// Tool results may finish out of order. Reserve explicit IDs first, then
// match an anonymous response only if exactly one call can own it.
func orderedResponsesResults(calls []responseCallRef, batch []GeminiContent) ([]GeminiFunctionResponse, error) {
	var results []GeminiFunctionResponse
	for _, c := range batch {
		for _, p := range c.Parts {
			if p.Thought || p.FunctionResponse == nil {
				continue
			}
			r := *p.FunctionResponse
			r.ID = strings.TrimSpace(r.ID)
			results = append(results, r)
		}
	}
	if len(results) == 0 {
		return nil, nil
	}
	if len(calls) == 1 && len(results) == 1 {
		if results[0].ID == "" && results[0].Name == calls[0].name {
			results[0].ID = calls[0].id
		}
		return results, nil
	}
	positions := make(map[string]int, len(calls))
	for i, c := range calls {
		if _, exists := positions[c.id]; exists {
			return nil, fmt.Errorf("duplicate tool call ID in parallel history")
		}
		positions[c.id] = i
	}
	slots := make([]*GeminiFunctionResponse, len(calls))
	var extra []GeminiFunctionResponse
	for i := range results {
		r := &results[i]
		if r.ID == "" {
			continue
		}
		pos, ok := positions[r.ID]
		if !ok || slots[pos] != nil {
			extra = append(extra, *r)
			continue
		}
		slots[pos] = r
	}
	unclaimed := make(map[string]int)
	for i, c := range calls {
		if slots[i] != nil {
			continue
		}
		if _, exists := unclaimed[c.name]; exists {
			unclaimed[c.name] = -1
		} else {
			unclaimed[c.name] = i
		}
	}
	for i := range results {
		r := &results[i]
		if r.ID != "" {
			continue
		}
		match, ok := unclaimed[r.Name]
		if !ok {
			continue
		}
		if match < 0 {
			return nil, fmt.Errorf("ambiguous parallel tool results: missing call IDs")
		}
		r.ID = calls[match].id
		slots[match] = r
		delete(unclaimed, r.Name)
	}
	ordered := make([]GeminiFunctionResponse, 0, len(results))
	for _, r := range slots {
		if r != nil {
			ordered = append(ordered, *r)
		}
	}
	// Preserve the existing orphan and duplicate output policy in sanitizeResponsesInput.
	return append(ordered, extra...), nil
}

func toolParts(c GeminiContent) (call, result bool) {
	for _, p := range c.Parts {
		if p.FunctionCall != nil {
			return true, false
		}
		if !p.Thought && p.FunctionResponse != nil {
			result = true
		}
	}
	return false, result
}

// User messages can precede or separate results. Only the last result extends
// the batch, so later user messages remain independent when trimming.
func toolResultEnd(contents []GeminiContent, start int) int {
	end := start
	for i := start; i < len(contents); i++ {
		c := contents[i]
		hasCall, hasResult := toolParts(c)
		if hasCall {
			return end
		}
		if hasResult {
			end = i + 1
		} else if normalizeRole(c.Role) == "assistant" {
			break
		}
	}
	return end
}
