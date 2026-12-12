// [INPUT]: Gemini function results and the preceding call batch.
// [OUTPUT]: Results aligned with call IDs, including uniquely resolvable anonymous results.
// [POS]: Groups adjacent result messages for the Responses request translator.
// [PROTOCOL]: 变更时更新此头部，然后检查Agents.md
package protocol

import "fmt"

type responseCallRef struct{ id, name string }

// Tool results may finish out of order. Reserve explicit IDs first, then
// match an anonymous response only if exactly one call can own it.
func orderedResponsesResults(calls []responseCallRef, results []GeminiFunctionResponse) ([]GeminiFunctionResponse, error) {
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
	for i := range results {
		r := &results[i]
		if r.ID != "" {
			continue
		}
		match := -1
		for j, c := range calls {
			if slots[j] != nil || c.name != r.Name {
				continue
			}
			if match >= 0 {
				return nil, fmt.Errorf("ambiguous parallel tool results: missing call IDs")
			}
			match = j
		}
		if match >= 0 {
			r.ID = calls[match].id
			slots[match] = r
		}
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

func hasToolResults(c GeminiContent) bool {
	hasResult := false
	for _, p := range c.Parts {
		if p.FunctionCall != nil {
			return false
		}
		if !p.Thought && p.FunctionResponse != nil {
			hasResult = true
		}
	}
	return hasResult
}
