// [INPUT]: Gemini turns, tool result boundaries, media estimates and model budgets.
// [OUTPUT]: TrimGeminiContext returns retained turns or ErrContextBudgetExceeded.
// [POS]: Fits complete turns to the selected provider's input budget.
// [PROTOCOL]: 变更时更新此头部，然后检查Agents.md
package protocol

import (
	"encoding/json"
	"errors"
	"strings"

	"agy-byom/internal/config"
)

var ErrContextBudgetExceeded = errors.New("request exceeds model context window")

// TrimGeminiContext keeps calls and their results together. Requests that fit
// the budget retain their original contents and backing array.
func TrimGeminiContext(req *GeminiRequest, model config.ModelConfig) (*GeminiRequest, bool, error) {
	if req == nil {
		return nil, false, errors.New("empty gemini request")
	}
	if model.ContextWindow <= 0 {
		return req, false, nil
	}

	desiredOut := model.DefaultMaxOut
	if desiredOut <= 0 {
		desiredOut = 16384
	}
	if req.GenerationConfig != nil && req.GenerationConfig.MaxOutputTokens > 0 {
		desiredOut = req.GenerationConfig.MaxOutputTokens
	}
	if model.MaxTokens > 0 {
		desiredOut = min(desiredOut, model.MaxTokens)
	}
	margin := min(1024, max(0, model.ContextWindow/20))
	trimReserve := desiredOut
	if trimReserve > model.ContextWindow/2 {
		trimReserve = min(desiredOut, model.ContextWindow/4)
	}
	hardReserve := min(desiredOut, min(1024, model.ContextWindow/4))
	trimBudget := max(0, model.ContextWindow-trimReserve-margin)
	hardBudget := max(0, model.ContextWindow-hardReserve-margin)

	type group struct {
		resultOwner, chars, media int
		drop                      bool
	}
	tokens := func(chars, media int) int {
		if chars > 0 {
			return max(1, chars/4) + media*1024
		}
		return media * 1024
	}
	fixedChars, fixedMedia := 0, 0
	if sys := req.EffectiveSystem(); sys != nil {
		for _, part := range sys.Parts {
			chars, media := estimateGeminiPartMetrics(part, 0)
			fixedChars += chars
			fixedMedia += media
		}
	}
	if prompt := strings.TrimSpace(model.SystemPrompt); prompt != "" {
		fixedChars += len(prompt)
	}
	if len(req.Tools) > 0 {
		if tools, err := json.Marshal(req.Tools); err == nil {
			fixedChars += len(tools)
		}
	}
	total := tokens(fixedChars, fixedMedia)
	// Results share their call's budget and retention decision. An intervening
	// user message still owns its own budget, even inside a tool batch.
	groups := make([]group, len(req.Contents))
	var batch, end, latest int
	for i, content := range req.Contents {
		latest = i
		call, result := toolParts(content)
		if call && normalizeRole(content.Role) == "assistant" {
			batch, end = i, toolResultEnd(req.Contents, i+1)
		} else if result && i < end {
			latest = batch
		}
		groups[i].resultOwner = latest
		for _, part := range content.Parts {
			owner := i
			if part.FunctionResponse != nil {
				owner = latest
			}
			chars, media := estimateGeminiPartMetrics(part, 0)
			groups[owner].chars += chars
			groups[owner].media += media
		}
	}
	for _, g := range groups {
		total += tokens(g.chars, g.media)
	}
	if total <= trimBudget {
		return req, false, nil
	}
	dropped := false
	// Preserve the entire active turn, including notices between its results.
	for i := 1; i < latest && total > trimBudget; i++ {
		if groups[i].chars == 0 && groups[i].media == 0 {
			continue
		}
		groups[i].drop = true
		dropped = true
		total -= tokens(groups[i].chars, groups[i].media)
	}
	if latest != 0 && total > trimBudget {
		groups[0].drop = true
		dropped = true
		total -= tokens(groups[0].chars, groups[0].media)
	}
	if total > hardBudget {
		return nil, false, ErrContextBudgetExceeded
	}
	if !dropped {
		return req, false, nil
	}
	contents := make([]GeminiContent, 0, len(req.Contents))
	for i, g := range groups {
		content := req.Contents[i]
		dropResult := groups[g.resultOwner].drop
		if dropResult == g.drop {
			if !g.drop {
				contents = append(contents, content)
			}
			continue
		}
		// Only top-level siblings are independent. Nested parts belong to the result.
		content.Parts = nil
		for _, part := range req.Contents[i].Parts {
			if (part.FunctionResponse != nil) != dropResult {
				content.Parts = append(content.Parts, part)
			}
		}
		if len(content.Parts) > 0 {
			contents = append(contents, content)
		}
	}
	clone := *req
	clone.Contents = contents
	return &clone, true, nil
}
