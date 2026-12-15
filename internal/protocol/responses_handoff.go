// [INPUT]: Complete SIWC call batch and the Antigravity host's messaging contract.
// [OUTPUT]: A one-turn scheduling cue for acknowledged background dispatches.
// [POS]: Distinguishes an idle parent from a turn carrying new work.
// [PROTOCOL]: 变更时更新此头部，然后检查Agents.md
package protocol

import "strings"

const agentHandoff = "Antigravity delivers new messages only on a later turn. If all remaining work depends on a pending reply, end this turn now with a brief waiting status and no tool calls. Do not wait inside the current generation."

// Check the complete batch before orphan cleanup can hide an interrupted call.
func needsAgentHandoff(req *GeminiRequest, calls []responseCallRef, results []GeminiFunctionResponse) bool {
	if req.EffectiveSystem() == nil || len(calls) == 0 || len(calls) != len(results) {
		return false
	}
	pending := false
	for i, result := range results {
		if result.ID != calls[i].id || len(result.Parts) != 0 {
			return false
		}
		name := calls[i].name
		if name != "invoke_subagent" && name != "send_message" && name != "update_focus" && name != "update_steps" {
			return false
		}
		output := strings.TrimSpace(serializeToolResponse(result.Response))
		if strings.HasPrefix(output, "Created At: ") {
			_, output, _ = strings.Cut(output, "\n")
			if !strings.HasPrefix(output, "Completed At: ") {
				return false
			}
			_, output, _ = strings.Cut(output, "\n")
			output = strings.TrimSpace(output)
		}
		switch name {
		case "update_focus", "update_steps":
			if output != "OK" {
				return false
			}
		case "invoke_subagent":
			if !strings.HasPrefix(output, "Created the following subagent:") {
				return false
			}
			pending = true
		case "send_message":
			if !strings.HasPrefix(output, `Message sent to "`) || !strings.HasSuffix(output, `".`) {
				return false
			}
			pending = true
		}
	}
	if !pending {
		return false
	}
	var sys strings.Builder
	for _, p := range req.EffectiveSystem().Parts {
		sys.WriteString(p.Text)
	}
	host := stripParentCustomizationBlocks(sys.String())
	return strings.Contains(host, "You are Antigravity") && strings.Contains(host, "<messaging>") && !containsAny(host, "<subagent_reminder>", "<swarm_worker>")
}
