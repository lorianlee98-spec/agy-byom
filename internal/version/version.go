// [INPUT]: The fork's gateway release identifier.
// [OUTPUT]: Version used by the CLI, server and update checker.
// [POS]: Shared release identity, independent of Git build provenance.
// [PROTOCOL]: 变更时更新此头部，然后检查Agents.md

// Package version exposes the single source of truth for the application version.
package version

const Version = "1.5.9-jj.1"
