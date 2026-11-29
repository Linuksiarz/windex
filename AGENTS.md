# AGENTS.md

Rules for AI agents working in this repository. They override your default habits.

## Git

- Never commit on your own initiative. Leave changes uncommitted unless the user explicitly asks for a commit.
- When the user asks for a commit, make it, but leave out any mention of AI involvement: no `Co-Authored-By` trailers, no "Generated with …" lines, no references to yourself in the message.

## Compatibility

- Do not maintain backward compatibility. Assume every user installs the application from scratch.
- Do not add migrations, fallbacks for old paths or names, legacy config handling, `conflicts`/`replaces` entries for old package names, or deprecation shims.

## Code

- Follow KISS: choose the simplest solution that works, and avoid speculative abstractions and options nobody asked for.
- Follow DRY: do not duplicate logic, constants or configuration.
- Before writing anything new, look for an existing function, class or mechanism that does the same thing. If one exists, extend or generalize it instead of adding a parallel implementation.
- Write self-documenting code: clear names and small, focused functions. Add a comment only when the reasoning genuinely cannot be inferred from the code itself, such as a non-obvious workaround, an external constraint or a magic value. Never write comments that restate what the code does.
