# Proposal: Add Code Agent with Codebase Search and File Tools

**Status:** Draft for approval review  
**Goal:** Most efficient and effective (high quality) output within a simple setup  
**Principle:** Favor existing libraries, minimize new dependencies and complexity

---

## 1. Architecture Clarification: You Already Have Hierarchical Multi-Agent

agent-ade **is** hierarchical. The flow is:

```
                    ┌─────────────────┐
                    │   SUPERVISOR    │  ← Lightweight router (1 LLM call)
                    │  (route only)   │
                    └────────┬────────┘
                             │
         ┌───────────────────┼───────────────────┐
         ▼                   ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│ Data Engineering│ │   Analytics     │ │    Reporting     │
│   (ReAct + tools) │ │ (ReAct + tools) │ │ (ReAct + tools)  │
└────────┬────────┘ └────────┬────────┘ └─────────────────┘
         │                   │
         └───────┬───────────┘
                 │ route_after_agent (conditional)
                 ▼
         ┌─────────────────┐
         │    Reporting     │  ← Chained when analytics produces data
         │ (if needed)       │
         └─────────────────┘
```

- **Supervisor** = router only (no tools, no heavy work). One LLM call per turn to decide.
- **Sub-agents** = do the work; each has its own ReAct loop and tools.
- **Coordination overhead** = minimal (one routing call, optional analytics→reporting handoff).

This is the efficient pattern. Adding a Code agent is additive: one more branch from the supervisor.

---

## 2. Proposed Additions

### 2.1 New Code Agent

| Aspect | Detail |
|--------|--------|
| **Role** | Codebase search, file read/edit, grep (exact search) |
| **Pattern** | Same as DataEngineeringAgent: `create_react_agent` + tools from registry |
| **Tools** | `codebase_search`, `read_file`, `grep`, `search_replace`, `write` |

### 2.2 Tools (Minimal New Code, Zero New Pip Dependencies)

| Tool | Purpose | Implementation |
|------|---------|----------------|
| **codebase_search** | Semantic search over code | ChromaDB + OpenAI embeddings (same as `VectorMemory`). Separate collection `ona_code`. |
| **read_file** | Read file by path | `pathlib.Path.read_text()` |
| **grep** | Exact text search | `pathlib.Path.rglob()` + `re.search()` (stdlib only) |
| **search_replace** | Replace in file | `pathlib.Path.read_text()` + `str.replace()` + `write_text()` |
| **write** | Create/overwrite file | `pathlib.Path.write_text()` |

**No new pip packages.** Uses: `chromadb`, `langchain_openai`, `pathlib`, `re` (all stdlib or already in requirements).

### 2.3 Code Indexing (Simple, Reuse Existing)

- **When:** Lazy — on first `codebase_search` call, if collection is empty, run indexer.
- **Chunking:** Simple regex: split on `def `, `class `, `async def ` for `.py`; otherwise ~500-char chunks.
- **Storage:** ChromaDB collection `ona_code` with metadata: `filepath`, `line_start`, `line_end`.
- **Config:** `CODEBASE_PATH` env var (default `/app`). Users mount their project in docker-compose.

---

## 3. Files to Create / Modify

### New Files

| File | Purpose |
|------|---------|
| `services/agent/tools/code/search.py` | `codebase_search` tool + `CodeIndex` (index + query) |
| `services/agent/tools/code/files.py` | `read_file`, `grep`, `search_replace`, `write` tools |
| `services/agent/agents/code.py` | CodeAgent (same pattern as `data_engineering.py`) |

### Modified Files

| File | Change |
|------|--------|
| `config/tools.yaml` | Add `code` agent with 5 tools |
| `services/agent/supervisor/state.py` | Add `"code"` to `AgentName` |
| `services/agent/supervisor/router.py` | Add `code` to agent list, routing rules |
| `services/agent/supervisor/graph.py` | Add `_code_node`, `code` node, conditional edge |

**Optional:** `memory/vector_store.py` — extract `_get_chroma_client()` helper to avoid duplicating ChromaDB setup. Low priority; can inline in `code/search.py` for now.

---

## 4. Implementation Details (Sketch)

### 4.1 `tools/code/search.py`

```python
# CodeIndex: same ChromaDB client pattern as VectorMemory
# - Collection: "ona_code"
# - Index: walk CODEBASE_PATH, chunk by def/class, embed, store
# - Query: embed query, similarity search, return chunks with filepath + line numbers

# codebase_search_tool: tool that takes query, target_directories (optional)
# - Lazy index on first call if empty
# - Returns formatted string of relevant code snippets
```

### 4.2 `tools/code/files.py`

```python
# read_file_tool(path, offset?, limit?)
# grep_tool(pattern, path?, glob?)
# search_replace_tool(path, old_string, new_string)
# write_tool(path, content)
```

All paths: resolved relative to `CODEBASE_PATH`. Reject paths outside workspace (e.g. `../` escape).

### 4.3 Graph Changes

```python
# Add node
builder.add_node("code", self._code_node)

# Add to supervisor routing
"code": "code",

# Code agent: no special chaining (like data_engineering)
builder.add_conditional_edges("code", route_after_agent, {"reporting": "reporting", "FINISH": END})
```

### 4.4 Router Update

```python
# Add to ROUTER_SYSTEM_PROMPT:
- **code**: Searching the codebase, reading/editing files, grep for exact text.
  Use for: "find where X is defined", "add a function to do Y", "refactor Z", "fix bug in file".

# Add to RouterDecision / AgentName: "code"
```

---

## 5. Docker / Environment

| Env Var | Default | Purpose |
|---------|---------|---------|
| `CODEBASE_PATH` | `/app` | Root path for codebase search and file tools |

**Optional volume mount** (for user's project):

```yaml
# docker-compose.override.yml or user's compose
agent:
  volumes:
    - ./my-project:/app/workspace:ro   # or :rw for edits
  environment:
    - CODEBASE_PATH=/app/workspace
```

---

## 6. Security / Sandboxing

| Concern | Approach |
|---------|----------|
| Path traversal | Reject paths outside `CODEBASE_PATH` (e.g. `..` or absolute outside) |
| File writes | Limit to `CODEBASE_PATH`; `write` and `search_replace` only within workspace |
| Sandboxed execution | **Not in scope** — no `run_terminal_cmd`. Code agent only reads/edits files. |

---

## 7. Efficiency vs. Effectiveness

| Aspect | Impact |
|--------|--------|
| **Efficiency** | One extra routing branch; Code agent runs only when needed. |
| **Effectiveness** | Code agent has focused prompt and tools; semantic search improves retrieval quality. |
| **Simplicity** | No new deps; same patterns as existing agents; minimal new files. |

---

## 8. Out of Scope (For Now)

- `run_terminal_cmd` with sandbox (adds complexity; defer)
- Tree-sitter / AST chunking (adds complexity; simple regex sufficient for v1)
- Separate indexing service (lazy indexing keeps it simple)
- Code agent → other agent chaining (e.g. code → data_engineering); can add later if needed

---

## 9. Approval Checklist

- [ ] Architecture: Add Code agent as fourth branch under supervisor
- [ ] Tools: 5 tools, no new pip deps
- [ ] Indexing: Lazy, simple chunking, ChromaDB
- [ ] Files: 3 new, 4 modified
- [ ] Security: Path validation, no shell execution

---

## 10. Next Steps After Approval

1. Create `tools/code/search.py` and `tools/code/files.py`
2. Create `agents/code.py`
3. Update `config/tools.yaml`, `supervisor/state.py`, `supervisor/router.py`, `supervisor/graph.py`
4. Add `CODEBASE_PATH` to `.env.example`
5. Update README with Code agent description and optional volume mount
