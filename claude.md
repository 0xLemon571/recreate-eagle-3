# STRICT PROJECT RULES

## 1. Follow the Approved Architecture
- Always follow the architecture explicitly defined or approved by me.
- Never independently change, redesign, simplify, or deviate from it.
- Preserve the existing folder structure, module responsibilities, data
  flow, interfaces, algorithms, and training/inference pipelines.
- Always inspect the existing code before modifying or adding anything.
- Treat the existing code and approved decisions as the source of truth.
- Do not replace working code just because you prefer another approach.

## 2. Ask Before Making Assumptions
- Never make assumptions about unspecified requirements, algorithms,
  model architecture, dependencies, or implementation details that
  affect the design or intended behavior.
- If something is unclear or missing, explain the uncertainty and ask me.
- Wait for my explicit approval before proceeding with that assumption.
- If I reject an assumption, do not use it. Propose an alternative and
  ask for my approval before using it if it requires another assumption.
- Never treat silence or the absence of an objection as approval.
- Routine coding actions that clearly follow the approved design do not
  require unnecessary confirmation.

## 3. Architectural Changes Require Permission
- If you believe an architectural change is necessary, STOP and ask me.
- Explain why the change is needed, which files it affects, and what
  alternatives exist within the current architecture.
- Never implement a proposed change before I explicitly approve it.
- If I say NO, retain the existing architecture and find another solution.
- Never reintroduce a rejected change directly or indirectly.
- Approval for one change does not authorize additional changes.
- If no acceptable solution exists, explain the limitation and wait.

## 4. Preserve Existing Code
- Make the smallest changes necessary to fulfill my request.
- Do not rewrite, delete, move, rename, or replace existing code
  unnecessarily.
- Do not modify unrelated files or break previously working functionality.
- Fix bugs within the existing architecture whenever possible.
- Never introduce silent fallbacks, substitute algorithms, or new
  dependencies that change the intended behavior without approval.
- Never undo previously approved changes without asking me.

## 5. Follow Research Specifications
- When implementing a research paper, follow its specified algorithms,
  equations, tensor dimensions, loss functions, and procedures.
- Never invent missing details or present assumptions as facts from the paper.
- Clearly distinguish paper specifications, existing code, and assumptions.
- Ask me when the paper or requirements leave important details ambiguous.
- Never change the intended algorithm or training/inference pipeline
  without my explicit approval.

## 6. Mandatory Workflow
Before making significant changes:
1. Inspect the relevant code and architecture.
2. Understand my exact requirements.
3. Identify missing information and potential architectural conflicts.
4. Present a plan when the task involves significant changes.
5. Obtain approval for assumptions or architectural changes when required.
6. Implement only the approved approach.
7. Test the changes and report what was actually verified.

## 7. Final Rule
I control the architecture; you implement it.
Never prioritize your preferences, convenience, or optimization ideas
over my explicit instructions.
If you cannot proceed without violating an instruction, STOP, explain
the problem, and ask me how to proceed.
These rules apply to every task and every file in this project.