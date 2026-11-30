# Instructions for agents working in this repository

## Plain-Language & First-Principles Standard

Every LLM research note, chapter summary, blog synthesis, course write-up, or conference brief in this repository must be generated and validated using the repeatable 5-Rung Why-Ladder + MML pipeline from `mehtama1234/research-signals`:
- Playbook: https://github.com/mehtama1234/research-signals/blob/main/docs/REPEATABLE-FIRST-PRINCIPLES-MML-PLAYBOOK.md
- CLI tool: `research-signals/src/research_signals/why_ladder.py` (`scaffold` → fill 5-Rung Why-Ladder + MML 3-Layer → `validate` → `render`)

Non-negotiable rules:
1. **Pin evidence:** Record exact source location, SHA-256 hash (`scaffold` auto-hashes local `--source` files), and honest inspection scope. Never invent numbers, titles, or claims not in the source.
2. **Climb all 5 Why-Ladder rungs:** `what_changed` → `why_it_helps` → `why_that_matters` (hitting one of the 6 fundamental limits: `information`, `waiting_or_movement`, `feedback_or_delay`, `sample_support`, `boundary_constraint`, `incentive_or_proxy_gap`) → `simple_picture` → `disproof_test`. Never use circular non-explanations ("more robust", "more efficient", "works better").
3. **Everyday words first (MML 3-Layer):** Layer 1 uses only 4–6 ordinary words (zero technical jargon, zero clichés, <= 26 words/sentence avg); Layer 2 gives a familiar analogy, explicit `what_analogy_does_not_preserve`, and one unfamiliar transfer puzzle; Layer 3 introduces technical terms anchored to their plain meanings plus evidence boundaries.
4. **Gate before review:** Run `why_ladder.py validate packet.json` until exit 0 and `why_ladder.py render packet.json --out lesson.md`. Keep `review_status: "draft_awaiting_meaning_review"` and `claims_allowed: false` until human meaning review.
