# seeded quiz runs no longer share random streams

`eval_quiz(seed=s)` seeded question `i` with `s + i`, so runs with neighbouring seeds reused each
other's streams (seed 1 on question 0 equalled seed 0 on question 1) and five "independent" seeds
were largely the same draws. Question `i` now uses `s * 1_000_003 + i`
(`grimoire_ai.llm.eval.quiz.question_seed`). Sampled quiz results for a given seed change once;
greedy runs are unaffected.
