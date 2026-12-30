# corpus/

The documents the recruiter chatbot retrieves from. Everything in this folder except this README is
git-ignored, so personal answers never reach the public repo.

| Path | What goes in it |
|---|---|
| `questions/*.md` | Likely recruiter and hiring-manager questions. Replace each `TODO` with your answer. |
| `resume.md` | The resume as markdown (keep the PDF for downloads). |
| `jobs.md` | One section per job: scope, team, what you owned, results, why you joined and left. |
| `projects.md` | One write-up per project: problem, approach, tradeoffs, results, hardest part. |
| `bio.md` | One-sentence summary and a 150–250 word "tell me about yourself". |
| `skills.md` | Each skill with years, depth and where it was used. |
| `looking-for.md` | The general version of a cover letter, with no company names. |
| `evidence.md` | Education, publications, talks, writing, certifications, awards, open source. |
| `links.md` | Every URL the bot may cite. |
| `eval.yaml` | Test questions with expected behavior (answer / decline / unknown), for quality and drift checks. |

## Answer format

- Third person, with your name ("<Name> is open to remote work..."): it's clearer that a bot is speaking.
- Direct answer first, then one or two supporting details.
- Each `## question` and the text under it becomes one retrieval chunk, so every answer must make
  sense on its own: no "see above".
- Delete questions that don't apply. Add your own as `## question` headings in whichever file fits.
- `06-off-limits.md` holds the polite redirects for questions the bot should not answer (salary,
  references, personal details) and the fallback for anything the documents don't cover.
