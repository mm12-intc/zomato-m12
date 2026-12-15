# Possible future work

Ideas that are out of scope for the current version. The first group comes from [architecture.md §12](Documents/architecture.md); the second from what the evaluation (§8) and the demo showed.

## New features

- [ ] **More cities.** Add datasets with the same columns plus a `city` column; the location dropdown becomes city → neighbourhood.
- [ ] **Search reviews by meaning.** Embed the review snippets so wishes like "romantic rooftop" match restaurants by meaning, not only by keywords.
- [ ] **Follow-up questions.** "Something cheaper?" or "Not Italian, maybe Thai" reuses the current preferences and shortlist.
- [ ] **Feedback.** Thumbs up/down on cards, stored and used to tune the shortlist scoring weights.
- [ ] **An API.** Wrap the recommender in FastAPI so a separate web or mobile front end can use it.

## Quality improvements found in testing

- [ ] **Always return the number of picks asked for.** For rare wishes ("buffet" on MG Road) both models returned only the places that matched, and the rest were filled from the shortlist without an AI explanation. Try a prompt rule such as "always return exactly N picks; note in the caveats when a pick misses a wish", then re-run the eval.
- [ ] **Fewer unsupported claims.** The model still sometimes states a quality with no evidence in the data (e.g. "pure vegetarian"). Options: a stricter prompt, a second check of each explanation against the data, or showing which review a claim came from.
- [ ] **Mention every loosened filter.** When several filters were loosened at once (Korean in Indiranagar), the model sometimes mentions only some of them. The app's notice lists them all, but the explanations should agree.
- [ ] **Summary consistent with the cards.** In one demo answer the summary said all picks were "low-medium" priced while two cost over ₹1,000 after the budget was widened.
- [ ] **Better "nearby" areas.** Zomato's browsing zones put some small neighbourhoods (Kengeri, Jakkur) in a zone on the other side of the city. A small table of real neighbouring areas would fix this.
- [ ] **Run the eval more than once per configuration.** Each configuration ran once on 18 scenarios, so differences of one or two scenarios may be chance. A paid Groq tier would remove the daily token limit that made this hard.
