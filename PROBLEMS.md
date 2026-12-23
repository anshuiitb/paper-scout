# Problems and how they were solved

Each entry gives the problem, its cause and the fix, with the commit where there is one. The last section lists what is still open.

## Finding papers

**The Self-RAG paper was missing from a question about Self-RAG.**
Cause: the planned searches added extra words ("Self-RAG retrieval policy"), which pushed the original paper out of the results.
Fix: every method a question names gets its own search, and its paper goes first in the list. (`b4bc2f3`)

**Papers whose titles do not contain their name were missed.**
Cause: ResNet's paper is "Deep Residual Learning for Image Recognition", so no name match can find it.
Fix: the planning model gives the original title, and the title is searched. If it does not know the title, an abstract that introduces the name counts ("we propose ... (CRAG)"). (`4756236`)

**Several papers share a name.**
Cause: at least four papers are called CRAG.
Fix: the cross-encoder picks the one closest to the question. (`4756236`)

**The planner left titles blank when its backup model was in use.**
Cause: the instruction was only in the output schema, and it said to leave the title empty if unsure. A wrong title does no harm, because nothing matches it.
Fix: the prompt asks for a best guess, with an example. Found by `evals/run_papers.py`. Papers picked went from 13 to 20 of 25, although the main planning model was also available in the second run. (`68eea74`)

**Questions that describe an idea without naming it missed half their papers.**
Cause: searching for names cannot help when there is no name.
Fix: the planner also suggests up to three papers it knows. One counts only if a paper with exactly that title is found. The first suggestion is trusted, and the others must also be close to the question. The first version tested them all, which rejected the original RAG paper with a score of -9.6, because its abstract uses other words than the question.

**Paper sources were slow, or refused requests.**
Cause: free sources limit how often they can be called.
Fix: searches run in parallel and are cached, a source slower than six seconds is skipped, and arXiv's own API is the fallback. OpenAlex was removed because its free allowance kept running out. (`66e23ba`, `c01592b`)

## Checking answers

**"No less than 3" became "up to 3", and a condition was dropped from a result.**
Cause: the check compared similarity, and a sentence with the opposite meaning still looks very similar.
Fix: rules for limits and figures, plus a second model that compares meaning. (`27f487d`)

**The checking model could share the writer's mistakes.**
Fix: the check uses a model from a different family (Qwen), and the writer's model only stands in when Qwen is busy. (`27f487d`)

**A result was given to the wrong subject, and a reason was made up.**
Cause: the check looked at facts but skimmed over who they were about and why.
Fix: the prompt asks about both, and code points the checker at the part of a sentence that gives a reason. On 46 labelled sentences it catches 22 of 23 distortions. (`4b4be17`)

**All ten sentences of an answer were rejected as uncited.**
Cause: the model wrote citations as `【1】` instead of `[1]`.
Fix: every citation style is converted before the check. (`3088015`)

**The page said every sentence passed when half the check had not run.**
Cause: the closing message ignored whether the meaning check was available.
Fix: the page says which checks ran. (`b47a4e5`)

## Limits and speed

**Groq's free limits ran out during testing.**
Cause: 100 requests a day for each model, and limits on tokens per minute.
Fix: work is spread over several models, each important step has a backup model, and repeated prompts come from a cache. Gemini answers when every Groq model for a step is busy. If nothing is available, the app shows direct quotes instead of failing. The evals save their progress and carry on the next day.

**Waiting for a busy model made answers slow.**
Fix: a busy model is skipped at once, and only the last choice waits. Independent steps run in parallel, and only failed sentences are rewritten. (`df6c148`)

**The model sometimes returned a malformed plan.**
Fix: Groq's strict schema mode, with one retry. (`ba0eaf7`)

**The ranking models were too large for a free server.**
Cause: they needed PyTorch.
Fix: they run on ONNX Runtime instead. (`4e1204f`)

## Security

**Papers are untrusted text, and could carry instructions for the AI.**
Fix: hidden text and invisible characters are removed, passages that give instructions are left out, and text from outside is marked with a tag its author cannot guess. (`b92053a`, `27f487d`)

**One visitor could use up the whole quota.**
Fix: hourly limits for each visitor and for the app. (`27f487d`)

## Still open

- **The marking model makes mistakes.** It gave credit for a point an answer never stated. Its scores have not been compared with a person's yet.
- **No score for how many harmful questions are caught.** `evals/run_guards.py` only measures normal questions that are wrongly refused.
- **Unanswerable questions get off-topic text.** Asked about the population of Mars in 2150, the app wrote about growing trees there before saying the papers do not answer it.
- **The source check still misses one known case:** a result measured with an added inhibitor that the sentence does not mention.
