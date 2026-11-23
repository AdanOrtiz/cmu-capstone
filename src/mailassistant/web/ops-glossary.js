"use strict";
/* Plain-English names and explanations for every timeline row in the engineering view.
   `NODES` are agent steps (graph nodes); `ROLES` are the model calls made inside them. tests/integration/test_ops.py
   checks that every node and role used in the Python code appears here. */
const GLOSSARY = {
  NODES: {
    supervisor_intake: ["Intake: read the photo", "The Supervisor checks the image (size, format) and has the vision model transcribe the letter and pull out the sender, dates and amounts. A blurry, dark or cut-off page ends the run here with a “please take another picture” reply."],
    retrieval: ["Memory lookup", "The Retrieval agent finds the most similar earlier letters (top 3) and the user's profile, then stores this letter's paragraphs for next time. It only touches the vector database, so there is no model call."],
    interpreter: ["Interpret the letter", "Decides what the letter is and proposes next steps. Routine mail takes the quick path (one reading); ambiguous or high-stakes mail takes the deep path (three competing readings, then refinements of the best two)."],
    critic: ["Verify (the critic)", "An independent model plus fixed code checks (quotes must appear in the letter, actions must be allowed, dates and times must match) score each candidate reading, then the critic decides: verified, try again, or escalate."],
    action_execute: ["Act: calendar and email", "Runs only after a verified verdict. Checks for duplicates and conflicts, writes the calendar entry, reads it back to confirm it matches the letter, and emails the care team. Plain code, no model call."],
    action_escalate: ["Escalate to the care team", "The assistant was not sure, so nothing is acted on: the care team is emailed the letter, the top readings and the reasons. No calendar writes. Plain code, no model call."],
    supervisor_respond: ["Write the spoken answer", "The Supervisor writes the short plain-language reply for the elder; code then checks it does not claim anything that did not happen and swaps in a safe template if it does."],
    retrieval_recall: ["Gather stored facts", "For a question about earlier mail: collects the user's letters, calendar entries and the most relevant letter text, and works out which dates are past or upcoming. No model call."],
    supervisor_answer: ["Answer the question", "The Supervisor answers from the gathered facts only; code then checks every dollar amount, date and “overdue” claim against the stored data and falls back to a plain answer if one cannot be traced."],
  },
  ROLES: {
    extract: ["Read the photo (vision)", "Vision model transcribes the letter and extracts sender, dates, amounts, a category guess, how readable it was, and whether the page is complete."],
    interpret_react: ["Propose a reading (quick path)", "The interpreter model decides what the letter is, quotes evidence from it and proposes at most a calendar entry or care-team note; it may first look at the profile or history."],
    interpret_tot_l1: ["Three competing readings", "Deep path, level 1: the interpreter proposes three different possible meanings (for example official notice, advertisement, scam) so none is dropped too early."],
    interpret_tot_l2: ["Refine the best readings", "Deep path, level 2: for each reading the critic kept, the interpreter re-reads the letter, tightens the evidence and corrects details."],
    critic_judge: ["Judge one candidate", "A second, different model scores one candidate reading for evidence, usefulness and safety (0 to 1). Candidates that already failed a code check, or cannot reach the pass mark, are not sent."],
    respond: ["Write the reply", "The model writes the short, plain-language answer the elder hears, using only the facts of what happened."],
    summarize: ["Compress session notes", "Shrinks the running notes of this conversation so follow-up questions have context without a long prompt."],
    answer: ["Answer from stored letters", "The model answers the elder's question using only the stored letters and calendar entries it was given."],
    baseline: ["Baseline classifier", "Single-call comparison used by the benchmark script (not part of normal runs)."],
  },
  RETRY: "The previous reply was not valid, so the model was asked again with the error message.",
  TRUNCATED: "The reply hit the token limit and was cut off, which usually breaks the JSON; raise llm.max_tokens or shorten the prompt.",
  FAILED: "This attempt did not produce a usable answer.",
};
