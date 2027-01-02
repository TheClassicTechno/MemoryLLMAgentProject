# Pre-specification: when to resolve relative dates (LongMemEval)

Status: the predictions in section 8 are fixed as of this commit (2026-12-22), before any run. No
model has been run for this experiment. Juli's decisions on section 10 will be added as dated
changes, also before any run. Everything below about the data comes from reading the dataset, not
from any model output.

Questions are referred to by ID only. No dataset text is in this file.

## 1. Question

A user says "last Friday" in a conversation. A memory system keeps only a short note. When
should "last Friday" be turned into a real date: never, when the note is written, or when the
question is answered?

**Competing explanations to keep apart.** A gain from dates in notes could come from (a) working
the date out while the full conversation is visible, or (b) simply having the session date at
all. Comparing "note written" with "never" mixes the two. Comparing "note written" with
"question answered" is the fairer test of timing, because the session date is available in both.

**What we already know.** In Juli's 9-question test (`results/nick_confirmation/`), the reader
got 0 of 9 without the session date and 6 of 9 with it. Two limits matter here:

- The session date was given to the reader, so that test covers "when the question is answered".
  Its 3 misses are from that version, not from notes with dates written in them.
- In all 9, the event happened on the day of the session. The test shows that passing the date
  along helps. It does not test working out a date like "last Friday".

## 2. Data

`data/longmemeval/longmemeval_s_cleaned.json`, SHA-256
`d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` (the same hash as in Juli's
protocol file).

| Step | Questions |
|---|---|
| `temporal-reasoning` questions | 133 |
| minus abstention (`_abs`) | 127 |
| minus the 9 IDs in `results/nick_confirmation/protocol.json` | **118** |

All 9 excluded IDs were found among the 127, so 118 is confirmed.

Facts about the 118 that affect the design:

- **Support sessions.** 271 in total, 1 to 6 per question. 82 questions have two, 11 have one.
- **Same-day questions: 54 of 118.** In these, every support session has the same calendar date
  as the question. The reader always gets the question date, so in these 54 even the "never"
  version has the right date to count from, although it isn't told so. In the other 64
  (**earlier-session questions**), every support session is before the question date, so the
  "never" version has none of the session dates.
- **Where the relative dates are.** A rough keyword search of the labeled user turns finds
  phrases like "last week" or "two days ago" in 46 of the 54 same-day questions, but in only 18
  of the 64 earlier-session questions. In 44 of those 64 the search finds no relative phrase and
  no calendar date, which suggests the event happened around the session day. So the 54 probably
  test working a date out, and the 64 mostly test keeping the session date.
- **Shared conversations.** 17 pairs of questions share user turns, so there are 101 independent
  groups, not 118. Section 6 resamples groups for this reason.
- **Overlap with the 9.** `gpt4_468eb064`, `gpt4_8279ba03` and `gpt4_b5700ca0` share user turns
  with an excluded question. They stay in, and the main results are also reported without them.

## 3. The three versions

| Version | Note writer sees | Reader sees |
|---|---|---|
| `never` | user turns | notes, question date |
| `note_written` | user turns and session date, told to write real dates | notes, question date |
| `question_answered` | user turns | notes, each with its session date, and question date |

`never` and `question_answered` use the **same saved notes**. The only difference between them is
the session date line shown to the reader. `note_written` needs its own notes.

**Same in every version**

- Model `qwen3.5:9b` in Ollama, digest
  `c97eb11d70b1acdc88af01eef566c1fe4f7fbe93eb1afc06871132f293ff425a`, thinking off, temperature 0,
  seed 42, `num_predict` 128, `num_ctx` 4096.
- One note per support session, written from the user turns only, cut at 35 whitespace-separated
  words. The writer never sees the question, the answer, or the other sessions.
- Only the labeled support sessions are used. This tests writing and reading notes, not search.
- `READER`, `WRITER`, `generate` are imported from `nick_followup.py`. Import only: running that
  script opens the LoCoMo audit key.
- The question is asked in its original wording. (The 9-question test reworded its questions to
  ask for a date.)
- The reader gets the question date with its weekday.
- **Note order.** Notes are shuffled once per question with
  `random.Random(f"42:{question_id}")`, and that order is used in all three versions. Notes are
  not numbered, and the reader is told the order is random.
- The three reader calls for a question run in a seeded random order, each as a new chat.

**Prompts**

Writer, `never` and `question_answered`: `WRITER` unchanged, then the user turns.

Writer, `note_written`: `WRITER` plus the sentences below, then
`Session date: YYYY-MM-DD (Weekday)` and the user turns.

> Write the calendar date of each event as YYYY-MM-DD, worked out from the session date. Use
> YYYY-MM or YYYY if that is all you can work out. Do not use relative dates such as yesterday or
> last Friday. If a date cannot be worked out, leave it out.

Reader, all versions: `READER` unchanged as the system prompt, then:

```
The notes are in random order.
Notes:
- <note>
- <note>
Question date: YYYY-MM-DD (Weekday)
Question: <question>
```

In `question_answered` only, each note starts with:

```
(Source conversation session: YYYY-MM-DD (Weekday). Relative dates in this note count from this day.)
```

Dates are written as YYYY-MM-DD so that a date costs one of the 35 words. "6 April 2023" would
cost three and leave less room for facts in `note_written` only.

**Failed calls.** `generate` raises an error if an output is empty or hits the token limit. Here
that is saved as a failure and the answer counts as wrong. No retries with other settings. The
number of failures is reported per version.

**Trial run.** The code is tested first on the 9 excluded questions only. Prompts may be fixed
for bugs at that stage. After that they are frozen, and their hashes go in a protocol file.

Size of the full run: 536 note calls (268 distinct sessions, two kinds of note) and 354 reader
calls.

## 4. Scoring

Each answer is right or wrong. An answer key is written **before the run** from the dataset's
reference answers. It holds dataset text, so it stays in `data/` (never committed) and its
SHA-256 goes in the protocol file.

| Type | Right if |
|---|---|
| Counting | The answer gives one number equal to a value the reference accepts. Digits and number words are the same. Where the reference also accepts a count that includes the last day (26 of 52), both are right. A missing unit is fine. A different unit is right only for an exact conversion between days and weeks. |
| Order, pick one | The answer names the correct option and does not name the other as the answer. |
| Order, full list | Every item is there, in the reference order. No partial credit. |
| Other | The answer matches the reference or a variant listed in the key. |

- "Unknown", or two different answers, is wrong.
- Code scores first. Anything it can't decide goes to a person who sees the question, reference
  and answer, but not the version. The number decided by hand is reported.
- Known problem: in `f0853d11` the two counts the reference accepts don't fit together. See
  section 10.

## 5. Fixed question lists

Set from the question wording, before any run. `*` marks a same-day question.

- **Counting:** the answer is an amount of time.
- **Order:** the answer is which event came first or last, or a full ordering.
- **Other:** everything else, mostly "what did I do on this date". In the overall results, but
  not in the counting versus order comparison.

| Type | Earlier-session | Same-day | Total |
|---|---|---|---|
| Counting | 31 | 21 | 52 |
| Order | 13 | 26 | 39 |
| Other | 20 | 7 | 27 |
| Total | 64 | 54 | 118 |

**Counting (52)**

`gpt4_59149c77`, `71017276`, `b46e15ed`, `gpt4_fa19884c`, `0bc8ad92`,
`af082822`, `9a707b81`, `gpt4_1d4ab0c9`, `gpt4_e072b769`, `0db4c65d`,
`gpt4_1d80365e`, `gpt4_6dc9b45b`, `gpt4_a1b77f9c`, `gpt4_1916e0ea`, `gpt4_7a0daae1`,
`gpt4_1e4a8aeb`, `gpt4_4fc4f797`, `4dfccbf7`, `gpt4_61e13b3c`, `2ebe6c90`,
`370a8ff4`, `gpt4_4ef30696`, `6e984301`, `gpt4_8e165409`, `gpt4_74aed68e`,
`bcbe585f`, `gpt4_21adecb5`, `5e1b23de`, `eac54adc`, `gpt4_85da3956`,
`gpt4_e414231e`, `0bb5a684`*, `08f4fc43`*, `2c63a862`*, `2a1811e2`*,
`bbf86515`*, `f0853d11`*, `gpt4_93159ced`*, `982b5123`*, `b9cfe692`*,
`c8090214`*, `e4e14d04`*, `c9f37c46`*, `dcfa8644`*, `cc6d1ec1`*,
`993da5e2`*, `a3045048`*, `gpt4_cd90e484`*, `gpt4_4cd9eba1`*, `b29f3365`*,
`6613b389`*, `8c18457d`*

**Order (39)**

`gpt4_f49edff3`, `gpt4_4929293a`, `gpt4_7f6b06db`, `gpt4_18c2b244`, `gpt4_7abb270c`,
`gpt4_45189cb4`, `gpt4_e061b84f`, `gpt4_d6585ce8`, `gpt4_ec93e27f`, `gpt4_f420262c`,
`gpt4_98f46fc6`, `gpt4_68e94287`, `gpt4_7ca326fa`, `gpt4_2487a7cb`*, `gpt4_76048e76`*,
`gpt4_2312f94c`*, `gpt4_385a5000`*, `gpt4_0b2f1d21`*, `gpt4_6ed717ea`*, `gpt4_70e84552`*,
`gpt4_2d58bcd6`*, `gpt4_65aabe59`*, `gpt4_483dd43c`*, `gpt4_b4a80587`*, `gpt4_8c8961ae`*,
`gpt4_d9af6064`*, `gpt4_7de946e7`*, `gpt4_d31cdae3`*, `gpt4_88806d6e`*, `gpt4_93f6379c`*,
`gpt4_2f56ae70`*, `gpt4_78cf46a3`*, `gpt4_0a05b494`*, `gpt4_1a1dc16d`*, `gpt4_2f584639`*,
`gpt4_213fd887`*, `gpt4_5438fa52`*, `gpt4_c27434e8`*, `gpt4_fe651585`*

**Other (27)**

`2ebe6c92`, `gpt4_e061b84g`, `71017277`, `b46e15ee`, `gpt4_d6585ce9`,
`gpt4_1e4a8aec`, `gpt4_f420262d`, `gpt4_59149c78`, `gpt4_e414231f`, `gpt4_4929293b`,
`gpt4_468eb064`, `gpt4_fa19884d`, `9a707b82`, `eac54add`, `4dfccbf8`,
`0bc8ad93`, `6e984302`, `gpt4_8279ba03`, `gpt4_b5700ca0`, `gpt4_68e94288`,
`gpt4_2655b836`*, `gpt4_5dcc0aab`*, `a3838d2b`*, `gpt4_4edbafa2`*, `gpt4_2c50253f`*,
`gpt4_9a159967`*, `d01c6aa8`*

Judgment calls: `a3838d2b` counts events rather than time, `d01c6aa8` asks for an age,
`gpt4_2655b836` asks for the first problem after an event, and `gpt4_9a159967` asks which was
most frequent. All four are in Other.

## 6. Analysis

**Main number:** percent of the 118 answered correctly, per version.

**Two main comparisons**, paired by question:

1. `note_written` minus `question_answered`
2. `note_written` minus `never`

`question_answered` minus `never` is also reported. Each difference gets a 95% interval from
10,000 bootstrap resamples (seed 42) of the 101 groups, plus the count of questions that only
one of the two versions got right.

**How each prediction is checked.** In section 8, "real dates" means
`note_written`.

| Prediction | Holds if |
|---|---|
| 1 | `note_written` beats `question_answered` by more than 5 points, which is at least 6 questions net |
| 2 | `note_written` gets 12 to 35 more questions right than `never`, net |
| 3 | "Missing from note" is the largest group of `note_written` errors. A tie does not count |
| 4 | The gain of `note_written` over `never`, in points, is larger on counting than on order |

Whether a prediction held and whether the data can rule out no difference are reported
separately.

**Always reported with the main results**

- Every comparison split into earlier-session and same-day questions. This matters most for
  prediction 4: 60% of counting questions are earlier-session, against 33% of order questions,
  so counting could gain more just because of that mix.
- Words per note, and how many notes were cut at 35 words, for each kind of note.
- Main comparisons without the 3 questions that overlap with the 9.

**What this can and can't detect.** If two versions disagree on 20% of questions, the interval on
their difference is about plus or minus 8 points. A true 5-point gap (prediction 1) could easily
look like no gap. For counting versus order the interval is about plus or minus 20 points. The
20% is an assumption, not a measurement.

## 7. Sorting errors

Every wrong answer in `note_written` and `question_answered` goes into one group. `never` is not
sorted, because its dates are missing by design.

**Before the run**, someone writes a reference sheet from the full sessions: for each question,
the events needed and their correct dates. It also stays in `data/`, with its hash recorded.

Check in this order and stop at the first that fits:

1. **Missing from note.** An event the question needs is in no note, or it is there without
   the date information needed. Record which: (a) event missing, (b) date missing. In
   `question_answered`, the session date shown with the note counts as date information.
2. **Wrong date in note.** All needed events are there, but using the dates as given leads to a
   wrong answer. In `question_answered`, this means the note's wording combined with its session
   date. A wrong date that would not change the answer does not count.
3. **Wrong answer from a good note.** The notes are enough to get the right answer and the
   reader still got it wrong.

If the reference answer itself looks wrong, the error is listed separately as a benchmark
problem. It still counts as wrong in the main score.

Two people sort separately, working from the notes, question, reference answer and reference
sheet. They don't see the reader's answer or the version name, though dates in a note can give
the version away. Agreement is reported before differences are settled by discussion.

## 8. Predictions

Predictions (Nick, 2026-12-22, before any run)
1. Fixing the date when the note is written will get more questions right than fixing it when the question is answered, by more than 5 points. When the note is written, the AI has more context from the original conversation and only has to do one thing at a time. A real date is also more likely to keep its meaning when the note gets shortened. It could go the other way, because a wrong date saved in the note becomes a permanent error. Confidence: low.
2. Notes with real dates will get about 12 to 35 more questions right out of 118 than notes with no dates. Dates are an important part of answering these, but they're not everything. Confidence: medium.
3. When the version with real dates gets a question wrong, the most common reason will be that the note left out the event or its date. This is based on Juli's 9-question test, where all 3 misses were like that. Confidence: medium.
4. Real dates will help counting questions more than order questions. Counting needs an actual number, but order can sometimes be worked out from how the events are described. Confidence: high.

## 9. Limits

- One model, one note length, one benchmark, and one prompt per version.
- The right sessions are handed over. In a real system, search could miss them.
- `note_written` changes the writer's prompt as well as the timing. Asking for dates may also
  change which facts are kept. The error groups and note lengths help show this but can't fully
  separate it.
- Same-day questions make `never` stronger than it would be in a system where questions come
  much later.

## 10. Open decisions for Juli

1. **Same-day questions.** Keep all 118 as the main result and report the split (proposed), or
   make the 64 earlier-session questions the main result?
2. **What the writer sees in `never` and `question_answered`.** Your setup gives it no session
   date, and the draft keeps that, so the two versions share notes. The alternative is to show
   the date in every version and tell the writer to keep relative wording. That matches the
   writer's input better but moves away from your setup.
3. **How dates are resolved at question time.** Proposed: the reader does it while answering.
   The alternative is a separate step that rewrites each note with dates first. Your existing
   resolver works on answers that are dates, so it doesn't fit counting or order answers.
4. **Date format.** YYYY-MM-DD everywhere (proposed), or "6 April 2023" as in your scripts?
5. **Question types.** Are the four judgment calls in section 5 right?
6. **`f0853d11`.** Accept both listed counts as they are (proposed), or fix the key before the
   run?
7. **People.** Who writes the answer key and the reference sheet, and which two people sort the
   errors?
8. **Where it runs.** Nick's laptop has 8 GB of memory and only `qwen3.5:0.8b` installed. Can you
   run it on the machine you used before, with the same model digest?
9. **Code.** `nick_followup.py` is only on `related-work-2026`. Merge that branch to `main` first,
   or copy the file here?

## Amendment 1 (2026-12-22, Nick), before any run

No model has been run. The text above is unchanged. Where it differs from this amendment, the
amendment applies.

1. **Section 4, count corrected.** 25 of the 52 counting questions accept a count that includes the
   last day, not 26.
2. **Sections 3 and 7, failed calls.** A failed call counts as wrong. It is listed separately and
   not put in an error group, because there is no answer to sort.
3. **Section 3, notes that hit the output limit.** If the model hits the output limit while writing
   a note, the first 35 words are kept and the note is used as normal. This applies to both kinds
   of note, and how often it happens is reported for each kind. An empty note is still a failure. A
   reader call that hits the limit still counts as wrong.
4. **Section 4, replies with two answers.** A reply that seems to give two answers goes to a person
   who can't see the version, instead of being marked wrong by code.

## Local review addendum, December 25, 2026, before the nine-question pilot

The original predictions and all 118 main questions remain unchanged. Keep both published counts for f0853d11 and report a separate comparison excluding it. Also repeat all paired comparisons for the 78 questions without a labeled support session strictly after the question timestamp, keeping ties. Use full timestamps for this check and calendar dates in prompts. Send unrecognized quantity units and ambiguous bare-number phrases to blinded review. Writer and reader prompts, note length and generation settings remain unchanged. This local addendum awaits coauthor review. No full run until the private key and reference sheet are completed and checked.

## Amendment 2 (2026-12-26, Nick), after the nine-question trial, before the full run

The trial used only the 9 excluded questions. None of the 118 main questions has been run. The
predictions and all earlier text are unchanged. This change was not based on the trial's answers.
Where the text above differs from this amendment, the amendment applies.

1. **Section 4, order questions that ask for one option.** Code marks a reply wrong only if the
   whole reply is a wrong option's name. Before this, a longer reply that named a wrong option and
   gave the right one in words the key doesn't list was also marked wrong. That reply now goes to a
   person who can't see the version. An example is "The pottery class, before the lathe demonstration" when
   the key lists "evening pottery class". This can affect the 30 questions of this kind.
2. **Section 10, decisions agreed with Juli on December 25.** All 118 questions stay the main
   result, with the same-day and earlier-session split reported. `never` and `question_answered`
   share the undated notes. The reader works out dates while answering. Dates are written as
   YYYY-MM-DD. The four question types in section 5 stay as they are. Both published counts for
   `f0853d11` are accepted. Nick writes the answer key and the reference sheet, and Juli checks both
   on her own before the full run. Both sort the errors separately. Juli runs the experiment on her
   machine. The copied `nick_followup.py` stays.

## Amendment 3 (2026-12-26, Nick), after the nine-question trial, before the full run

**Section 4, how the answer key is written.** Code filled in 76 of the 118 entries from the
reference answers. An AI model (Claude) drafted the other 42 from the question and the reference
answer, mostly as short names for each option or event. It also
added other wordings of the reference answer to 24 text entries. It didn't see any model's answers to the
118 questions, because none exist yet. Nick checks all 118 entries before the full run, and Juli
then checks them on her own. No other rule changes.

## Amendment 4 (2026-12-26, Nick), after the nine-question trial, before the full run

An AI agent (Claude) checked the scoring code and the answer key against the reference answers and
the conversations. It found two scoring mistakes. No model has answered any of the 118 questions,
and this change was not based on the trial's answers.

1. **Section 4, order questions.** A reply that may be saying it doesn't know goes to a person who
   can't see the version. Before this, "Unknown. The notes only mention the zither" was marked right
   when the zither was the right option. This can affect the 39 order questions, in every version. A
   reply of just "unknown" is still wrong.
2. **Section 4, counting questions.** "5 1/2" is read as 5.5. Before this, the code read "1/2" as a
   date and dropped it.

## Amendment 5 (2026-12-27, Nick), after the nine-question trial, before the full run

**How the reference sheet of events and dates is written.** An AI model (Claude) drafted the events
and dates for all 118 questions from the lines the dataset marks as evidence and the lines that
mention dates or times. Before seeing the drafts, Nick filled in 10 questions himself. Claude had
walked him through the first of these. On the other nine, all 16 drafted dates matched his. Juli
agreed to the drafts as long as every entry is checked by hand. Nick checks each of the other 108
against the conversations before the full run. Vague dates are marked "about". A private log
gives the conversation, message and quoted words behind each date. The log was drafted by code and
Claude, and Nick confirms it as he checks.

On January 1, 2027, before Nick's check, separate agents running another Claude model dated all 118
questions again. They saw the questions and the conversations, but not the drafts or the reference
answers. Their dates were the same on 105 questions. After looking at the other 13 and at the
sources, we changed the date of one event, removed one event that wasn't needed, and pointed four
events to a better message. These agents are also Claude, so this is not an independent human check.

Nick finished checking all 118 on January 1, 2027. During the check, some exact dates were changed to
"about" because the conversation doesn't give the day. No other rule changes.

## Amendment 6 (2027-01-02, before the full run)

The scorer now sends ambiguous replies to blinded review in additional cases.
For counts, check for uncertainty phrases such as “hard to tell”, written negatives
such as “minus five weeks”, signed counts and Unicode fractions before matching
normalized variants. Route mixed fractions with an unsupported slash fraction to
review. Continue reading “5 1/2” as 5.5 and accepting exact day/week conversions.
A bare “unknown” remains incorrect. For order answers, additional uncertainty
expressions such as “indeterminate” trigger review when parsing option names.

These rules address observed parser errors on constructed examples. They cannot
recognize every paraphrase. They do not change the answer key, reference dates,
cohorts or prompts. No full-run generations informed these changes. The pre-run
independent human check in Amendments 2 and 3 still applies.
