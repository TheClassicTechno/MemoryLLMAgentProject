# Annotator guide

# LoCoMo retention audit: annotator guide

## What you are doing
A memory system read a conversation between two people and wrote short **notes** about it. Afterwards a question about the conversation was asked. Your job is to decide whether the notes alone hold enough information to give the correct answer. You are not judging whether the notes are good or complete, only whether this one answer can be worked out from them.

Work alone. Don't discuss items with the other annotator until both of you have finished.

## What each row shows
| Column | What it is |
|---|---|
| `item` | Item ID (M001–M080). Don't change it. |
| `question` | The question about the conversation. |
| `gold_answer` | The correct answer. Take it as true. |
| `notes` | The numbered notes the system kept from one conversation session. |
| `answerable_yes_no` | **You fill this in:** `yes` or `no`. |
| `note_ids` | **You fill this in:** the numbers of the notes you used, e.g. `3` or `2;5`. Leave it empty if your answer is `no`. |
| `annotator_initials` | **You fill this in:** your initials. |

## The question to answer for each item
> **Do the NOTES, on their own or together, state enough to arrive at the GOLD ANSWER?**

The rules:
- **Paraphrases count.** The notes don't need the exact words. "Moved to the coast of Maine" supports the answer "Maine".
- **Combining notes counts.** If note 2 and note 6 together give the answer, write `yes` and `2;6`.
- **No outside knowledge.** Use only what the notes say: no general knowledge, no guessing, no "it's probably…". If you need a fact the notes don't give to bridge the gap, answer `no`.
- **Relative times need their anchor.** If the gold answer is a date, then "last week" or "two years ago" counts only when the notes also give the date it is measured from.
- **Hints are not enough.** If the notes are only consistent with the answer, or merely make it more likely, without actually stating it, answer `no`.

**Allowed labels:** `yes` or `no` (lower case). Answer every item. If you're unsure, pick the better-supported label and write a short comment after it, like `no (borderline)`. Don't add new columns.

## Two made-up examples (not from the real items)

**Example 1: `yes`**
- Question: *What instrument did Marco start learning this year?*
- Gold answer: *Cello*
- Notes: 1. Marco works night shifts at a bakery. 2. Marco signed up for weekly lessons on a large bowed string instrument, the cello, in January. 3. Priya recommends a music shop to Marco.
- Label: `yes`, note_ids `2`. The note states it directly.

**Example 2: `no`**
- Question: *When did Ana adopt her dog?*
- Gold answer: *3 May 2022*
- Notes: 1. Ana adopted a rescue dog named Biscuit about a month ago. 2. Ana takes Biscuit to the park every morning. 3. Leo asks Ana what breed Biscuit is.
- Label: `no`. Note 1 says "about a month ago", but no note gives the date that this is measured from, so the date can't be worked out.

## Practical tips
- Read the question and gold answer first, then scan the notes for that answer.
- Each item has 4 to 16 notes, usually about 9. Skim them, don't study them.
- Save often. Open the CSV in a spreadsheet app and save it as CSV, not .xlsx.

# Message sent to Annotator B with the sheet and guide (2026-12-04)

```text
I've attached a spreadsheet with 80 items and a short guide. For each item you read a question, its correct answer, and some short notes, then decide whether the notes alone give enough info to get the answer. Fill in:
* answerable_yes_no: yes or no
* note_ids: which note numbers support the answer
* annotator_initials: your initials
It takes about an hour, so split that time however u want. A few important things:
* Please do it yourself without using AI. The whole point is getting human judgments.
* Don't talk to me about any of the items until we're both done, because our answers need to be independent.
* Keep the files private and don't share them.
When you're done, just send the spreadsheet back to me.

Quick tips to make it easier:
1. Click the spreadsheet, then "Open with Google Sheets" at the top (or download it and open it in Google Sheets).
2. The question and answer columns are cut off, so select columns B, C and D, then Format → Wrapping → Wrap. Drag them wider if you want.
3. Read the guide first (ignore any weird symbols like # or *, that's just formatting).
4. For each row, fill in column E (yes or no), column F (the note numbers that support the answer, like "2, 5"), and column G (your initials).
5. When you're done, share the Google Sheet with just me, or download it (File → Download → CSV) and send it back.
```

# Follow-up message (same day)

```text
yeah no rush
u can split it up over a few days
but should be pretty simple
just use ur best judgement
and try to make the most accurate for yes or no
and the statements that say it
shld be pretty self explanatory
```

# Note on the note-ID format

The tips message gave the example as '2, 5' (comma), while the guide specifies '2;5' (semicolon). No separate clarification was sent. Annotator B used semicolons; the few formatting typos were normalized as recorded in PR #10.

# Approximate labelling time

Approximate labelling time: Annotator A about 1.25 hours, Annotator B about 1.5 hours.
