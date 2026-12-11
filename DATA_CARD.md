# Inbox Triage dataset card

## Source and purpose
Real university email from one consenting project member's Illinois Outlook inbox, April 2023–December 2026. The export contained 1,991 messages. This dataset measures actionability for student inbox triage, not time urgency. No existing ML benchmark supplies the final test set.

## Processing
230 messages were removed by matching normalized subject and the first 500 body characters (prefix-based deduplication, not full-body equality). Seven sensitive messages were excluded, leaving 1,754. The original collection used a 3,000-character body limit; the modeling script uses up to 2,000 cleaned body characters. Invisible padding was removed, and identifying details and links were scrubbed. These steps do not guarantee anonymity. `prepare.py` and `prep_clean.py` implement parts of the process; the initial LLM annotation and some privacy exclusions are not reproduced by these scripts alone.

## Labels and splits
The original LLM-assisted labels are used in the reported experiments. The LLM considered subject, sender and approximately the first 140 body characters; confidence and short reasons were recorded. The rules are in LABELING_GUIDE.md. A balanced blind sample of 60 train/validation messages was independently annotated by two humans: 53 agreements, Cohen's kappa 0.818. This does not mean every email or test label was independently human verified. A separate revised label version was explored but is not the input for the reported experiments.

| Split | Action required | Event/info | Ignorable | Total |
|---|---:|---:|---:|---:|
| Train (before March 2026) | 94 | 911 | 330 | 1335 |
| Validation (March–August 2026) | 9 | 136 | 44 | 189 |
| Test (September–December 2026) | 12 | 159 | 59 | 230 |

Threads are assigned to the split of their newest email; older messages in a crossing thread can consequently appear in a later split. The dataset is highly imbalanced. The small number of actionable test emails limits precision of recall estimates.

## Schema
- `id`, `received`, `split`, `conversation_id`, `conversation_topic`: message identity, chronology, grouping and partition.
- `subject`, `body_clean`, `text`: cleaned text, with subject and body joined by a separator.
- `sender_domain`, `sender_hash`, `is_illinois`, `n_recipients`, `massmail_flag`: sender and delivery metadata. Recipient count does not reliably capture BCC or mailing list size. Massmail flag is derived from subject text.
- `label`, `confidence`, `reason`, `in_review_queue`, `review_reason`: annotation and review metadata, not input features.

## Access and limitations
The actual messages, annotation records, row identifiers and per-email probabilities are private and not distributed. Aggregate model metrics are provided in the repository. Contact the project authors through the course submission for questions about the confidential data; any further sharing must be authorized. The dataset represents one inbox and one labeling policy, not a representative sample of all students. Generalization to other students was not established. Annotation noise, truncation, class imbalance and recurring templates can affect results.
