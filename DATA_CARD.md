# Inbox Triage dataset card

## Source and purpose
Real university email from one consenting project member's Illinois Outlook inbox, April 2023–December 2026. The export contained 1,991 messages. This dataset measures actionability for student inbox triage, not time urgency. No existing ML benchmark supplies the final test set.

## Processing
230 messages were removed by matching normalized subject and the first 500 body characters (prefix-based deduplication, not full-body equality). Seven sensitive messages were excluded, leaving 1,754. The original collection used a 3,000-character body limit; the modeling script uses up to 2,000 cleaned body characters. Invisible padding was removed, and identifying details and links were scrubbed. These steps do not guarantee anonymity. `prepare.py` and `prep_clean.py` implement parts of the process; the initial LLM annotation and some privacy exclusions are not reproduced by these scripts alone.

## Labels and splits
We developed an 11-rule labeling guide to ensure consistency across the three classes, defining action_required based on whether the recipient needs to perform an action rather than the urgency or tone of the email. Labels were assigned using the subject, sender, and approximately the first 140 characters of the email body, along with a confidence score and justification for each classification.

To assess labeling consistency, both group members independently annotated a blind, class-balanced sample of 60 emails (20 per class) drawn exclusively from the training and validation sets. We agreed on 53 of the 60 emails (88.3%), achieving a Cohen's kappa of 0.818. Six of the seven disagreements involved job-alert emails, reflecting differences in how individuals perceive the relevance and actionability of career opportunities.

| Split | Action required | Event/info | Ignorable | Total |
|---|---:|---:|---:|---:|
| Train (before March 2026) | 94 | 911 | 330 | 1335 |
| Validation (March–August 2026) | 9 | 136 | 44 | 189 |
| Test (September–December 2026) | 12 | 159 | 59 | 230 |

We used a chronological split to simulate real-world deployment on future incoming emails. All messages belonging to the same conversation were assigned to the split containing the most recent message in that thread to prevent conversation-level data leakage.

The dataset is highly imbalanced, with action-required emails accounting for only 6.6% of all messages. The limited number of actionable emails in the test set also introduces uncertainty in our recall estimates.

## Schema
- `id`, `received`, `split`, `conversation_id`, `conversation_topic`: message identity, chronology, grouping and partition.
- `subject`, `body_clean`, `text`: cleaned text, with subject and body joined by a separator.
- `sender_domain`, `sender_hash`, `is_illinois`, `n_recipients`, `massmail_flag`: sender and delivery metadata. Recipient count does not reliably capture BCC or mailing list size. Massmail flag is derived from subject text.
- `label`, `confidence`, `reason`, `in_review_queue`, `review_reason`: annotation and review metadata, not input features.

## Access and limitations
The actual messages, annotation records, row identifiers and per-email probabilities are private and not distributed. Aggregate model metrics are provided in the repository. Contact the project authors through the course submission for questions about the confidential data; any further sharing must be authorized. The dataset represents one inbox and one labeling policy, not a representative sample of all students. Generalization to other students was not established. Annotation noise, truncation, class imbalance and recurring templates can affect results.
