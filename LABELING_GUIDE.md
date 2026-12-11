# Labeling guide and decisions (CS 441 email classifier)

Classes are defined by **whether the reader must do something**, not by how urgent the email sounds.

| Label | Rule |
|---|---|
| `action_required` | The reader must do something specific: reply, submit, register/reserve, pay, complete mandatory training, attend a mandatory exam, or answer a personal request. Mass emails count if they contain a requirement for the reader. |
| `event_info` | Relevant, but nothing is required: course announcements, grades posted, confirmations/receipts, optional events, talks, club and department updates. |
| `ignorable` | Commercial promos, job-board digests and alerts, recruiter cold outreach, honor-society solicitations, sports/ticket marketing, generic automated notices. |

## Calls made during pre-labeling (check these when you review)

These were applied consistently. If you disagree with one, change it everywhere, not row by row.

1. **Exams:** "reservation available" for a CBTF exam and "exam today/tomorrow" reminders → `action_required` (the reader has to book or attend). Reservation *confirmed/canceled* → `event_info`.
2. **Deadline reminders:** "X due tonight / no submission yet" → `action_required`. "Homework N released / answers posted" → `event_info`.
3. **Canvas weekly digests, Piazza/Ed/Campuswire digests and single student forum posts** → `event_info` (course-relevant, nothing required). Canvas digests do list new assignments with due dates, so this is the most debatable call.
4. **Newsletters:** her own college, department and clubs (Siebel Weekly, Grainger Digest, EC Weekly, SWEekly, WIE Buzz, Undergraduate Newsletter) → `event_info`. Other campus units (Campus Rec, Global Engagement, TEC, ECON) and alumni magazines → `ignorable`.
5. **Career Center events sent through Handshake** → `event_info`. **Handshake job alerts, "hot job", saved-job nudges and recruiter messages** → `ignorable`.
6. **Campus policy/compliance massmails** (Title IX, copyright, consumer info, leadership statements) → `ignorable`. Operational massmails (finals postponed, outages, road closures) → `event_info`.
7. **Illini-Alerts:** "take shelter", "secure your location" or "leave the area" → `action_required` (low or medium confidence). "Avoid the area" updates and all-clears → `event_info`. Monthly TEST → `ignorable`.
8. **Personal threads where she is only cc'd** (consulting client updates, "thanks, see you then") → `event_info`. A direct question or request to her → `action_required`.
9. **Interview reminders she signed up for** → `event_info`. Being invited to schedule one, or an "[Action Required]" from a club → `action_required`.
10. **Vendor emails using "Action Required" wording** (yearbook portraits) → `ignorable`, low confidence.
11. **PhD-only fellowships/postdocs** → `ignorable`. Undergrad-eligible opportunities → `event_info`.

## Data processing

- 1,991 exported → 230 exact duplicates removed (subject + first 500 body chars), 187 of them the same quarantine digest → 1,761.
- 7 emails removed before sharing (personal academic, health-portal, payment and visa matters) → **1,754**.
- `sender_name` dropped; name, NetID, UIN, email addresses and phone numbers scrubbed from subject/body.
- Time split, each thread kept in one split: test = Sep 2026 onward, val = Mar–Aug 2026, train = earlier.
- 1,983 of 1,991 emails are their own thread, so the thread constraint barely changes the split. That's worth stating in the report.
