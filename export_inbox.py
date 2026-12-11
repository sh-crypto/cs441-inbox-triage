"""
Export Outlook emails to a CSV for the Inbox Triage project.
Needs: Windows + classic Outlook (open and signed in) + `pip install pywin32`

Usage:
  python export_inbox.py --list                      # show mail stores/folders
  python export_inbox.py --counts                    # emails per month
  python export_inbox.py --start 2025-09-01 --out emails.csv
  python export_inbox.py --start 2025-09-01 --end 2025-12-01 --max 1200

To read a .pst instead of your live mailbox: in Outlook, File > Open & Export >
Open Outlook Data File, pick the .pst, then run with --store "<name shown by --list>".
"""
import argparse
import csv
import hashlib
from collections import Counter
from datetime import datetime

import win32com.client

OL_FOLDER_INBOX = 6
OL_MAIL_ITEM = 43


def get_inbox(ns, store_name):
    if store_name is None:
        return ns.GetDefaultFolder(OL_FOLDER_INBOX)
    for store in ns.Stores:
        if store.DisplayName == store_name:
            return store.GetDefaultFolder(OL_FOLDER_INBOX)
    raise SystemExit(f"Store '{store_name}' not found. Run with --list.")


def naive(dt):
    return datetime(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second)


def sender_smtp(item):
    try:
        if item.SenderEmailType == "EX":
            u = item.Sender.GetExchangeUser()
            if u is not None:
                return u.PrimarySmtpAddress or ""
        return item.SenderEmailAddress or ""
    except Exception:
        return ""


def iter_mail(folder, start, end):
    items = folder.Items
    items.Sort("[ReceivedTime]", True)  # newest first
    for item in items:
        try:
            if item.Class != OL_MAIL_ITEM:
                continue
            received = naive(item.ReceivedTime)
        except Exception:
            continue
        if end and received >= end:
            continue
        if start and received < start:
            break  # sorted newest-first, so we're done
        yield item, received


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--counts", action="store_true")
    ap.add_argument("--store", default=None)
    ap.add_argument("--start", default=None, help="YYYY-MM-DD (inclusive)")
    ap.add_argument("--end", default=None, help="YYYY-MM-DD (exclusive)")
    ap.add_argument("--max", type=int, default=None)
    ap.add_argument("--out", default="emails.csv")
    ap.add_argument("--body-chars", type=int, default=3000)
    args = ap.parse_args()

    ns = win32com.client.Dispatch("Outlook.Application").GetNamespace("MAPI")

    if args.list:
        for store in ns.Stores:
            print("Store:", store.DisplayName)
        return

    folder = get_inbox(ns, args.store)
    start = datetime.strptime(args.start, "%Y-%m-%d") if args.start else None
    end = datetime.strptime(args.end, "%Y-%m-%d") if args.end else None

    if args.counts:
        c = Counter()
        for _, received in iter_mail(folder, start, end):
            c[received.strftime("%Y-%m")] += 1
        for month in sorted(c):
            print(month, c[month])
        print("Total:", sum(c.values()))
        return

    cols = ["id", "received", "subject", "sender_name", "sender_domain",
            "sender_hash", "is_illinois", "n_recipients", "conversation_id",
            "conversation_topic", "body", "label"]
    n = 0
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for item, received in iter_mail(folder, start, end):
            smtp = sender_smtp(item).lower()
            domain = smtp.split("@")[-1] if "@" in smtp else ""
            try:
                body = (item.Body or "").strip()[: args.body_chars]
                n_rec = item.Recipients.Count
                w.writerow([
                    n, received.isoformat(), item.Subject or "",
                    item.SenderName or "", domain,
                    hashlib.sha1(smtp.encode()).hexdigest()[:10],
                    int(domain.endswith("illinois.edu")), n_rec,
                    item.ConversationID or "", item.ConversationTopic or "",
                    body, "",
                ])
            except Exception as e:
                print("skipped one item:", e)
                continue
            n += 1
            if n % 200 == 0:
                print("exported", n)
            if args.max and n >= args.max:
                break
    print(f"Done: {n} emails -> {args.out}")


if __name__ == "__main__":
    main()
