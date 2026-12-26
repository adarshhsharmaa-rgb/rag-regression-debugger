"""Controlled release pairs. No retrieval results or model predictions are cached here."""

from copy import deepcopy


def _document(title: str, text: str) -> dict:
    return {"id": title.lower().replace(" ", "-"), "title": title, "text": text}


def _example(
    slug, question, guide, related, *, before=None, after=None, published=None,
    required=None, citation=None, status="regression", repairs=(),
):
    """Published text is what the new index contains. Required text is the release spec."""
    primary = _document(*guide)
    baseline = {
        "corpus": [primary, _document(*related)],
        "chunking": {"size": 80, "overlap": 10},
        "embedding": {"mode": "concept"},
        "retrieval": {"mode": "hybrid", "k": 5},
        "reranking": {"mode": "relevance", "keep": 1},
        "generation": {"mode": "first"},
        **(before or {}),
    }
    candidate = deepcopy(baseline)
    candidate.update(after or {})
    if published:
        candidate["corpus"][0]["text"] = published
    if citation:
        candidate["corpus"][0]["id"] = citation
    # Avoid exposing the expected source through its position in the snapshot.
    for snapshot in (baseline, candidate):
        snapshot["corpus"].sort(key=lambda doc: doc["id"])
    return {
        "id": slug,
        "title": primary["title"],
        "question": question,
        "baseline": baseline,
        "candidate": candidate,
        "expected": {
            "baseline": {"answer": primary["text"], "citation": primary["id"]},
            "candidate": {"answer": required or primary["text"], "citation": primary["id"]},
        },
        "truth": {"status": status, "repairs": [list(group) for group in repairs]},
    }


# Single-stage failures. Each group also changes settings unrelated to the failure.
_RERANKING = (
    ("pro-restore", "How long can I restore deleted projects on Pro?",
     ("Pro restore guide", "Pro projects can be restored for 30 days after deletion."),
     ("Free restore guide", "Free projects can be restored for 7 days after deletion.")),
    ("team-seats", "How many guest seats does a Team subscription include?",
     ("Team guest seats", "A Team subscription includes 10 guest seats."),
     ("Starter guest seats", "A Starter subscription includes 2 guest seats.")),
    ("linux-installer", "Which package installs the Linux CLI?",
     ("Linux CLI installer", "Install the Linux CLI with the relay-cli package."),
     ("Linux server installer", "Install the Linux server with the relay-daemon package.")),
    ("webhook-region", "Where are EU webhook logs stored?",
     ("EU webhook logs", "EU webhook logs are stored in Frankfurt."),
     ("US webhook logs", "US webhook logs are stored in Virginia.")),
)

_CORPUS = (
    ("invite-expiry", "When does a workspace invite expire?",
     ("Workspace invite expiry", "A workspace invite expires after 72 hours."),
     ("Guest invite expiry", "A guest invite expires after 12 hours."),
     "A workspace invite expires after 24 hours."),
    ("image-size", "What is the avatar image size limit?",
     ("Avatar image size", "Avatar images must be smaller than 5 MB."),
     ("Banner image size", "Banner images must be smaller than 10 MB."),
     "Avatar images must be smaller than 2 MB."),
    ("artifact-region", "Where is the primary artifact mirror?",
     ("Primary artifact mirror", "The primary artifact mirror is in Dublin."),
     ("Fallback artifact mirror", "The fallback artifact mirror is in Paris."),
     "The primary artifact mirror is in Madrid."),
)

_CHUNKING = (
    ("billing-window", "When are monthly usage reports available?",
     ("Monthly usage reports", "Monthly usage reports become available at noon UTC on the second day of each month."),
     ("Weekly usage reports", "Weekly usage reports arrive every Monday.")),
    ("token-refresh", "When should clients refresh a session token?",
     ("Session token refresh", "Clients should refresh a session token at least five minutes before it expires."),
     ("Access token scope", "An access token grants read access by default.")),
    ("branch-policy", "How many reviews does a protected branch require?",
     ("Protected branch reviews", "A protected branch requires two reviews from maintainers before a change can be merged."),
     ("Release branch reviews", "A release branch needs three reviewers.")),
    ("file-history", "How many file versions does the desktop client retain?",
     ("Desktop file versions", "The desktop client retains the last twenty file versions for each synchronized directory."),
     ("Mobile file versions", "The mobile client retains just the latest version.")),
)

_EMBEDDING = (
    ("upload-limit", "What is the upload limit on Pro?",
     ("Professional uploads", "Professional uploads have a hard cap of 8 GB."),
     ("Free upload policy", "The free plan permits files up to 50 MB.")),
    ("job-workers", "What is the maximum worker concurrency?",
     ("Threads cap", "Parallelism is limited to 16 threads per queue."),
     ("Worker logs", "Logs for a worker are retained for 14 days.")),
    ("archive-retention", "What is the backup retention duration?",
     ("Archive expiry", "Archives are kept for 90 days."),
     ("Backup format", "Backup files are written in compressed JSON.")),
    ("retry-delay", "What is the delay between retries?",
     ("Attempts pause", "Wait 15 seconds before repeating the request."),
     ("Delay reports", "The notification report displays delivery latency in milliseconds.")),
)

# The short title wins reranking, but the longer legacy page wins lexical retrieval.
_RETRIEVAL = (
    ("runner-timeout", "What is the default timeout for a runner job?",
     ("Runner job timeout", "An idle job stops after 45 minutes."),
     ("Legacy pool", "The default timeout for a runner job in the legacy pool is 10 minutes.")),
    ("event-batch", "What is the default batch size for event delivery?",
     ("Event delivery batch size", "The system groups up to 500 events per request."),
     ("Sandbox defaults", "The default batch size for event delivery in the sandbox is 25.")),
    ("proxy-port", "Which port does the gateway proxy listen on by default?",
     ("Gateway proxy port", "The proxy accepts connections on port 8443."),
     ("Local testing", "The gateway proxy in local testing will listen on port 3000 by default.")),
    ("build-cache", "What is the default duration of the build cache?",
     ("Build cache duration", "Cached builds are available for seven days."),
     ("Preview environments", "The default duration of the build cache for previews is two hours.")),
)

_GENERATION = (
    ("record-limit", "What is the CSV export record limit?",
     ("CSV export limit", "A CSV export can contain up to 100000 records."),
     ("PDF export limit", "A PDF export can contain up to 5000 records.")),
    ("audit-role", "Which role can download audit logs?",
     ("Download audit logs", "Only the owner role can download audit logs."),
     ("View audit logs", "Administrators may view audit logs in the console.")),
    ("api-version", "Which version header does the public API accept?",
     ("Public API version header", "Send the version in the X-Relay-Version header."),
     ("Internal API header", "The internal API accepts the X-Preview header.")),
    ("email-quota", "How many email alerts can a project send daily?",
     ("Daily email alerts", "A project can send 500 email alerts per day."),
     ("Daily SMS alerts", "A project can send 25 SMS alerts per day.")),
)


def _single_faults():
    for row in _RERANKING:
        yield _example(*row, repairs=[["reranking"]], after={
            "reranking": {"mode": "reverse", "keep": 1},
            "retrieval": {"mode": "hybrid", "k": 3},
            "chunking": {"size": 48, "overlap": 6},
        })
    for *row, stale in _CORPUS:
        yield _example(*row, published=stale, repairs=[["corpus"]], after={
            "embedding": {"mode": "literal"},
            "generation": {"mode": "last"},
        })
    # The answer is still correct, but a stale source identifier breaks the citation.
    yield _example(
        "audit-source", "How often is the audit snapshot saved?",
        ("Audit snapshot interval", "An audit snapshot is saved every six hours."),
        ("Audit export interval", "An audit export runs every Sunday."),
        citation="retired-audit-snapshot", repairs=[["corpus"]],
        after={"retrieval": {"mode": "bm25", "k": 2}},
    )
    for row in _CHUNKING:
        yield _example(*row, repairs=[["chunking"]], after={
            "chunking": {"size": 7, "overlap": 2},
            "embedding": {"mode": "literal"},
            "retrieval": {"mode": "bm25", "k": 4},
        })
    for row in _EMBEDDING:
        yield _example(*row, repairs=[["embedding"]], before={
            "retrieval": {"mode": "vector", "k": 2},
            "reranking": {"mode": "passthrough", "keep": 1},
        }, after={
            "embedding": {"mode": "literal"},
            "chunking": {"size": 32, "overlap": 4},
            "generation": {"mode": "last"},
        })
    for row in _RETRIEVAL:
        yield _example(*row, repairs=[["retrieval"]], before={
            "retrieval": {"mode": "bm25", "k": 2},
        }, after={
            "retrieval": {"mode": "bm25", "k": 1},
            "embedding": {"mode": "literal"},
            "chunking": {"size": 64, "overlap": 4},
        })
    for row in _GENERATION:
        yield _example(*row, repairs=[["generation"]], before={
            "reranking": {"mode": "relevance", "keep": 2},
        }, after={
            "generation": {"mode": "last"},
            "retrieval": {"mode": "hybrid", "k": 2},
            "chunking": {"size": 40, "overlap": 5},
        })


def _interactions():
    yield _example(
        "sync-period", "How often does desktop sync run?",
        ("Desktop sync period", "Desktop sync runs every 15 minutes."),
        ("Mobile sync period", "Mobile sync runs every hour."),
        published="Desktop sync runs every 30 minutes.",
        before={"reranking": {"mode": "relevance", "keep": 2}},
        after={"generation": {"mode": "last"}, "embedding": {"mode": "literal"}},
        repairs=[["corpus", "generation"]],
    )
    yield _example(
        "sandbox-lifetime", "When are sandbox branches removed?",
        ("Sandbox branches", "Sandbox branches are removed after fourteen consecutive days without a successful deployment."),
        ("Feature branches", "Feature branches stay open until a merge."),
        before={"reranking": {"mode": "relevance", "keep": 2}},
        after={"chunking": {"size": 6, "overlap": 1}, "generation": {"mode": "last"},
               "retrieval": {"mode": "bm25", "k": 3}},
        repairs=[["chunking", "generation"]],
    )
    yield _example(
        "index-refresh", "What is the default refresh interval for the search index?",
        ("Search index refresh", "The index is rebuilt once an hour."),
        ("Demo configuration", "The default refresh interval for the search index in demos is 5 minutes."),
        published="The index is rebuilt every two hours.",
        before={"retrieval": {"mode": "bm25", "k": 2}},
        after={"retrieval": {"mode": "bm25", "k": 1}, "generation": {"mode": "last"}},
        repairs=[["corpus", "retrieval"]],
    )
    yield _example(
        "starter-projects", "What is the project limit on Free?",
        ("Starter workspaces", "The starter plan has a cap of three active workspaces per account."),
        ("Project naming", "Names must be unique within an organization."),
        before={"retrieval": {"mode": "vector", "k": 2},
                "reranking": {"mode": "passthrough", "keep": 1}},
        after={"embedding": {"mode": "literal"}, "chunking": {"size": 6, "overlap": 1},
               "generation": {"mode": "last"}},
        repairs=[["chunking", "embedding"]],
    )
    # Two different one-stage changes can each rule out a distracting passage.
    for slug, question, guide, related in (
        ("queue-size", "What is the production queue size?",
         ("Production queue size", "The production queue holds 5000 messages."),
         ("Staging queue size", "The staging queue holds 100 messages.")),
        ("mobile-pairing", "How long is a mobile pairing code valid?",
         ("Mobile pairing code", "A mobile pairing code is valid for 10 minutes."),
         ("TV pairing code", "A TV pairing code is valid for 2 minutes.")),
    ):
        yield _example(
            slug, question, guide, related,
            before={"retrieval": {"mode": "hybrid", "k": 1},
                    "reranking": {"mode": "relevance", "keep": 2}},
            after={"retrieval": {"mode": "hybrid", "k": 2}, "generation": {"mode": "last"},
                   "embedding": {"mode": "literal"}},
            repairs=[["retrieval"], ["generation"]],
        )


def _controls():
    # Current requirements are absent from both snapshots. A rollback cannot help.
    yield _example(
        "archive-price", "What is the monthly archive price?",
        ("Monthly archive price", "The monthly archive price is $8."),
        ("Monthly backup price", "The monthly backup price is $4."),
        published="The monthly archive price is $10.",
        required="The monthly archive price is $12.",
        after={"retrieval": {"mode": "vector", "k": 1}},
    )
    yield _example(
        "job-priority", "What is the default job priority?",
        ("Default job priority", "Jobs start at priority 3."),
        ("Scheduled job priority", "Scheduled jobs start at priority 1."),
        required="Jobs start at priority 5.",
        after={"chunking": {"size": 32, "overlap": 4}, "generation": {"mode": "last"}},
    )
    for slug, question, guide, related, new_text in (
        ("data-residency", "Where are Canadian backups stored?",
         ("Canadian backups", "Canadian backups are stored in Toronto."),
         ("European backups", "European backups are stored in Paris."),
         "Canadian backups are stored in Montreal."),
        ("python-support", "What is the minimum Python version?",
         ("Minimum Python version", "The SDK requires Python 3.10 or later."),
         ("Minimum Node version", "The CLI requires Node 18 or later."),
         "The SDK requires Python 3.11 or later."),
        ("delivery-retries", "How many webhook retries are allowed?",
         ("Webhook retries", "Webhooks allow three retries."),
         ("Email retries", "Email delivery allows two retries."),
         "Webhooks allow six retries."),
        ("login-link", "How long is the login link valid?",
         ("Login link expiry", "The login link is valid for 20 minutes."),
         ("Invite link expiry", "An invite link is valid for 24 hours."),
         "The login link is valid for 15 minutes."),
    ):
        yield _example(
            slug, question, guide, related, status="updated", published=new_text, required=new_text,
            after={"retrieval": {"mode": "bm25", "k": 2}, "embedding": {"mode": "literal"}},
        )
    for row in (
        ("data-format", "Which format is used for event payloads?",
         ("Event payloads", "Event payloads use JSON."),
         ("Audit payloads", "Audit payloads use XML.")),
        ("android-storage", "Where does Android store drafts?",
         ("Android drafts", "Android stores drafts in app storage."),
         ("Web drafts", "The browser stores drafts in IndexedDB.")),
        ("signed-commits", "Are signed commits required on main?",
         ("Signed commits on main", "All commits on main must be signed."),
         ("Signed tags", "Signing tags is optional.")),
        ("package-scope", "What is the default package scope?",
         ("Package scope", "New packages are private by default."),
         ("Registry scope", "Registry visibility is inherited from the team.")),
    ):
        yield _example(*row, status="healthy", after={
            "chunking": {"size": 40, "overlap": 4},
            "retrieval": {"mode": "vector", "k": 2},
            "generation": {"mode": "last"},
        })


def examples() -> list[dict]:
    """Return fresh independent scenarios, including evaluation-only truth labels."""
    return [*_single_faults(), *_interactions(), *_controls()]
