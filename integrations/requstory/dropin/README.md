# Knowledge Foundry in Requstory's research phase

Copy this folder into Requstory's repository (suggested: `research/foundry/`).
It is the Requstory side of one contract, `foundry.research/v1`; the other side
is the [knowledge-foundry](https://github.com/richardawe/knowledge-foundry)
service. Nothing here depends on how Requstory is built beyond Node 18+ for the
TypeScript client.

```
foundry/types.ts         the contract as TypeScript types
foundry/client.ts        call the foundry over HTTP (a job) or as a CLI
foundry/adapter.ts       Requstory map -> claims; result -> what each viewer may see
foundry/adapter.test.ts  the visibility rule, tested
schema/*.v1.json         JSON Schemas for request and result (source of truth)
examples/                a company request and a public-view result;
                         buyer-fit.request.json / buyer-fit.result.json (a real run)
docker-compose.foundry.yml  run the service next to Requstory's workers
```

## Where it fits

Requstory already reads a company's site and drafts the map. The foundry
does not replace that; it checks it, and adds what a website alone cannot say.

```
company maps its site on Requstory           (unchanged)
  -> Requstory drafts the map                (unchanged)
  -> company claims the page and asks for a knowledge foundry
       Requstory sends: domain, confirmed trading name, every map line as a claim
       foundry: collect (~40 s) -> build -> answer -> verify -> result
  -> Requstory shows, per map line, a verdict and the evidence the viewer may see
  -> company confirms or rejects held register matches; the next run uses them
```

Run it **on request, never on a schedule**: when a company asks, and again when
it confirms identity matches.

## What comes back

| Field | What it is | Who may see it |
|---|---|---|
| `identity` | Per register (Companies House, GLEIF, SEC EDGAR): matched entities, and whether the company's own site confirms each | public |
| `registers` | Labelled facts read from confirmed records: legal name, number, office, incorporation, status, current officers (names and roles only) | public |
| `site` | Rule-checked facts: role contact emails, phone numbers, robots.txt, sitemap, llms.txt, pages read | public |
| `claims[]` | Each map line with a verdict and its evidence | per evidence item |
| `answers[]` | The research questions, with what produced each answer | per answer |

Verdicts, strongest first:

* `corroborated`: a source other than the company states it, in a sentence that names the company.
  Press releases (wire services, or items carrying a wire dateline) count as the company's own
  voice, not as press.
* `self_reported`: only the company's own site says it.
* `label_only`: the words appear on the site, but only as a menu item, button or heading.
* `not_found`: nothing collected supports it. It can be the foundry's blind spot (a page
  it did not read, or content built in the browser that was not supplied in `pages`), so
  don't show `not_found` to a company as "Requstory was wrong".

## Buyer fit: checking the sales agent's claims about a prospect

The V1 sales agent drafts claims about a prospective *buyer* ("serves Mexican
street food", "caters for group bookings"). Send them with
`"template": "buyer-fit"` and each comes back with a verdict and the verbatim
sentence that supports it, from the page it was read on.

It uses only the prospect's **own website**: the `site` collector, at most 12
pages, commercial pages first (products, services, menu, catalogue, customers,
about, contact, wholesale, trade), menus and footers kept. There is **no news,
forum, review or restricted-licence feed** in this path: no Bing News RSS
(personal, non-commercial use only), no Hacker News, Reddit or review sites. A
test fails if one is added (`tests/test_buyer_fit_template.py`). So every
evidence item is `public`, and nothing in the result needs `viewOf` to hide it.

Request:

```json
{
  "contract": "foundry.research/v1",
  "template": "buyer-fit",
  "params": {"domain": "wahaca.co.uk", "name": "Wahaca", "uk_register": true},
  "claims": [
    {"id": "offer:1", "text": "Wahaca serves Mexican street food", "section": "Offer"},
    {"id": "contact:1", "text": "Wahaca publishes a contact page", "section": "Contact"}
  ]
}
```

| Field | Required | Meaning |
|---|---|---|
| `params.domain` | yes | the prospect's website, bare domain |
| `params.name` | yes | the trading name the sales agent is checking claims about; a supporting sentence must name it |
| `params.uk_register` | no, default off | `true` (or `"true"`, `"yes"`, `"1"`, `"on"`) adds the Companies House lookup (Open Government Licence) for UK businesses |
| `params.confirmed` / `rejected` | no | `"uk-register:<number>"` once someone has said which register entry is the prospect |
| `claims[]` | yes | `{id, text}` plus anything else you want echoed back (`section`, `origin`) |
| `pages[]` | no | pages you have already rendered, as for `company` |

Response, per claim (`result.claims[]`, in request order, ids echoed):

```json
{
  "id": "offer:1",
  "section": "Offer",
  "text": "Wahaca serves Mexican street food",
  "verdict": "self_reported",
  "note": "",
  "support": [
    {"source_type": "self_published",
     "uri": "https://www.wahaca.co.uk/about-us/",
     "quote": "In 2007, we opened the first Wahaca in Covent Garden, serving fresh, modern Mexican street food to a whole new crowd.",
     "support": 1.0, "visibility": "public", "...": "..."}
  ]
}
```

* `verdict` is one of the four above. With site-only sources a claim is at most
  `self_reported`: the prospect says it about itself, which for buyer fit is
  what you want to know. `corroborated` needs the register, and only for what a
  register can say (legal name, status).
* `support[].quote` is the verbatim sentence from the page; `support[].uri` is
  the page. Show both; never paraphrase the quote.
* `not_found` means not in the pages read (listed in `result.site.page_uris`).
  It is not proof the claim is false; with a 12-page cap it is often a page not
  reached. Treat it as "unverified", not "wrong".
* `result.answers[]` carries the three research questions, `offer`, `audience`
  and `contact`, each with its status. An `insufficient_evidence` answer is the
  system declining rather than guessing.
* `result.identity["uk-register"]` appears only with `uk_register`. A name
  match the prospect's own site does not confirm stays `pending_confirmation`
  and out of the evidence until someone confirms it (via `params.confirmed`).

`examples/buyer-fit.request.json` and `examples/buyer-fit.result.json` are a real,
unedited run against a UK restaurant group's public site (16 s, 13 pages):
three claims `self_reported` with quotes, three `not_found`, including one
deliberately false claim, and the register match held for confirmation.

What the sample also shows, honestly:

* "publishes a contact page" came back `not_found` although `/contact-us/` was
  read: corroboration needs one sentence that names the business *and* states the
  claim, and a contact page rarely says "Wahaca publishes a contact page". Phrase
  contact claims as what the page states, or read `result.site` (emails, phones,
  `page_uris`) instead.
* The `offer` and `audience` research questions were declined for a restaurant:
  their wording (products, services, trade buyers) did not match a menu site's
  vocabulary. The per-claim verdicts are the dependable output; the questions are
  context.
* On a site whose catalogue is a flip-book on a subdomain, the 12-page budget can
  be spent on pages that yield almost no text (a trial run on a foodservice
  wholesaler lost 9 of 12 that way; they are listed in `sources.skipped`). The
  crawler has no exclude option and the template cannot add one; supply rendered
  pages, or raise it as a code change.

## The one rule that must hold

Evidence from the press, reviews and user discussion is about a named company
from somebody else. It is shown **only to that company, after it has claimed its
page**. Every evidence item carries `visibility`, and `viewOf(claim, viewer)`
applies the rule: a public viewer never receives `claimant_only` evidence, and a
verdict that rested on it is downgraded to what the public evidence supports.
Render map lines through `viewOf`, never from `claim.support` directly.

## Wiring it in

```ts
import { mapToClaims, viewOf, edgeFor, claimFlowPrompts } from "./foundry/adapter";
import { researchOverHttp } from "./foundry/client";

const result = await researchOverHttp(
  { contract: "foundry.research/v1",
    params: { domain: company.domain, name: company.confirmedName,
              confirmed: company.confirmedRegisterKeys, rejected: company.rejectedRegisterKeys },
    claims: mapToClaims(map) },
  { baseUrl: process.env.FOUNDRY_URL!, token: process.env.FOUNDRY_API_TOKEN });

for (const claim of result.claims) {
  const { verdict, support } = viewOf(claim, viewerIsClaimant ? "claimant" : "public");
  // colour the line by edgeFor(verdict); list `support` as its evidence
}
const { confirmIdentity } = claimFlowPrompts(result); // "Is this you?" on the claim screen
```

`mapToClaims` is written against the structure of Requstory's public company
pages (bands of units, journey, findings). If the internal map type differs,
change that one function; the rest keys on claim ids.

## Handing over pages Requstory has already rendered

Requstory renders sites in a browser; the foundry fetches plain HTML. For a site
whose content is built in the browser, pass the rendered pages in the request so
both are checking the same text:

```ts
pages: rendered.map((p) => ({
  url: p.url,                         // must be on the company's site
  html: p.outerHTML,                  // document.documentElement.outerHTML
  rendered_at: p.renderedAt,          // shown with the evidence
})),
```

* **Send `html`, not `innerText`.** innerText leaves out collapsed menus, which is
  exactly where product names live; in the pilot, Cvent's rendered innerText had
  none of its five product lines and its outerHTML had all five.
* Up to 150 pages, 2 MB each, 64 MB per request. Supplied URLs are not fetched
  again and do not count against the foundry's own 25-page crawl.
* Evidence from a supplied page names it: "cvent.com (rendered by the caller on
  …)". Off-site pages are skipped and listed in `sources.skipped`.
* It only changes results for sites built in the browser. Cvent's menus are in
  its plain HTML, so its verdicts were the same with or without supplied pages;
  what fixed them was keeping navigation and footers (below).

Menus and footers are read on company sites. Product names found only in a menu
come back `label_only` ("appears only as a menu item"), which is the honest
verdict: the company lists it, and says nothing more about it.

## Running the service

```
docker compose -f docker-compose.foundry.yml up -d
```

or, without Docker, from a knowledge-foundry checkout:

```
pip install ".[research]"
FOUNDRY_API_TOKEN=... FOUNDRY_CONTACT_EMAIL=... foundry serve-research --host 0.0.0.0
# or one-off: foundry research examples/request.json --out result.json
```

| Variable | Needed | Why |
|---|---|---|
| `FOUNDRY_API_TOKEN` | to listen beyond localhost | the service refuses to start without one |
| `FOUNDRY_CONTACT_EMAIL` | for SEC EDGAR | SEC refuses automated clients without a contact address; without it US filings are skipped and reported as `not_run` |
| `FOUNDRY_VERIFY_PROVIDER`, `FOUNDRY_VERIFY_MODEL` | optional | adds a model yes/no check on each candidate corroboration (`openai_compatible`, `anthropic` or `ollama`, plus that provider's key). Keyless providers are refused. |

## Cost and limits, honestly

* ~40 s per company, almost all of it polite crawling (robots.txt respected, one
  request per second per host). No model is called unless you configure one.
* **Reviews are not covered.** Trustpilot, G2, Product Hunt and Reddit refuse
  automated access; the App Store disallows it. "What users say" is Hacker News only.
  Real coverage needs a licensed review-data feed.
* **Press is Bing News RSS**, whose terms permit personal, non-commercial use only.
  Fine for a pilot. Production needs a licensed news API; the collector is one
  entry in `templates/company/collectors.yaml`.
* Corroboration is strict by design: in the pilot, 3 of 3 corroborated lines
  held up on reading, and one genuine case was missed. A configured model can
  recover some of those misses.
* Answers to open questions ("what do users say") are extracted sentences, not
  prose. Identity questions are answered from register fields and are reliable.
