# Template: buyer fit, from the buyer's own website

`foundry instantiate buyer-fit --param domain=... --param name=...` renders this
into `companies/bf-<domain>/` (gitignored, like `company`). It exists for one
job: a sales agent has drafted claims about a prospective buyer ("sells
wholesale to cafés", "has a trade account page") and wants each one checked
against what the buyer itself publishes.

Most callers never instantiate it by hand: they send a `foundry.research/v1`
request with `"template": "buyer-fit"` and the claims to check (see
`integrations/requstory/dropin/README.md`).

| File               | What it is                                                     |
|--------------------|----------------------------------------------------------------|
| `manifest.yaml`    | Jinja: the knowledge area, scoped to one buyer's own site      |
| `collectors.yaml`  | Jinja: the `site` collector, plus `uk-register` when asked for |
| `research.yaml`    | Jinja: the questions every buyer is asked (offer, audience, contact) |
| `evaluation/core.yaml` | Jinja: properties every buyer-fit area must show          |
| `prompts/system.md` | Instructions to a model, when one is used                     |

How it differs from `company`:

* **Site only.** One collector, `site`, capped at 12 pages, preferring
  commercial pages: products, services, menu, catalogue, customers, about,
  contact, wholesale, trade. Menus and footers are kept.
* **No news, forum, review or restricted-licence feed**, and none may be added:
  no Bing News RSS (personal, non-commercial use only), no Hacker News, Reddit or
  review sites. `tests/test_buyer_fit_template.py` fails if one appears.
  Consequently every piece of evidence is `public` and no verdict is ever
  `corroborated` by press; at most `self_reported`, or corroborated by the
  register.
* **UK register, opt-in.** Pass `uk_register=true` (CLI: `--param uk_register=true`;
  request: `"params": {"uk_register": true}`) to look the business up at
  Companies House (Open Government Licence). Off by default. GLEIF and SEC EDGAR
  are not included.
* **Three research questions**: `offer`, `audience`, `contact`.
