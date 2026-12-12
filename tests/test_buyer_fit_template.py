"""The buyer-fit template: site only, and nothing licensed for non-commercial use.

A sales agent's buyer-fit checks are commercial use. The `company` template
carries a Bing News RSS feed (personal, non-commercial use only) and a forum
collector; neither may reach this template, by copy-paste or otherwise. These
tests read every file of the template, rendered both ways, and the shipped
example result, so a restricted feed cannot arrive unnoticed.
"""

from __future__ import annotations

import json
import re

import pytest
import yaml

from foundry import instantiate as inst, paths
from foundry.evaluation.dataset import load_suite
from foundry.manifest import Manifest

TEMPLATE = paths.repo_root() / "templates" / "buyer-fit"
EXAMPLES = paths.repo_root() / "integrations" / "requstory" / "dropin" / "examples"

# Hosts and phrases that mark a news, forum, review or restricted-licence feed.
FORBIDDEN = re.compile(
    r"bing\.com|news\.google|newsapi|gdeltproject|reddit|ycombinator|hn\.algolia|"
    r"trustpilot|g2\.com|producthunt|glassdoor|twitter\.com|x\.com/|facebook\.com|"
    r"non-commercial|noncommercial|personal use", re.I)
ALLOWED_KINDS = {"site", "register"}
ALLOWED_SOURCE_TYPES = {"self_published", "official_record"}


def _render(tmp_path, monkeypatch, **extra):
    monkeypatch.setattr(inst, "repo_root", lambda: tmp_path)
    monkeypatch.delenv("FOUNDRY_INSTANCES", raising=False)
    if not (tmp_path / "templates").exists():
        (tmp_path / "templates").symlink_to(paths.repo_root() / "templates")
    return inst.instantiate("buyer-fit", {"domain": "Example.co.uk", "name": "Example", **extra},
                            force=True)


def _collectors(target):
    return yaml.safe_load((target / "collectors.yaml").read_text(encoding="utf-8"))["collectors"]


def test_the_template_is_yaml_and_markdown_only():
    files = [p for p in TEMPLATE.rglob("*") if p.is_file()]
    assert files
    assert {p.suffix for p in files} <= {".yaml", ".md"}


def test_the_buyer_fit_template_renders_a_valid_knowledge_area(tmp_path, monkeypatch):
    target = _render(tmp_path, monkeypatch)
    assert target.name == "bf-example-co-uk"
    assert target.parent.name == "companies"  # gitignored, like every company instance
    manifest = Manifest.load(target)
    manifest.validate()
    assert manifest.governance.known_limitations
    assert all("Example" in topic for topic in manifest.scope.out_of_scope[:4])
    suite = load_suite(target / "evaluation" / "core.yaml")
    assert any(q.should_abstain for q in suite.questions)
    bank = yaml.safe_load((target / "research.yaml").read_text(encoding="utf-8"))["questions"]
    assert [q["id"] for q in bank] == ["offer", "audience", "contact"]
    assert all("Example" in q["question"] for q in bank)
    with pytest.raises(Exception):
        inst.instantiate("buyer-fit", {"domain": "example.co.uk"})  # name missing


def test_the_site_is_the_only_collector_by_default(tmp_path, monkeypatch):
    collectors = _collectors(_render(tmp_path, monkeypatch))
    assert [c["id"] for c in collectors] == ["site"]
    site = collectors[0]
    assert site["max_pages"] <= 12
    wanted = {"products", "services", "menu", "catalogue", "customers", "about", "contact",
              "wholesale", "trade"}
    assert wanted <= set(site["prefer"])


@pytest.mark.parametrize("value, expected", [
    ("true", True), (True, True), ("yes", True), ("1", True), ("on", True),
    ("false", False), (False, False), ("no", False), ("", False),
])
def test_the_uk_register_is_opt_in(tmp_path, monkeypatch, value, expected):
    ids = [c["id"] for c in _collectors(_render(tmp_path, monkeypatch, uk_register=value))]
    assert ids == (["site", "uk-register"] if expected else ["site"])


@pytest.mark.parametrize("extra", [{}, {"uk_register": "true"}])
def test_no_news_forum_or_restricted_licence_feed(tmp_path, monkeypatch, extra):
    target = _render(tmp_path, monkeypatch, **extra)
    for cfg in _collectors(target):
        assert cfg["kind"] in ALLOWED_KINDS, f"{cfg['id']} is a {cfg['kind']} collector"
        assert cfg["source_type"] in ALLOWED_SOURCE_TYPES, cfg["id"]
        values = " ".join(str(v) for v in cfg.values())
        assert not FORBIDDEN.search(values), f"{cfg['id']}: {FORBIDDEN.search(values).group(0)}"


def test_no_restricted_feed_is_named_anywhere_in_the_template_config():
    """Comments may explain what is excluded; configuration may not include it."""
    for path in TEMPLATE.rglob("*.yaml"):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            config = line.split("#", 1)[0]
            assert not FORBIDDEN.search(config), f"{path.name}:{number}: {line.strip()}"


def test_the_shipped_buyer_fit_example_is_site_and_register_only():
    request = json.loads((EXAMPLES / "buyer-fit.request.json").read_text(encoding="utf-8"))
    result = json.loads((EXAMPLES / "buyer-fit.result.json").read_text(encoding="utf-8"))
    assert request["template"] == "buyer-fit"
    assert request["contract"] == result["contract"] == "foundry.research/v1"
    assert set(result["sources"]["counts"]) <= ALLOWED_SOURCE_TYPES
    for licence in result["sources"]["licences"]:
        assert not FORBIDDEN.search(licence), licence
    assert [c["id"] for c in result["claims"]] == [c["id"] for c in request["claims"]]
    for claim in result["claims"]:
        assert claim["verdict"] in {"corroborated", "self_reported", "label_only", "not_found"}
        for item in claim["support"]:
            assert item["visibility"] == "public"
            assert item["quote"] and item["uri"].startswith("https://")


@pytest.mark.parametrize("kind", ["request", "result"])
def test_the_buyer_fit_examples_satisfy_the_published_schemas(kind):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((EXAMPLES.parent / "schema" / f"{kind}.v1.json").read_text(encoding="utf-8"))
    example = json.loads((EXAMPLES / f"buyer-fit.{kind}.json").read_text(encoding="utf-8"))
    jsonschema.validate(example, schema)
