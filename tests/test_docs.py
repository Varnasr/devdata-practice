"""The published pages must describe the data the generators write.

Until 24 December 2026, 34 of the 63 chart recipes in docs/charts.html raised an
error for anyone who ran them, because they named columns no generator produces.
Nothing compared the pages with the data.
"""
import html
import re
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import seaborn as sns

from conftest import ROOT, build
from generate import GENERATORS

README = (ROOT / "README.md").read_text(encoding="utf-8")
INDEX = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
CHARTS = (ROOT / "docs" / "charts.html").read_text(encoding="utf-8")

# The heading each dataset carries in docs/index.html.
TITLES = {
    "household_survey": "Household Survey",
    "rct_experiment": "RCT Experiment",
    "panel_data": "Panel Data",
    "agriculture": "Agricultural Survey",
    "health_nutrition": "Health & Nutrition",
    "education": "Education Outcomes",
    "labor_market": "Labor Market",
    "microfinance": "Microfinance",
    "targeting": "Program Targeting",
    "trade_markets": "Trade & Market Prices",
    "gender_programme": "Gender Programme",
    "girls_education": "Girls' Education",
    "climate_resilience": "Climate & Resilience",
    "agri_value_chain": "Agriculture & Value Chain",
    "animal_welfare": "Animal Welfare",
    "public_health": "Public Health",
    "livelihoods": "Livelihoods",
    "advocacy_rights": "Advocacy & Rights",
    "wash": "WASH",
    "humanitarian": "Humanitarian Response",
    "social_protection": "Social Protection",
    "governance": "Governance & Accountability",
    "behaviour_change": "Behaviour Change (KAP)",
    "cost_effectiveness": "Cost-Effectiveness Analysis",
    "decent_work": "Decent Work (ILO)",
    "care_economy": "Care Economy & Time Use",
    "intersectionality": "Intersectional Inequality",
    "environmental_justice": "Environmental Justice",
    "community_development": "Community Development",
    "digital_access": "Digital Access & Literacy",
    "social_emotional_learning": "Social-Emotional Learning",
    "ngo_finance": "NGO Programme Finance",
    "aid_effectiveness": "Aid Effectiveness (ODA)",
    "media_development": "Media & Information Ecosystems",
    "irt_assessment": "IRT Psychometric Assessment",
    "field_survey_quality": "Field Survey Quality (Paradata)",
}

# Columns where -1 stands for "not asked" or "not applicable".
NOT_APPLICABLE = {
    "livelihoods": {"youth_employed", "youth_neet", "youth_in_training"},
    "public_health": {"malaria_rdt_positive", "hypertension_diagnosed", "diabetes_diagnosed"},
    "wash": {
        "pit_emptied_safely", "child_diarrhea_2wk", "school_has_water_point",
        "school_has_toilets", "school_separate_toilets_girls", "school_has_handwashing",
        "school_has_mhm_facility", "school_pupil_toilet_ratio",
    },
}


def _recipes():
    out = []
    pattern = r"dataset:\s*'(\w+)',\s*title:\s*(['\"])(.*?)\2.*?vars:\s*\[(.*?)\].*?code:\s*`(.*?)`"
    for m in re.finditer(pattern, CHARTS, re.S):
        code = m[5].replace("\\`", "`").replace("\\\\", "\\")
        out.append((m[1], m[3], re.findall(r"['\"]([^'\"]+)['\"]", m[4]), code))
    return out


RECIPES = _recipes()


def test_every_recipe_was_read():
    assert len(RECIPES) == CHARTS.count("{dataset:'") > 0
    assert {r[0] for r in RECIPES} <= set(GENERATORS)


@pytest.mark.parametrize("name,title,variables,code", RECIPES,
                         ids=[f"{r[0]}-{i}" for i, r in enumerate(RECIPES)])
def test_recipe_runs_on_the_real_columns(name, title, variables, code, monkeypatch):
    df = build(name)
    unknown = [v for v in variables if v not in df.columns]
    assert not unknown, f"{title}: no such column {unknown}"
    for column in NOT_APPLICABLE.get(name, set()) & set(re.findall(r"\w+", code)):
        assert re.search(r">= *0", code), (
            f"{title}: {column} holds -1 for not applicable and is not filtered")
    asked = []

    def read_csv(path, *args, **kwargs):
        asked.append(path)
        return build(re.fullmatch(r"output/(\w+)\.csv", str(path))[1]).copy()

    monkeypatch.setattr(pd, "read_csv", read_csv)
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    plt.close("all")
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        exec(compile(code, title, "exec"), {"pd": pd, "np": np, "plt": plt, "sns": sns})
    assert asked, f"{title}: reads no data"
    assert any(ax.has_data() for ax in plt.gcf().axes), f"{title}: drew nothing"
    plt.close("all")


def test_readme_names_every_generator_once():
    table = README.split("## Available Generators")[1].split("## Dataset Design")[0]
    assert sorted(re.findall(r"`(\w+)`", table)) == sorted(GENERATORS)


def test_stated_number_of_generators():
    n = len(GENERATORS)
    stated = re.findall(r"(\d+) (?:generators|datasets)\b", README + INDEX)
    stated += re.findall(r"Available Generators \((\d+)\)", README)
    assert stated and all(int(s) == n for s in stated), f"registry has {n}, pages say {stated}"


def test_stated_requirements_match_the_pins():
    pins = re.findall(r"^\w+==[\d.]+$", (ROOT / "requirements.txt").read_text(), re.M)
    block = README.split("## Requirements")[1].split("```")[1].split()
    assert block == pins


def test_every_generator_has_a_card_and_an_entry():
    assert set(TITLES) == set(GENERATORS)
    cards = [html.unescape(t) for t in re.findall(r'<div class="dataset-card-inner">\s*<h3>(.*?)</h3>', INDEX)]
    assert sorted(cards) == sorted(TITLES.values())


@pytest.mark.parametrize("name", sorted(TITLES))
def test_every_entry_opens_its_record(name):
    """The entry carries its command, columns and exercise, and its charts link resolves."""
    entry = INDEX.split(f'id="{name}"')[1].split("</article>")[0]
    assert html.escape(TITLES[name], quote=False) in entry
    assert f"python generate.py {name}</code>" in entry
    assert "<h4>Structure</h4>" in entry and "<h4>Exercise: " in entry
    n = sum(r[0] == name for r in RECIPES)
    assert re.search(rf'href="charts.html#{name}">{n} chart recipe', entry)


def test_filter_counts_match_the_entries():
    for group, value, n in re.findall(r'data-group="(\w+)" data-value="(\w+)"[^>]*><span>.*?</span><b>(\d+)</b>', INDEX):
        assert len(re.findall(rf'<article [^>]*data-{group}="{value}"', INDEX)) == int(n), (group, value)


@pytest.mark.parametrize("name", sorted(TITLES))
def test_card_states_the_real_column_count(name):
    m = re.search(rf"<h3>{re.escape(html.escape(TITLES[name], quote=False))}</h3>\s*"
                  r'<div class="dataset-meta">.*?(\d+) cols', INDEX)
    assert m, f"no column count on the card for {name}"
    assert int(m[1]) == build(name).shape[1]


def test_documented_columns_exist():
    every = {c for n in GENERATORS for c in build(n).columns}
    docs = INDEX.split('id="datasets"')[1].split('id="getting-started"')[0]
    # `school_` is a prefix, and generator names are not columns.
    named = set(re.findall(r"<code>([a-z]\w*[a-z0-9])</code>", docs)) - set(GENERATORS)
    assert named and not (named - every), sorted(named - every)


def test_not_applicable_codes_are_documented():
    for name in GENERATORS:
        df = build(name).select_dtypes("number")
        binary_with_code = {c for c in df if (df[c] == -1).any() and df[c].dropna().ge(-1).all()
                            and not ((df[c] < 0) & (df[c] > -1)).any()}
        assert binary_with_code == NOT_APPLICABLE.get(name, set()), name


@pytest.mark.parametrize("name,column", [
    ("household_survey", "monthly_pce_usd"), ("targeting", "true_monthly_pce_usd"),
])
def test_mnar_columns_lose_their_high_values(name, column):
    """Richer households are the ones who skip the question, at the stated rate."""
    from generators.utils import inject_missing
    values = pd.DataFrame({column: np.exp(np.random.default_rng(1).normal(4, 1, 40_000))})
    out = inject_missing(values, [column], [0.10], np.random.default_rng(2), "MNAR")
    missing = out[column].isna()
    assert abs(missing.mean() - 0.10) < 0.01
    top = values[column] > values[column].median()
    assert missing[top].mean() > 2 * missing[~top].mean()
