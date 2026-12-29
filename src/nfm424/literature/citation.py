"""Resolve cached reference lists, normalize keys, then count unique references per paper."""

import re
from pathlib import Path

import pandas as pd

from nfm424.io import read_json, read_table


def short(x: str) -> str:
    """Return the terminal OpenAlex identifier."""
    return x.rsplit("/", 1)[-1]


def norm(d: str | None) -> str | None:
    """Normalize DOI case and remove resolver prefixes."""
    return (
        re.sub(r"^https?://(dx\.)?doi\.org/", "", d.strip().lower())
        if isinstance(d, str) and d
        else None
    )


def references(
    root: Path, materials: pd.DataFrame, index: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resolve Na paper references using Crossref first and OpenAlex as fallback."""
    raw = root / "citations"
    oa_of = index.set_index("id")["openalex_id"]
    na = materials[materials["alkali"] == "Na"]

    def el(s):
        return {t.strip() for t in str(s).split("+") if t.strip() and t.strip() != "-"}

    papers = (
        na.groupby("id")
        .agg(
            doi=("doi", "first"),
            dopants=("dopant", lambda s: " + ".join(sorted(set().union(*map(el, s))))),
        )
        .reset_index()
    )
    papers["doped"] = papers["dopants"] != ""
    papers["openalex_id"] = papers["id"].map(
        lambda i: oa_of.get(i) if isinstance(oa_of.get(i), str) else None
    )
    doped_works = read_json(raw / "doped_works.json")
    merged = read_json(raw / "merged_ids.json")
    works = read_json(raw / "additional_works.json")
    by_oa = {short(w["id"]): w for w in doped_works}
    by_doi = {norm(w.get("doi")): w for w in doped_works if norm(w.get("doi"))}

    def work_of(p):
        if not p["doped"]:
            return works.get(p["id"])
        o = p["openalex_id"]
        if o:
            o = merged.get(o, o)
            if o in by_oa:
                return by_oa[o]
        return by_doi.get(norm(p["doi"]))

    doped_refs = read_json(raw / "crossref.json")
    cr = read_json(raw / "additional_crossref.json")
    cr_all = {**doped_refs, **cr}
    rows = []
    for _, p in papers.iterrows():
        c = cr_all.get(p["doi"], {}) if isinstance(p["doi"], str) else {}
        crefs = c.get("reference", []) or []
        for k, x in enumerate(crefs):
            rows.append(
                dict(
                    na_id=p["id"],
                    src="crossref",
                    k=k,
                    cited_doi=norm(x.get("DOI")),
                    text=" | ".join(
                        str(x[f])
                        for f in (
                            "author",
                            "article-title",
                            "journal-title",
                            "year",
                            "unstructured",
                        )
                        if x.get(f)
                    ),
                )
            )
        if not crefs:
            w = work_of(p) or {}
            for k, o in enumerate(w.get("referenced_works") or []):
                rows.append(dict(na_id=p["id"], src="openalex", k=k, cited_oa=short(o)))
    refs = pd.DataFrame(rows, columns=["na_id", "src", "k", "cited_doi", "text", "cited_oa"])
    papers["refs_source"] = papers["id"].map(refs.groupby("na_id")["src"].first())
    papers["openalex_resolved"] = papers.apply(
        lambda p: short(work_of(p)["id"]) if work_of(p) else None, axis=1
    )
    cw = read_json(raw / "cited_works.json")
    t_doi = {norm(w.get("doi")): w.get("title") for w in cw if norm(w.get("doi"))}
    t_oa = {short(w["id"]): (norm(w.get("doi")), w.get("title")) for w in cw}
    extra = read_json(raw / "titles_by_doi.json")
    extra2 = read_json(raw / "additional_titles.json")
    t_doi_all = {
        **extra,
        **{k: v for k, v in extra2.get("doi", {}).items() if v},
        **{k: v for k, v in t_doi.items() if v},
    }
    t_oa_all = {**{k: tuple(v) for k, v in extra2.get("oa", {}).items()}, **t_oa}
    keys, texts = ([], [])
    for _, r in refs.iterrows():
        if r["src"] == "openalex":
            d, t = t_oa_all.get(r["cited_oa"], (None, None))
            k = f"doi:{d}" if d else f"oa:{r['cited_oa']}"
            txt = t if t else t_doi_all.get(d) if d else None
        elif isinstance(r["cited_doi"], str):
            k = f"doi:{r['cited_doi']}"
            txt = t_doi_all.get(r["cited_doi"])
        else:
            k, txt = (None, None)
        text = r["text"] if isinstance(r.get("text"), str) else ""
        if k is None:
            k = "txt:" + re.sub("\\W+", " ", text.lower())[:120]
        keys.append(k)
        texts.append(txt if txt else text)
    refs["key"], refs["title_or_text"] = (keys, texts)
    return papers, refs


def summarize(
    root: Path, materials: pd.DataFrame, index: pd.DataFrame, minimum: int
) -> tuple[dict, pd.DataFrame]:
    """Count unique references within each paper and identify lithium citations.

    Percentages use papers with nonempty lists as the denominator.
    """
    papers, refs = references(root, materials, index)
    labels = read_table(root / "citations/labels.csv", na_values=[])
    categories = labels.set_index("key", verify_integrity=True)["cat"]
    pairs = refs.drop_duplicates(["na_id", "key"]).copy()
    pairs["cat"] = pairs.key.map(categories)
    if pairs.cat.isna().any() or pairs.cat.eq("").any():
        path = root / "citations/labels.csv"
        raise ValueError(f"Unlabelled reference keys in {path}. See docs/data_format.md")
    pairs["layered"] = pairs.cat.isin(["LL", "LLD"])
    counts = pairs.groupby("na_id").agg(refs=("key", "size"), li_layered=("layered", "sum"))
    papers = papers.join(counts, on="id")
    present = papers.refs.notna()
    nref = int(present.sum())
    nli = int((papers.li_layered >= minimum).sum())
    unknown = pairs.cat == "UN"
    result = dict(
        c_papers=len(papers),
        c_refs=nref,
        c_norefs=len(papers) - nref,
        c_li=nli,
        c_li_pct=100 * nli / nref if nref else None,
        citation_min=minimum,
        na_doped_papers=int(papers.doped.sum()),
        c_cit=len(pairs),
        c_uniq=pairs.key.nunique(),
        c_un=pairs.loc[unknown, "key"].nunique(),
        c_un_pct=100 * unknown.mean() if len(pairs) else None,
        c_nondop=int((~papers.doped).sum()),
        c_norefs_dop=int((~present & papers.doped).sum()),
        c_norefs_non=int((~present & ~papers.doped).sum()),
    )
    return result, papers
