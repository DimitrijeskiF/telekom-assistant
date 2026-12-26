from telekom_ingestion.parse.model import Section
from telekom_ingestion.parse.sections import count_tables, split_sections


def test_heading_path_follows_the_levels() -> None:
    text = "# Max\n\nintro\n\n## Roaming\n\nr\n\n### EU\n\ne\n\n## Price\n\np"
    assert split_sections(text, "Max") == (
        Section(("Max",), "intro"),
        Section(("Max", "Roaming"), "r"),
        Section(("Max", "Roaming", "EU"), "e"),
        Section(("Max", "Price"), "p"),
    )


def test_text_without_a_title_heading_uses_the_manifest_title() -> None:
    assert split_sections("intro\n\n## Roaming\n\nr", "Max") == (
        Section(("Max",), "intro"),
        Section(("Max", "Roaming"), "r"),
    )


def test_heading_without_text_is_kept_only_if_it_has_no_subheading() -> None:
    assert split_sections("# Max\n\n## A\n\n### B\n\nb\n\n## C", "Max") == (
        Section(("Max", "A", "B"), "b"),
        Section(("Max", "C"), ""),
    )


def test_hash_sign_in_a_code_block_is_not_a_heading() -> None:
    text = "# Max\n\n```\n# comment\n```"
    assert split_sections(text, "Max") == (Section(("Max",), "```\n# comment\n```"),)


def test_table_stays_in_its_section() -> None:
    table = "| a | b |\n| --- | --- |\n| 1 | 2 |"
    text = f"# Max\n\n## Price\n\n{table}\n\nafter"
    assert split_sections(text, "Max") == (Section(("Max", "Price"), f"{table}\n\nafter"),)
    assert count_tables(text) == 1
