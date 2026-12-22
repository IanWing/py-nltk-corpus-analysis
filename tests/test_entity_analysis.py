from analyses import entity_analysis

def test_top_person_names_returns_a_list(sample_corpus):
    result = entity_analysis.top_person_names(sample_corpus, top_n=5)
    assert isinstance(result, list)
    assert len(result) <= 5


def test_sentences_mentioning_handles_missing_name(sample_corpus):
    result = entity_analysis.sentences_mentioning(["MissingNamelallero"], sample_corpus.sentences)
    assert result["MissingNamelallero"]["all"] == []
    assert result["MissingNamelallero"]["shortest"] is None
    assert result["MissingNamelallero"]["longest"] is None


def test_sentences_mentioning_handles_single_match(sample_corpus):
    first_token = sample_corpus.tokens[0]
    result = entity_analysis.sentences_mentioning([first_token], sample_corpus.sentences[:1])
    if result[first_token]["all"]:
        assert result[first_token]["shortest"] == result[first_token]["longest"]


def test_extract_dates_finds_known_formats():
    assert entity_analysis._extract_dates("It was March 5, 2024.")
    assert entity_analysis._extract_dates("See you on Monday.")
    assert entity_analysis._extract_dates("Due 03/05/2024")


def test_extract_dates_empty_on_dateless_text():
    text = "Alice was beginning to get very tired of sitting by her sister on the bank."
    dates = entity_analysis._extract_dates(text)
    assert dates == []


def test_most_probable_sentence_prefers_common_words():
    from collections import Counter

    sentences = [
        "the the the the the the the the",
        "xylophone quixotic zephyr umbrella",
    ]
    token_frequencies = Counter({"the": 100, "xylophone": 1, "quixotic": 1, "zephyr": 1, "umbrella": 1})
    total_tokens = 104

    result = entity_analysis._most_probable_sentence(sentences, token_frequencies, total_tokens)
    assert result == sentences[0]


def test_sentences_mentioning_matches_whole_words_only():
    sentences = ["Ann went home.", "The Announcement was late."]
    result = entity_analysis.sentences_mentioning(["Ann"], sentences)
    assert result["Ann"]["all"] == ["Ann went home."]


def test_analyze_entity_returns_expected_keys(alice_corpus):
    names = entity_analysis.top_person_names(alice_corpus, top_n=3)
    assert names
    name = names[0]
    sentence_map = entity_analysis.sentences_mentioning([name], alice_corpus.sentences)
    result = entity_analysis.analyze_entity(name, sentence_map[name]["all"], alice_corpus)
    expected_keys = {
        "related_people", "related_locations", "top_verbs",
        "top_nouns", "dates", "most_probable_sentence",
    }
    assert set(result.keys()) == expected_keys


def test_analyze_returns_dict_keyed_by_name(alice_corpus):
    result = entity_analysis.analyze(alice_corpus, top_n=3)
    assert result
    for name, entry in result.items():
        assert isinstance(name, str)
        assert "shortest_sentence" in entry
        assert "longest_sentence" in entry


def test_analyze_excludes_entity_from_its_own_relations(alice_corpus):
    result = entity_analysis.analyze(alice_corpus, top_n=3)
    for name, entry in result.items():
        assert name not in [person for person, _ in entry["related_people"]]
        assert name not in [location for location, _ in entry["related_locations"]]