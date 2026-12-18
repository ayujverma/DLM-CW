from dlmcw.quality import repeated_words


def test_counts_garbling_seen_in_watermarked_answers():
    assert repeated_words("She eats **3 eggs** every morning every morning") == 1
    assert repeated_words("TotalTotal distance") == 1
    assert repeated_words("Distance each sprint sprint**: sprint sprint 600") == 3
    assert repeated_words("Number Number of sprints") == 1


def test_ignores_numbers_symbols_and_normal_text():
    assert repeated_words("She earns 80,000 + 80,000 = 160,000 dollars, so \\boxed{160000}.") == 0
    assert repeated_words("= = = 0 0 0 ** **") == 0
    assert repeated_words("def f(x):\n    x = x + 1\n    return x if x else -x") == 0
    assert repeated_words("Janet's ducks lay 16 eggs per day. She eats three for breakfast.") == 0
