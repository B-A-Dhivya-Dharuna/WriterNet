from writernet.reader import split_spoken_words, detect_language

def test_words():
    assert split_spoken_words('Hello, world!')==['Hello,','world!']

def test_empty_words():
    assert split_spoken_words('  \n  ')==[]

def test_short_detection():
    assert detect_language('hi') is None
