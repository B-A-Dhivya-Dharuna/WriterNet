from writernet.metrics import wer, cer

def test_perfect():
    assert wer('a b c', 'a b c')['wer'] == 0

def test_counts():
    r = wer('the cat sat', 'the dog sat down')
    assert (r['S'], r['D'], r['I']) == (1, 0, 1) and abs(r['wer'] - 2 / 3) < 1e-9

def test_user_reported_bad_output_scores_badly():
    ref = 'Camera captured handwritten text may contain geometric distortions and variations in handwriting style making accurate text reading challenging.'
    bad = 'Commons convinced handwritten , best many contain over . distemptions and variations in handwriting style make lead forecasting challenging to'
    assert wer(ref, bad)['word_accuracy'] < 0.5

def test_cer_classic():
    assert abs(cer('kitten', 'sitting')['cer'] - 0.5) < 1e-9
