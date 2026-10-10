from bugtransfer.mutations import propose


def test_preserves_comments_strings_and_single_edit():
    source='int f(int x){/* x < 1 */ const char*s="x < 1"; return x < 1;}'
    mutations=propose(source)
    assert mutations
    for m in mutations:
        assert '/* x < 1 */' in m['source']
        assert '"x < 1"' in m['source']
        original=source.encode()
        assert m['source'].encode()==original[:m['start_byte']]+m['after'].encode()+original[m['end_byte']:]
        assert m['status']=='unverified_proposal'


def test_raw_string_untouched():
    source='int main(){const char*s=R"tag(x < 1 && y == 2)tag";return 0;}'
    for m in propose(source):assert 'R"tag(x < 1 && y == 2)tag"' in m['source']


def test_deterministic_no_parse_error():
    assert propose('int f(int x){return x<=2;}')==propose('int f(int x){return x<=2;}')
    assert propose('int main( {')==[]
