use super::*;

#[test]
fn test_38() {
    for (rst, n) in [
        ("1211".to_string(), 4),
        ("1".to_string(), 1),
        ("111221".to_string(), 5),
    ] {
        assert_eq!(Sol38::count_and_say(n), rst);
    }
}

#[test]
fn test_65() {
    for f in [Sol65::is_number, Sol65::is_number_enum] {
        for (rst, s) in [
            (true, "0".to_string()),
            (false, "e".to_string()),
            (false, ".".to_string()),
            (true, "2e0".to_string()),
        ] {
            assert_eq!(f(s), rst);
        }
    }
}

#[test]
fn test_165() {
    for (rst, version1, version2) in [
        (-1, "1.2", "1.10"),
        (0, "1.01", "1.001"),
        (0, "1.0", "1.0.0.0"),
    ] {
        println!("* {version1:?} {version2:?}");
        assert_eq!(
            Sol165::compare_version(version1.to_string(), version2.to_string()),
            rst
        );
        println!(":: {rst:?}");
    }
}

#[test]
fn test_466() {
    for (rst, s1, n1, s2, n2) in [
        (2, "abc".to_string(), 4, "ab".to_string(), 2),
        (1, "acb".to_string(), 1, "acb".to_string(), 1),
        (12, "aaa".to_string(), 20, "aaaaa".to_string(), 1),
    ] {
        println!("* {s1}:{n1} {s2}:{n2}");
        assert_eq!(Sol466::get_max_repetitions(s1, n1, s2, n2), rst);
    }
}

#[test]
fn test_796() {
    for (rst, s, goal) in [
        (true, "abcde".to_string(), "cdeab".to_string()),
        (false, "abcde".to_string(), "abced".to_string()),
    ] {
        println!("* {s:?} {goal:?}");
        assert_eq!(Sol796::rotate_string(s, goal), rst);
        println!(":: {rst:?}");
    }
}

#[test]
fn test_804() {
    macro_rules! s {
        ($s:expr) => {
            $s.to_string()
        };
    }

    for (rst, words) in [
        (2, vec![s!("gin"), s!("zen"), s!("gig"), s!("msg")]),
        (1, vec!["a".to_string()]),
    ] {
        println!("* {words:?}");
        assert_eq!(Sol804::unique_morse_representations(words), rst);
        println!(":: {rst:?}");
    }
}

#[test]
fn test_917() {
    assert_eq!(
        Sol917::reverse_only_letters("a-bC-dEf-ghIj".to_string()),
        "j-Ih-gfE-dCba".to_string()
    );
}

#[test]
fn test_966() {
    for (rst, wordlist, queries) in [
        (
            vec![
                "kite", "KiTe", "KiTe", "Hare", "hare", "", "", "KiTe", "", "KiTe",
            ],
            vec!["KiTe", "kite", "hare", "Hare"],
            vec![
                "kite", "Kite", "KiTe", "Hare", "HARE", "Hear", "hear", "keti", "keet", "keto",
            ],
        ),
        (vec!["Zuo"], vec!["zeo", "Zuo"], vec!["zuo"]), // 50/55
    ] {
        println!("* {wordlist:?} {queries:?}");
        assert_eq!(
            Sol966::spellchecker(
                wordlist
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect::<Vec<_>>(),
                queries
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect::<Vec<_>>()
            ),
            rst
        );
        println!(":: {rst:?}");
    }
}

#[test]
fn test_1061() {
    macro_rules! s {
        ($s:expr) => {
            $s.to_string()
        };
    }

    for (rst, s1, s2, base_str) in [
        (s!("makkek"), s!("parker"), s!("morris"), s!("parser")),
        (s!("hdld"), s!("hello"), s!("world"), s!("hold")),
        (
            s!("aauaaaaada"),
            s!("leetcode"),
            s!("programs"),
            s!("sourcecode"),
        ),
    ] {
        println!("* {s1} ~ {s2}");
        assert_eq!(Sol1061::smallest_equivalent_string(s1, s2, base_str), rst);
        println!(":: {rst}");
    }
}

#[test]
fn test_1078() {
    for (rst, text, first, second) in [
        (
            vec!["girl", "student"],
            "alice is a good girl she is a good student",
            "a",
            "good",
        ),
        (vec!["we", "rock"], "we will we will rock you", "we", "will"),
    ] {
        println!("* {text:?} {first:?} {second:?}");
        assert_eq!(
            Sol1078::find_ocurrences(text.to_string(), first.to_string(), second.to_string()),
            rst
        );
        println!(":: {rst:?}");
    }
}

#[test]
fn test_1154() {
    assert_eq!(Sol1154::day_of_year("2019-01-09".to_string()), 9);
    assert_eq!(Sol1154::day_of_year("2019-02-10".to_string()), 41);
}

#[test]
fn test_1163() {
    for (rst, s) in [
        ("bab".to_string(), "abab".to_string()),
        ("tcode".to_string(), "leetcode".to_string()),
    ] {
        println!("* {s}");
        assert_eq!(Sol1163::last_substring(s), rst);
        println!(":: {rst}");
    }
}

#[test]
fn test_1392() {
    for (rst, s) in [("l", "level"), ("abab", "ababab"), ("aa", "aaa")] {
        println!("* {s}");
        assert_eq!(Sol1392::longest_prefix(s.to_string()), rst);
        println!(":: {rst}");
    }
}

#[test]
fn test_1513() {
    for (rst, s) in [(9, "0110111"), (2, "101"), (21, "111111")] {
        println!("* {s:?}");
        assert_eq!(Sol1513::num_sub(s.to_string()), rst);
        println!(":: {rst:?}");
    }
}

#[test]
fn test_1844() {
    for (rst, s) in [("abcdef", "a1c1e1"), ("abbdcfdhe", "a1b2c3d4e")] {
        println!("* {s}");
        assert_eq!(Sol1844::replace_digits(s.to_string()), rst);
        println!(":: {rst:?}");
    }
}

#[test]
fn test_1876() {
    for (rst, s) in [(1, "xyzzaz"), (4, "aababcabc")] {
        println!("* {s:?}");
        assert_eq!(Sol1876::count_good_substrings(s.to_string()), rst);
        println!(":: {rst:?}");
    }
}

#[test]
fn test_1957() {
    for (rst, s) in [("aabaa", "aaabaaaa"), ("aab", "aab")] {
        println!("* {s:?}");
        assert_eq!(Sol1957::make_fancy_string(s.to_string()), rst.to_string());
        println!(":: {rst:?}");
    }
}

#[test]
fn test_1961() {
    for (rst, s, words) in [
        (
            true,
            "iloveleetcode",
            vec!["i", "love", "leetcode", "apples"],
        ),
        (
            false,
            "iloveleetcode",
            vec!["apples", "i", "love", "leetcode"],
        ),
    ] {
        println!("* {s} {words:?}");
        assert_eq!(
            Sol1961::is_prefix_string(s.to_string(), words.iter().map(|w| w.to_string()).collect()),
            rst
        );
        println!(":: {rst:?}");
    }
}

#[test]
fn test_2138() {
    macro_rules! s {
        ($s:expr) => {
            $s.to_string()
        };
    }

    for (rst, s, k, fill) in [
        (
            vec![s!("abc"), s!("def"), s!("ghi")],
            "abcdefghi".to_string(),
            3,
            'x',
        ),
        (
            vec![s!("abc"), s!("def"), s!("ghi"), s!("jxx")],
            "abcdefghij".to_string(),
            3,
            'x',
        ),
    ] {
        println!("* {s:?} {k} {fill:?}");
        assert_eq!(Sol2138::divide_string(s, k, fill), rst);
        println!(":: {rst:?}");
    }

    println!("---");
    let chrs: Vec<_> = "abcdefghij".to_string().chars().collect();
    println!("-> {} :: {chrs:?}", std::any::type_name_of_val(&chrs));

    let chks: Vec<_> = chrs.chunks(3).collect();
    println!("-> {} :: {chks:?}", std::any::type_name_of_val(&chks));

    let divs: Vec<_> = chks
        .iter()
        .map(|chk| chk.iter().collect::<String>())
        .collect();
    println!("-> {} :: {divs:?}", std::any::type_name_of_val(&divs));
    println!("---");
}

#[bench]
fn bench_2138(b: &mut test::Bencher) {
    b.iter(|| test::black_box(Sol2138::divide_string("abcdefghij".to_string(), 3, 'x')));
}

#[bench]
fn bench_2138_rusty(b: &mut test::Bencher) {
    fn rusty(s: String, k: i32, fill: char) -> Vec<String> {
        let chrs: Vec<_> = s.chars().collect();
        let chks: Vec<_> = chrs.chunks(3).collect();
        let mut divs: Vec<_> = chks
            .iter()
            .map(|chk| chk.iter().collect::<String>())
            .collect();

        if let Some(last) = divs.last_mut() {
            *last += &fill.to_string().repeat(k as usize - last.len());
        }

        divs
    }

    b.iter(|| test::black_box(rusty("abcdefghij".to_string(), 3, 'x')));
}

#[test]
fn test_2269() {
    for (rst, num, k) in [(2, 240, 2), (2, 430043, 2)] {
        println!("* {num} {k}");
        assert_eq!(Sol2269::divisor_substrings(num, k), rst);
        println!(":: {rst:?}");
    }
}

#[test]
fn test_2273() {
    for (rst, words) in [
        (vec!["abba", "cd"], vec!["abba", "baba", "bbaa", "cd", "cd"]),
        (vec!["a", "b", "c", "d", "e"], vec!["a", "b", "c", "d", "e"]),
    ] {
        println!("* {words:?}");
        assert_eq!(
            Sol2273::remove_anagrams(words.into_iter().map(|w| w.to_string()).collect()),
            rst
        );
        println!(":: {rst:?}");
    }
}

#[test]
fn test_2315() {
    for (rst, s) in [(5, "yo|uar|e**|b|e***au|tifu|l"), (0, "iamprogrammer")] {
        println!("* {s:?}");
        assert_eq!(Sol2315::count_asterisks(s.to_string()), rst);
        println!(":: {rst:?}");
    }
}

#[test]
fn test_2785() {
    for (rst, s) in [("lEOtcede", "lEetcOde"), ("lYmph", "lYmph")] {
        println!("* {s}");
        assert_eq!(Sol2785::sort_vowels(s.to_string()), rst);
        println!(":: {rst:?}");
    }
}

#[test]
fn test_2833() {
    for (rst, moves) in [(3, "L_RL__R"), (5, "_R__LL_"), (7, "_______"), (2, "LRR_")] {
        println!("* {moves:?}");
        assert_eq!(
            Sol2833::furthest_distance_from_origin(moves.to_string()),
            rst
        );
        println!(":: {rst:?}");
    }
}

#[test]
fn test_3330() {
    for (rst, word) in [
        (5, "abbcccc".to_string()),
        (1, "abcd".to_string()),
        (4, "aaaa".to_string()),
    ] {
        println!("* {word:?}");
        assert_eq!(Sol3330::possible_string_count(word), rst);
        println!(":: {rst:?}");
    }
}

#[test]
fn test_3403() {
    for (rst, word, num_friends) in [
        ("dbc".to_string(), "dbca".to_string(), 2),
        ("g".to_string(), "gggg".to_string(), 4),
        ("gh".to_string(), "gh".to_string(), 1), // 694/785
    ] {
        assert_eq!(Sol3403::answer_string(word, num_friends), rst);
    }
}

#[test]
fn test_3442() {
    for (rst, s) in [(3, "aaaaabbc".to_string()), (1, "abcabcab".to_string())] {
        assert_eq!(Sol3442::max_difference(s), rst);
    }
}

#[test]
fn test_3884() {
    for (rst, s) in [(1, "abcacbd"), (1, "abc"), (-1, "abcdab")] {
        println!("* {s}");
        assert_eq!(Sol3884::first_matching_index(s.to_string()), rst);
        println!(":: {rst}");
    }
}
