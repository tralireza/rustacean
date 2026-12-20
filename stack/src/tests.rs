use super::*;

#[test]
fn test_1910() {
    assert_eq!(
        Sol1910::remove_occurrences("daabcbaabcbc".to_string(), "abc".to_string()),
        "dab".to_string()
    );
    assert_eq!(
        Sol1910::remove_occurrences("axxxxyyyyb".to_string(), "xy".to_string()),
        "ab".to_string()
    );
}

#[test]
fn test_2104() {
    for (rst, nums) in [
        (4, vec![1, 2, 3]),
        (4, vec![1, 3, 3]),
        (59, vec![4, -2, -3, 4, 1]),
    ] {
        println!("* {nums:?}");
        assert_eq!(Sol2104::sub_array_ranges(nums), rst);
        println!(":: {rst:?}");
    }
}

#[test]
fn test_3174() {
    assert_eq!(Sol3174::clear_digits("abc".to_string()), "abc".to_string());
    assert_eq!(Sol3174::clear_digits("cb34".to_string()), "".to_string());
}
