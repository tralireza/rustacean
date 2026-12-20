//! # Rust :: Stack

/// 1910m Remove All Occurrences of a Substring
struct Sol1910;

impl Sol1910 {
    pub fn remove_occurrences(s: String, part: String) -> String {
        let part = part.chars().collect::<Vec<_>>();

        let mut stack = vec![];
        for chr in s.chars() {
            stack.push(chr);

            let mut count = 0;
            for &tchr in stack.iter().rev().take(part.len()) {
                if part[part.len() - 1 - count] == tchr {
                    count += 1;
                    continue;
                }
                break;
            }

            if count == part.len() {
                stack.truncate(stack.len() - part.len());
            }
        }

        stack.iter().collect()
    }
}

/// 2104m Sum of Subarray Ranges
struct Sol2104 {}

impl Sol2104 {
    pub fn sub_array_ranges(nums: Vec<i32>) -> i64 {
        let mut ranges = 0;
        for (i, &l) in nums.iter().enumerate() {
            let (mut x, mut n) = (l, l);
            for &r in nums[i..].iter() {
                x = x.max(r);
                n = n.min(r);
                ranges += (x - n) as i64;
            }
        }

        ranges
    }
}

/// 3174 Clear Digits
struct Sol3174;

impl Sol3174 {
    pub fn clear_digits(s: String) -> String {
        let mut stack: Vec<char> = vec![];

        for chr in s.chars() {
            if chr.is_numeric() {
                match stack.last() {
                    Some(tchr) if tchr.is_alphabetic() => {
                        stack.pop();
                        continue;
                    }
                    _ => (),
                }
            }

            stack.push(chr);
        }

        stack.iter().collect()
    }
}

#[cfg(test)]
mod tests;
