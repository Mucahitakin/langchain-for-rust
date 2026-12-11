//! The part of Python's `decimal.Decimal` that pricing uses: exact parsing,
//! and multiplication, addition and division by an integer rounded to the
//! default context's 28 significant digits with `ROUND_HALF_EVEN`.

use std::cmp::Ordering;
use std::fmt;

/// Python's `DefaultContext.prec`.
const PREC: u32 = 28;

/// The largest number of digits a coefficient may hold before an operation
/// (`u128` holds 38).
const MAX_DIGITS: u32 = 38;

/// A finite decimal number, `(-1)^negative * coefficient * 10^exponent`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Decimal {
    negative: bool,
    coefficient: u128,
    exponent: i32,
}

fn digits(value: u128) -> u32 {
    if value == 0 { 1 } else { value.ilog10() + 1 }
}

fn pow10(n: u32) -> u128 {
    10_u128.pow(n)
}

/// Drops `drop` digits from `value`, rounding half-even; `sticky` says a
/// non-zero remainder lies below the dropped digits.
fn round_off(value: u128, drop: u32, sticky: bool) -> u128 {
    if drop == 0 {
        return value;
    }
    if drop > MAX_DIGITS {
        return 0;
    }
    let unit = pow10(drop);
    let (quotient, rest) = (value / unit, value % unit);
    let half = unit / 2;
    let up = match rest.cmp(&half) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => sticky || quotient % 2 == 1,
    };
    if up { quotient + 1 } else { quotient }
}

impl Decimal {
    /// Zero.
    pub const ZERO: Self = Self { negative: false, coefficient: 0, exponent: 0 };

    /// An integer.
    pub fn from_int(value: i128) -> Self {
        Self { negative: value < 0, coefficient: value.unsigned_abs(), exponent: 0 }
    }

    /// Parses a decimal literal such as `-1.25e-3`; `None` for anything else
    /// (including infinities and NaN, which prices may not be).
    pub fn parse(text: &str) -> Option<Self> {
        let text = text.trim();
        let (negative, rest) = match text.as_bytes().first()? {
            b'-' => (true, &text[1..]),
            b'+' => (false, &text[1..]),
            _ => (false, text),
        };
        let (mantissa, exp_text) = match rest.find(['e', 'E']) {
            Some(i) => (&rest[..i], Some(&rest[i + 1..])),
            None => (rest, None),
        };
        let mut exponent: i64 = match exp_text {
            Some(e) => e.parse().ok()?,
            None => 0,
        };
        let (int_part, frac_part) = match mantissa.split_once('.') {
            Some((i, f)) => (i, f),
            None => (mantissa, ""),
        };
        if int_part.is_empty() && frac_part.is_empty() {
            return None;
        }
        if !int_part.bytes().chain(frac_part.bytes()).all(|b| b.is_ascii_digit()) {
            return None;
        }
        exponent -= i64::try_from(frac_part.len()).ok()?;
        let all: String = int_part.chars().chain(frac_part.chars()).collect();
        let all = all.trim_start_matches('0');
        // Digits past what a coefficient holds are rounded off here; Python
        // keeps them, but no price carries that many.
        let keep = all.len().min(MAX_DIGITS as usize - 1);
        let (head, tail) = all.split_at(keep);
        let mut coefficient: u128 = if head.is_empty() { 0 } else { head.parse().ok()? };
        if !tail.is_empty() {
            exponent += i64::try_from(tail.len()).ok()?;
            let first = tail.as_bytes()[0] - b'0';
            let sticky = tail.bytes().skip(1).any(|b| b != b'0');
            if first > 5 || (first == 5 && (sticky || coefficient % 2 == 1)) {
                coefficient += 1;
            }
        }
        let exponent = i32::try_from(exponent).ok()?;
        Some(Self { negative, coefficient, exponent })
    }

    /// Rounds to the context precision.
    fn rounded(self) -> Self {
        let n = digits(self.coefficient);
        if n <= PREC {
            return self;
        }
        let drop = n - PREC;
        let coefficient = round_off(self.coefficient, drop, false);
        let exponent = self.exponent + i32::try_from(drop).unwrap_or(i32::MAX);
        Self { coefficient, exponent, ..self }.rounded()
    }

    /// Whether this is below zero.
    pub fn is_negative(self) -> bool {
        self.negative && self.coefficient != 0
    }

    /// `self * other`, rounded.
    pub fn times(self, other: Self) -> Self {
        let (mut a, mut b) = (self, other);
        loop {
            if let Some(coefficient) = a.coefficient.checked_mul(b.coefficient) {
                return Self {
                    negative: a.negative != b.negative,
                    coefficient,
                    exponent: a.exponent + b.exponent,
                }
                .rounded();
            }
            // Too many digits for an exact product: shorten the longer
            // operand, below the precision of the result.
            if digits(a.coefficient) >= digits(b.coefficient) {
                a = a.shortened();
            } else {
                b = b.shortened();
            }
        }
    }

    fn shortened(self) -> Self {
        Self {
            coefficient: round_off(self.coefficient, 1, false),
            exponent: self.exponent + 1,
            ..self
        }
    }

    /// `self + other`, rounded.
    pub fn plus(self, other: Self) -> Self {
        if other.coefficient == 0 {
            return self.rounded();
        }
        if self.coefficient == 0 {
            return other.rounded();
        }
        let (mut high, mut low) =
            if self.exponent >= other.exponent { (self, other) } else { (other, self) };
        loop {
            let shift = u32::try_from(high.exponent - low.exponent).unwrap_or(u32::MAX);
            let scaled =
                if shift <= MAX_DIGITS { high.coefficient.checked_mul(pow10(shift)) } else { None };
            if let Some(scaled) = scaled {
                let (coefficient, negative) = if high.negative == low.negative {
                    match scaled.checked_add(low.coefficient) {
                        Some(sum) => (sum, high.negative),
                        None => {
                            low = low.shortened();
                            high = high.shortened();
                            continue;
                        }
                    }
                } else if scaled >= low.coefficient {
                    (scaled - low.coefficient, high.negative)
                } else {
                    (low.coefficient - scaled, low.negative)
                };
                return Self { negative, coefficient, exponent: low.exponent }.rounded();
            }
            if digits(low.coefficient) <= 1 && shift > MAX_DIGITS {
                // `low` is far below the precision of `high`.
                return high.rounded();
            }
            low = low.shortened();
            if low.exponent > high.exponent {
                std::mem::swap(&mut low, &mut high);
            }
        }
    }

    /// `self / divisor`, rounded.
    pub fn div_int(self, divisor: u64) -> Self {
        let divisor = u128::from(divisor.max(1));
        if self.coefficient == 0 {
            return Self::ZERO;
        }
        let scale = MAX_DIGITS - digits(self.coefficient);
        let numerator = self.coefficient * pow10(scale);
        let (quotient, rest) = (numerator / divisor, numerator % divisor);
        let exponent = self.exponent - i32::try_from(scale).unwrap_or(0);
        let n = digits(quotient);
        let exact = rest == 0 && (n <= PREC || quotient % pow10(n - PREC) == 0);
        if exact {
            // Python's exact quotient: the fewest digits down to the ideal
            // exponent (the dividend's).
            let (mut coefficient, mut exponent) = (quotient, exponent);
            while exponent < self.exponent && coefficient % 10 == 0 {
                coefficient /= 10;
                exponent += 1;
            }
            return Self { negative: self.negative, coefficient, exponent }.rounded();
        }
        let (coefficient, exponent) = if n > PREC {
            let drop = n - PREC;
            (round_off(quotient, drop, rest != 0), exponent + i32::try_from(drop).unwrap_or(0))
        } else {
            let up = match (rest * 2).cmp(&divisor) {
                Ordering::Greater => true,
                Ordering::Less => false,
                Ordering::Equal => quotient % 2 == 1,
            };
            (if up { quotient + 1 } else { quotient }, exponent)
        };
        Self { negative: self.negative, coefficient, exponent }.rounded()
    }

    /// Python's `float(decimal)`: correctly rounded.
    pub fn to_f64(self) -> f64 {
        let text = format!(
            "{}{}e{}",
            if self.negative { "-" } else { "" },
            self.coefficient,
            self.exponent
        );
        text.parse().unwrap_or(0.0)
    }

    /// The value as a JSON number, for display.
    pub fn as_json(self) -> serde_json::Value {
        serde_json::Value::from(self.to_f64())
    }
}

impl PartialEq for Decimal {
    fn eq(&self, other: &Self) -> bool {
        self.partial_cmp(other) == Some(Ordering::Equal)
    }
}

impl PartialOrd for Decimal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        let difference = self.plus(Self { negative: !other.negative, ..*other });
        Some(if difference.coefficient == 0 {
            Ordering::Equal
        } else if difference.negative {
            Ordering::Less
        } else {
            Ordering::Greater
        })
    }
}

impl fmt::Display for Decimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_negative() {
            f.write_str("-")?;
        }
        let digits = self.coefficient.to_string();
        if self.exponent >= 0 {
            f.write_str(&digits)?;
            for _ in 0..self.exponent {
                f.write_str("0")?;
            }
            return Ok(());
        }
        let point = usize::try_from(-i64::from(self.exponent)).unwrap_or(0);
        if digits.len() > point {
            let (int, frac) = digits.split_at(digits.len() - point);
            write!(f, "{int}.{frac}")
        } else {
            write!(f, "0.{}{digits}", "0".repeat(point - digits.len()))
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    fn d(text: &str) -> Decimal {
        Decimal::parse(text).unwrap()
    }

    #[test]
    fn arithmetic_matches_python() {
        assert_eq!(d("3").times(Decimal::from_int(1000)).div_int(1_000_000).to_f64(), 0.003);
        assert_eq!(d("0.3").plus(d("0.1")).to_string(), "0.4");
        // Decimal(1) / 3 has 28 digits.
        assert_eq!(d("1").div_int(3).to_string(), "0.3333333333333333333333333333");
        assert_eq!(d("2").div_int(3).to_string(), "0.6666666666666666666666666667");
        assert_eq!(d("1e-7").to_f64(), 1e-7);
        assert!(d("-0.5").is_negative());
        assert!(d("1.5") > d("1.25"));
    }
}
