//! CPython 3.14's `list.sort` (`Objects/listobject.c`: runs found by
//! `count_run`, extended by binary insertion, merged by powersort with
//! galloping), so that a comparison that is not a strict weak order, like
//! `CharsetMatch.__lt__`, orders a list exactly as Python does.

const MIN_GALLOP: usize = 7;

struct Run {
    base: usize,
    len: usize,
    power: u32,
}

struct State<'a, T, F> {
    keys: &'a mut [T],
    lt: F,
    min_gallop: usize,
    pending: Vec<Run>,
}

/// Sorts `keys` in place with `lt` as `__lt__`.
pub(crate) fn list_sort<T: Copy, F: FnMut(T, T) -> bool>(keys: &mut [T], lt: F) {
    let n = keys.len();
    if n < 2 {
        return;
    }
    let mut state = State { keys, lt, min_gallop: MIN_GALLOP, pending: Vec::new() };
    let minrun = compute_minrun(n);
    let mut lo = 0;
    let mut remaining = n;
    while remaining > 0 {
        let mut run = state.count_run(lo, remaining);
        if run < minrun {
            let force = remaining.min(minrun);
            state.binarysort(lo, force, run);
            run = force;
        }
        state.found_new_run(run, n);
        state.pending.push(Run { base: lo, len: run, power: 0 });
        lo += run;
        remaining -= run;
    }
    while state.pending.len() > 1 {
        let mut i = state.pending.len() - 2;
        if i > 0 && state.pending[i - 1].len < state.pending[i + 1].len {
            i -= 1;
        }
        state.merge_at(i);
    }
}

/// `merge_compute_minrun`.
fn compute_minrun(mut n: usize) -> usize {
    let mut r = 0;
    while n >= 64 {
        r |= n & 1;
        n >>= 1;
    }
    n + r
}

/// `powerloop`.
fn powerloop(s1: usize, n1: usize, n2: usize, n: usize) -> u32 {
    let mut result = 0;
    let mut a = 2 * s1 + n1;
    let mut b = a + n1 + n2;
    loop {
        result += 1;
        if a >= n {
            a -= n;
            b -= n;
        } else if b >= n {
            break;
        }
        a <<= 1;
        b <<= 1;
    }
    result
}

impl<T: Copy, F: FnMut(T, T) -> bool> State<'_, T, F> {
    fn lt_at(&mut self, i: usize, j: usize) -> bool {
        let (x, y) = (self.keys[i], self.keys[j]);
        (self.lt)(x, y)
    }

    /// `count_run`: the length of the run at `lo`, made ascending.
    fn count_run(&mut self, lo: usize, remaining: usize) -> usize {
        let mut n = 1;
        while n < remaining {
            if self.lt_at(lo + n, lo + n - 1) {
                break;
            }
            n += 1;
        }
        if n == remaining {
            return n;
        }
        if n > 1 {
            if self.lt_at(lo, lo + n - 1) {
                return n;
            }
            self.keys[lo..lo + n].reverse();
        }
        n += 1;
        let mut neq = 0;
        let reverse_last_neq = |keys: &mut [T], n: usize, neq: &mut usize| {
            if *neq > 0 {
                *neq += 1;
                keys[lo + n - *neq..lo + n].reverse();
                *neq = 0;
            }
        };
        while n < remaining {
            if self.lt_at(lo + n, lo + n - 1) {
                reverse_last_neq(self.keys, n, &mut neq);
            } else if self.lt_at(lo + n - 1, lo + n) {
                break;
            } else {
                neq += 1;
            }
            n += 1;
        }
        reverse_last_neq(self.keys, n, &mut neq);
        self.keys[lo..lo + n].reverse();
        while n < remaining {
            if self.lt_at(lo + n, lo + n - 1) {
                break;
            }
            n += 1;
        }
        n
    }

    /// `binarysort`: extends the sorted prefix `[lo, lo + ok)` to `n`.
    fn binarysort(&mut self, lo: usize, n: usize, ok: usize) {
        for ok in ok.max(1)..n {
            let pivot = self.keys[lo + ok];
            let (mut l, mut r) = (0, ok);
            while l < r {
                let m = (l + r) >> 1;
                if (self.lt)(pivot, self.keys[lo + m]) {
                    r = m;
                } else {
                    l = m + 1;
                }
            }
            self.keys[lo + l..=lo + ok].rotate_right(1);
        }
    }

    /// `found_new_run`.
    fn found_new_run(&mut self, n2: usize, total: usize) {
        if let Some(last) = self.pending.last() {
            let power = powerloop(last.base, last.len, n2, total);
            while self.pending.len() > 1 && self.pending[self.pending.len() - 2].power > power {
                let i = self.pending.len() - 2;
                self.merge_at(i);
            }
            if let Some(last) = self.pending.last_mut() {
                last.power = power;
            }
        }
    }

    /// `merge_at`.
    fn merge_at(&mut self, i: usize) {
        let (mut base_a, mut na) = (self.pending[i].base, self.pending[i].len);
        let (base_b, nb) = (self.pending[i + 1].base, self.pending[i + 1].len);
        self.pending[i].len = na + nb;
        self.pending.remove(i + 1);
        let key = self.keys[base_b];
        let k = self.gallop_right(key, base_a, na, 0);
        base_a += k;
        na -= k;
        if na == 0 {
            return;
        }
        let key = self.keys[base_a + na - 1];
        let nb = self.gallop_left(key, base_b, nb, nb - 1);
        if nb == 0 {
            return;
        }
        if na <= nb {
            self.merge_lo(base_a, na, base_b, nb);
        } else {
            self.merge_hi(base_a, na, base_b, nb);
        }
    }

    /// `gallop_left` over `keys[a..a + n]`.
    fn gallop_left(&mut self, key: T, a: usize, n: usize, hint: usize) -> usize {
        let mut lastofs: isize;
        let mut ofs: isize;
        let hint_i = hint.cast_signed();
        if (self.lt)(self.keys[a + hint], key) {
            let maxofs = (n - hint).cast_signed();
            lastofs = 0;
            ofs = 1;
            while ofs < maxofs {
                if (self.lt)(self.keys[a + hint + ofs.cast_unsigned()], key) {
                    lastofs = ofs;
                    ofs = (ofs << 1) + 1;
                } else {
                    break;
                }
            }
            ofs = ofs.min(maxofs);
            lastofs += hint_i;
            ofs += hint_i;
        } else {
            let maxofs = hint_i + 1;
            lastofs = 0;
            ofs = 1;
            while ofs < maxofs {
                if (self.lt)(self.keys[a + (hint_i - ofs).cast_unsigned()], key) {
                    break;
                }
                lastofs = ofs;
                ofs = (ofs << 1) + 1;
            }
            ofs = ofs.min(maxofs);
            let k = lastofs;
            lastofs = hint_i - ofs;
            ofs = hint_i - k;
        }
        lastofs += 1;
        while lastofs < ofs {
            let m = lastofs + ((ofs - lastofs) >> 1);
            if (self.lt)(self.keys[a + m.cast_unsigned()], key) {
                lastofs = m + 1;
            } else {
                ofs = m;
            }
        }
        ofs.cast_unsigned()
    }

    /// `gallop_right` over `keys[a..a + n]`.
    fn gallop_right(&mut self, key: T, a: usize, n: usize, hint: usize) -> usize {
        let mut lastofs: isize;
        let mut ofs: isize;
        let hint_i = hint.cast_signed();
        if (self.lt)(key, self.keys[a + hint]) {
            let maxofs = hint_i + 1;
            lastofs = 0;
            ofs = 1;
            while ofs < maxofs {
                if (self.lt)(key, self.keys[a + (hint_i - ofs).cast_unsigned()]) {
                    lastofs = ofs;
                    ofs = (ofs << 1) + 1;
                } else {
                    break;
                }
            }
            ofs = ofs.min(maxofs);
            let k = lastofs;
            lastofs = hint_i - ofs;
            ofs = hint_i - k;
        } else {
            let maxofs = (n - hint).cast_signed();
            lastofs = 0;
            ofs = 1;
            while ofs < maxofs {
                if (self.lt)(key, self.keys[a + hint + ofs.cast_unsigned()]) {
                    break;
                }
                lastofs = ofs;
                ofs = (ofs << 1) + 1;
            }
            ofs = ofs.min(maxofs);
            lastofs += hint_i;
            ofs += hint_i;
        }
        lastofs += 1;
        while lastofs < ofs {
            let m = lastofs + ((ofs - lastofs) >> 1);
            if (self.lt)(key, self.keys[a + m.cast_unsigned()]) {
                ofs = m;
            } else {
                lastofs = m + 1;
            }
        }
        ofs.cast_unsigned()
    }

    /// `merge_lo`: `a` (copied out) is the shorter run, left of `b`.
    #[allow(clippy::too_many_lines)]
    fn merge_lo(&mut self, base_a: usize, mut na: usize, base_b: usize, mut nb: usize) {
        let tmp: Vec<T> = self.keys[base_a..base_a + na].to_vec();
        let mut pa = 0; // into tmp
        let mut pb = base_b;
        let mut dest = base_a;
        self.keys[dest] = self.keys[pb];
        dest += 1;
        pb += 1;
        nb -= 1;
        let mut copy_b = false;
        'outer: {
            if nb == 0 {
                break 'outer;
            }
            if na == 1 {
                copy_b = true;
                break 'outer;
            }
            let mut min_gallop = self.min_gallop;
            loop {
                let mut acount = 0;
                let mut bcount = 0;
                loop {
                    if (self.lt)(self.keys[pb], tmp[pa]) {
                        self.keys[dest] = self.keys[pb];
                        dest += 1;
                        pb += 1;
                        bcount += 1;
                        acount = 0;
                        nb -= 1;
                        if nb == 0 {
                            break 'outer;
                        }
                        if bcount >= min_gallop {
                            break;
                        }
                    } else {
                        self.keys[dest] = tmp[pa];
                        dest += 1;
                        pa += 1;
                        acount += 1;
                        bcount = 0;
                        na -= 1;
                        if na == 1 {
                            copy_b = true;
                            break 'outer;
                        }
                        if acount >= min_gallop {
                            break;
                        }
                    }
                }
                min_gallop += 1;
                loop {
                    min_gallop -= usize::from(min_gallop > 1);
                    self.min_gallop = min_gallop;
                    let k = gallop_right_slice(&mut self.lt, self.keys[pb], &tmp[pa..pa + na], 0);
                    acount = k;
                    if k > 0 {
                        self.keys[dest..dest + k].copy_from_slice(&tmp[pa..pa + k]);
                        dest += k;
                        pa += k;
                        na -= k;
                        if na == 1 {
                            copy_b = true;
                            break 'outer;
                        }
                        if na == 0 {
                            break 'outer;
                        }
                    }
                    self.keys[dest] = self.keys[pb];
                    dest += 1;
                    pb += 1;
                    nb -= 1;
                    if nb == 0 {
                        break 'outer;
                    }
                    let k = self.gallop_left(tmp[pa], pb, nb, 0);
                    bcount = k;
                    if k > 0 {
                        self.keys.copy_within(pb..pb + k, dest);
                        dest += k;
                        pb += k;
                        nb -= k;
                        if nb == 0 {
                            break 'outer;
                        }
                    }
                    self.keys[dest] = tmp[pa];
                    dest += 1;
                    pa += 1;
                    na -= 1;
                    if na == 1 {
                        copy_b = true;
                        break 'outer;
                    }
                    if acount < MIN_GALLOP && bcount < MIN_GALLOP {
                        break;
                    }
                }
                min_gallop += 1;
                self.min_gallop = min_gallop;
            }
        }
        if copy_b {
            self.keys.copy_within(pb..pb + nb, dest);
            self.keys[dest + nb] = tmp[pa];
        } else if na > 0 {
            self.keys[dest..dest + na].copy_from_slice(&tmp[pa..pa + na]);
        }
    }

    /// `merge_hi`: `b` (copied out) is the shorter run, right of `a`.
    #[allow(clippy::too_many_lines)]
    fn merge_hi(&mut self, base_a: usize, mut na: usize, base_b: usize, mut nb: usize) {
        let tmp: Vec<T> = self.keys[base_b..base_b + nb].to_vec();
        // Positions are one past the element they name, to stay unsigned.
        let mut dest = base_b + nb; // keys[dest - 1] is written next
        let mut pa = base_a + na; // keys[pa - 1] is a's last
        let mut pb = nb; // tmp[pb - 1] is b's last
        dest -= 1;
        pa -= 1;
        self.keys[dest] = self.keys[pa];
        na -= 1;
        let mut copy_a = false;
        'outer: {
            if na == 0 {
                break 'outer;
            }
            if nb == 1 {
                copy_a = true;
                break 'outer;
            }
            let mut min_gallop = self.min_gallop;
            loop {
                let mut acount = 0;
                let mut bcount = 0;
                loop {
                    if (self.lt)(tmp[pb - 1], self.keys[pa - 1]) {
                        dest -= 1;
                        pa -= 1;
                        self.keys[dest] = self.keys[pa];
                        acount += 1;
                        bcount = 0;
                        na -= 1;
                        if na == 0 {
                            break 'outer;
                        }
                        if acount >= min_gallop {
                            break;
                        }
                    } else {
                        dest -= 1;
                        pb -= 1;
                        self.keys[dest] = tmp[pb];
                        bcount += 1;
                        acount = 0;
                        nb -= 1;
                        if nb == 1 {
                            copy_a = true;
                            break 'outer;
                        }
                        if bcount >= min_gallop {
                            break;
                        }
                    }
                }
                min_gallop += 1;
                loop {
                    min_gallop -= usize::from(min_gallop > 1);
                    self.min_gallop = min_gallop;
                    let k = na - self.gallop_right(tmp[pb - 1], base_a, na, na - 1);
                    acount = k;
                    if k > 0 {
                        dest -= k;
                        pa -= k;
                        self.keys.copy_within(pa..pa + k, dest);
                        na -= k;
                        if na == 0 {
                            break 'outer;
                        }
                    }
                    dest -= 1;
                    pb -= 1;
                    self.keys[dest] = tmp[pb];
                    nb -= 1;
                    if nb == 1 {
                        copy_a = true;
                        break 'outer;
                    }
                    let key = self.keys[pa - 1];
                    let k = nb - gallop_left_slice(&mut self.lt, key, &tmp[..nb], nb - 1);
                    bcount = k;
                    if k > 0 {
                        dest -= k;
                        pb -= k;
                        self.keys[dest..dest + k].copy_from_slice(&tmp[pb..pb + k]);
                        nb -= k;
                        if nb == 1 {
                            copy_a = true;
                            break 'outer;
                        }
                        if nb == 0 {
                            break 'outer;
                        }
                    }
                    dest -= 1;
                    pa -= 1;
                    self.keys[dest] = self.keys[pa];
                    na -= 1;
                    if na == 0 {
                        break 'outer;
                    }
                    if acount < MIN_GALLOP && bcount < MIN_GALLOP {
                        break;
                    }
                }
                min_gallop += 1;
                self.min_gallop = min_gallop;
            }
        }
        if copy_a {
            // b's first element goes in front of a's remaining `na`.
            dest -= na;
            pa -= na;
            self.keys.copy_within(pa..pa + na, dest);
            self.keys[dest - 1] = tmp[pb - 1];
        } else if nb > 0 {
            self.keys[dest - nb..dest].copy_from_slice(&tmp[pb - nb..pb]);
        }
    }
}

/// `gallop_right` over a copied-out run.
fn gallop_right_slice<T: Copy, F: FnMut(T, T) -> bool>(
    lt: &mut F,
    key: T,
    a: &[T],
    hint: usize,
) -> usize {
    let mut keys = a.to_vec();
    let mut state = State { keys: &mut keys, lt, min_gallop: MIN_GALLOP, pending: Vec::new() };
    state.gallop_right(key, 0, a.len(), hint)
}

/// `gallop_left` over a copied-out run.
fn gallop_left_slice<T: Copy, F: FnMut(T, T) -> bool>(
    lt: &mut F,
    key: T,
    a: &[T],
    hint: usize,
) -> usize {
    let mut keys = a.to_vec();
    let mut state = State { keys: &mut keys, lt, min_gallop: MIN_GALLOP, pending: Vec::new() };
    state.gallop_left(key, 0, a.len(), hint)
}

#[cfg(test)]
mod tests {
    /// Differential check against CPython: `PYSORT_DIFF` names a JSON file of
    /// `[n, lt_bits, order]` rows (`lt_bits[i * n + j]` is `i < j`).
    #[test]
    fn matches_cpython() {
        let Ok(path) = std::env::var("PYSORT_DIFF") else { return };
        let text = std::fs::read_to_string(path).unwrap_or_default();
        let rows: Vec<(usize, String, Vec<usize>)> =
            serde_json::from_str(&text).unwrap_or_default();
        assert!(!rows.is_empty());
        for (n, bits, order) in rows {
            let bits = bits.as_bytes();
            let mut keys: Vec<usize> = (0..n).collect();
            super::list_sort(&mut keys, |a, b| bits[a * n + b] == b'1');
            assert_eq!(keys, order, "n = {n}");
        }
    }
}
